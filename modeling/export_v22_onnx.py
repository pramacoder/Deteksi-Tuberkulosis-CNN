"""
Export Trained Stage-1 Attention U-Net & Stage-2 v2.2 M-GAP DenseNet121 to Lightweight ONNX.

Exports:
  1. `stage1_lung_unet.onnx` (~30 MB): input `xray_256 (1,1,256,256)` -> output `lung_prob (1,1,256,256)`
  2. `stage2_v22_densenet121_mgap.onnx` (~29 MB):
       inputs: `x (1,3,320,320)`, `lung_mask (1,1,320,320)`
       outputs: `logits (1,4)`, `gated_feat (1,C,10,10)`, `pooled (1,C)`, `m_f_sum (1,1)`
  3. `stage2_v22_head_weights.npz` (~1 MB): exact LayerNorm + Linear + GELU + Linear weights
     so FastAPI computes mathematically identical Multi-Class Grad-CAM in pure NumPy (<0.5ms)
     with ZERO PyTorch runtime dependency!
  4. Packages everything + `triage_inference_config_v22.json` into `v22_production_onnx_bundle.zip`.
"""

from __future__ import annotations
import json
import shutil
import zipfile
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn

from .unet_lung import LungAttentionUNet
from .triage_models import RespiratoryTriageNet


class Stage1UNetONNXWrapper(nn.Module):
    def __init__(self, unet: LungAttentionUNet):
        super().__init__()
        self.unet = unet

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.unet(x))


class Stage2MGAPONNXWrapper(nn.Module):
    """Exports logits + exact post-M-GAP spatial features so NumPy computes exact Grad-CAM."""
    def __init__(self, model: RespiratoryTriageNet):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor, lung_mask: torch.Tensor):
        feat_map = self.model._extract_spatial_features(x)
        gated_feat, m_f = self.model.masked_spatial_gate(feat_map, lung_mask)
        m_f_sum = m_f.sum(dim=(2, 3)).clamp(min=1e-6)  # (B, 1)
        pooled = gated_feat.sum(dim=(2, 3)) / m_f_sum  # (B, C)
        logits = self.model.head(pooled)
        return logits, gated_feat, pooled, m_f_sum


def export_v22_production_bundle(
    models_dir: str | Path,
    bundle_name: str = "v22_production_onnx_bundle.zip",
) -> Path:
    mdir = Path(models_dir)
    stage1_pt = mdir / "stage1_lung_unet_best.pt"
    config_json = mdir / "triage_inference_config_v22.json"

    assert stage1_pt.exists(), f"Missing {stage1_pt}"
    assert config_json.exists(), f"Missing {config_json}"

    cfg: Dict = json.loads(config_json.read_text(encoding="utf-8"))
    stage2_pt = mdir / cfg["stage2_checkpoint"]
    assert stage2_pt.exists(), f"Missing {stage2_pt}"

    out_dir = mdir / "v22_onnx_export"
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- 1. Export Stage 1 U-Net ---
    print("Exporting Stage 1 Attention U-Net to ONNX...")
    u_ckpt = torch.load(stage1_pt, map_location="cpu")
    unet = LungAttentionUNet(in_channels=1, base_ch=32)
    unet.load_state_dict(u_ckpt["model_state"])
    unet.eval()
    s1_wrap = Stage1UNetONNXWrapper(unet).eval()

    s1_onnx = out_dir / "stage1_lung_unet.onnx"
    dummy_u = torch.randn(1, 1, 256, 256, dtype=torch.float32)
    export_kwargs = dict(
        input_names=["xray_256"],
        output_names=["lung_prob"],
        opset_version=17,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(s1_wrap, dummy_u, str(s1_onnx), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(s1_wrap, dummy_u, str(s1_onnx), **export_kwargs)
    print(f"  [OK] {s1_onnx.name} ({s1_onnx.stat().st_size / (1024**2):.2f} MB)")

    # --- 2. Export Stage 2 M-GAP Classifier ---
    backbone = cfg["stage2_winner_backbone"]
    num_classes = len(cfg["class_names"])
    img_size = int(cfg["img_size"])
    print(f"Exporting Stage 2 M-GAP ({backbone}, {img_size}x{img_size}) to ONNX...")

    s2_ckpt = torch.load(stage2_pt, map_location="cpu")
    s2_model = RespiratoryTriageNet(
        backbone_name=backbone,
        num_classes=num_classes,
        pretrained=False,
        use_masked_gap=True,
    )
    s2_model.load_state_dict(s2_ckpt["model_state"])
    s2_model.eval()
    s2_wrap = Stage2MGAPONNXWrapper(s2_model).eval()

    s2_onnx = out_dir / f"stage2_v22_{backbone}_mgap.onnx"
    dummy_x = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)
    dummy_m = torch.ones(1, 1, img_size, img_size, dtype=torch.float32)
    s2_export_kwargs = dict(
        input_names=["x", "lung_mask"],
        output_names=["logits", "gated_feat", "pooled", "m_f_sum"],
        opset_version=17,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(s2_wrap, (dummy_x, dummy_m), str(s2_onnx), dynamo=False, **s2_export_kwargs)
    except TypeError:
        torch.onnx.export(s2_wrap, (dummy_x, dummy_m), str(s2_onnx), **s2_export_kwargs)
    print(f"  [OK] {s2_onnx.name} ({s2_onnx.stat().st_size / (1024**2):.2f} MB)")

    # --- 3. Export exact Head weights for Analytical Pure-NumPy Multi-Class Grad-CAM ---
    # Head architecture: [0]=LayerNorm, [1]=Dropout, [2]=Linear(C,256), [3]=GELU, [4]=Dropout, [5]=Linear(256,num_classes)
    ln = s2_model.head[0]
    fc1 = s2_model.head[2]
    fc2 = s2_model.head[5]
    head_npz = out_dir / "stage2_v22_head_weights.npz"
    np.savez_compressed(
        head_npz,
        ln_weight=ln.weight.detach().numpy().astype(np.float32),
        ln_bias=ln.bias.detach().numpy().astype(np.float32),
        ln_eps=np.array([ln.eps], dtype=np.float32),
        fc1_weight=fc1.weight.detach().numpy().astype(np.float32),
        fc1_bias=fc1.bias.detach().numpy().astype(np.float32),
        fc2_weight=fc2.weight.detach().numpy().astype(np.float32),
        fc2_bias=fc2.bias.detach().numpy().astype(np.float32),
    )
    print(f"  [OK] {head_npz.name} ({head_npz.stat().st_size / 1024:.1f} KB)")

    # Copy config with ONNX filenames added
    cfg["stage1_unet_onnx"] = s1_onnx.name
    cfg["stage2_mgap_onnx"] = s2_onnx.name
    cfg["stage2_head_weights_npz"] = head_npz.name
    cfg_out = out_dir / "triage_inference_config_v22.json"
    cfg_out.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # --- 4. Verify Numerical Parity (PyTorch vs ONNX Runtime) ---
    try:
        import onnxruntime as ort  # type: ignore

        with torch.no_grad():
            pt_mask = s1_wrap(dummy_u).numpy()
            pt_logits, pt_gf, pt_pool, pt_sum = [t.numpy() for t in s2_wrap(dummy_x, dummy_m)]

        sess1 = ort.InferenceSession(str(s1_onnx), providers=["CPUExecutionProvider"])
        ort_mask = sess1.run(None, {"xray_256": dummy_u.numpy()})[0]
        diff1 = float(np.max(np.abs(pt_mask - ort_mask)))

        sess2 = ort.InferenceSession(str(s2_onnx), providers=["CPUExecutionProvider"])
        ort_logits, ort_gf, ort_pool, ort_sum = sess2.run(
            None, {"x": dummy_x.numpy(), "lung_mask": dummy_m.numpy()}
        )
        diff2 = float(np.max(np.abs(pt_logits - ort_logits)))
        print(f"  [VERIFY] Stage-1 max abs diff (PyTorch vs ONNX): {diff1:.2e}")
        print(f"  [VERIFY] Stage-2 max abs diff (PyTorch vs ONNX): {diff2:.2e}")
        assert diff1 < 1e-3 and diff2 < 1e-3, f"ONNX parity drift too high: {diff1}, {diff2}"
    except ImportError:
        print("  [INFO] onnxruntime not installed in export env; skipped runtime parity check.")

    # --- 5. Package into 1 easy-to-download ZIP ---
    zip_path = mdir / bundle_name
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in [s1_onnx, s2_onnx, head_npz, cfg_out]:
            zf.write(f, arcname=f.name)
    print(f"\n[DONE] Production ONNX Bundle packaged -> {zip_path} ({zip_path.stat().st_size / (1024**2):.2f} MB)")
    return zip_path
