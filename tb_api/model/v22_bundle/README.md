# v2.2 Two-Stage M-GAP ONNX Production Bundle

Ekstrak isi **`v22_production_onnx_bundle.zip`** (hasil ekspor dari `modeling/05_export_v22_to_onnx.ipynb` di Google Colab) langsung ke folder ini:

```text
tb_api/model/v22_bundle/
├── stage1_lung_unet.onnx
├── stage2_v22_densenet121_mgap.onnx
├── stage2_v22_head_weights.npz
└── triage_inference_config_v22.json
```

Setelah keempat file berada di sini, klik tombol **"Reload Model"** di antarmuka web (atau restart FastAPI) — backend otomatis beralih dari mode fallback biner TB ke **v2.2 Two-Stage M-GAP 4-Kelas (Normal, Tuberculosis, Pneumonia, COVID-19)**!
