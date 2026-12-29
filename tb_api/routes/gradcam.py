import time
from fastapi import APIRouter, UploadFile, File, HTTPException
from schemas.response import GradcamResponse
from model.loader import get_model, get_engine_info
from model.predictor import preprocess_image, interpret
from model.gradcam import get_gradcam_heatmap, generate_gradcam_overlay

router = APIRouter()


async def _run_full_analysis(file: UploadFile) -> GradcamResponse:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    try:
        contents = await file.read()
        model = get_model()

        # v2.2 Two-Stage M-GAP 4-Class ONNX Engine
        if hasattr(model, "analyze"):
            res = model.analyze(contents, include_visuals=True)
            return GradcamResponse(
                label=res["label"],
                probability=res["probability"],
                confidence=res["confidence"],
                threshold_used=res["threshold_used"],
                pipeline_version=res["pipeline_version"],
                engine_mode=res["engine_mode"],
                class_probabilities=res["class_probabilities"],
                tb_probability=res["tb_probability"],
                tb_screening_alert=res["tb_screening_alert"],
                lung_focus_ratio=res["lung_focus_ratio"],
                lung_area_ratio=res["lung_area_ratio"],
                stage1_mask_used=res["stage1_mask_used"],
                clinical_summary=res["clinical_summary"],
                inference_time_ms=res["inference_time_ms"],
                gradcam_image=res["gradcam_image"],
                lung_mask_image=res["lung_mask_image"],
            )

        # Legacy Binary TB Engine fallback
        t0 = time.perf_counter()
        img_array = preprocess_image(contents)
        predictions = model.predict(img_array)
        prob_tb = float(predictions[0][1])
        result = interpret(prob_tb)
        heatmap = get_gradcam_heatmap(model, img_array)
        gradcam_base64 = generate_gradcam_overlay(contents, heatmap)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        info = get_engine_info()
        norm_label = "Tuberculosis" if result["label"] == "TB" else "Normal"

        return GradcamResponse(
            label=norm_label,
            probability=prob_tb if norm_label == "Tuberculosis" else round(1.0 - prob_tb, 6),
            confidence=result["confidence"],
            threshold_used=result["threshold_used"],
            pipeline_version=info["pipeline_version"],
            engine_mode=info["engine_mode"],
            class_probabilities={"Normal": round(1.0 - prob_tb, 6), "Tuberculosis": round(prob_tb, 6)},
            tb_probability=round(prob_tb, 6),
            tb_screening_alert=(norm_label == "Tuberculosis"),
            stage1_mask_used=False,
            clinical_summary=(
                "Mode fallback biner TB aktif. Ekstrak `v22_production_onnx_bundle.zip` ke "
                "`tb_api/model/v22_bundle/` untuk mengaktifkan Triage 4-Kelas (Normal, TB, Pneumonia, COVID-19) "
                "+ Segmentasi Paru U-Net + Lung-Focus Ratio (90.0% LFR)."
            ),
            inference_time_ms=elapsed_ms,
            gradcam_image=f"data:image/png;base64,{gradcam_base64}",
            lung_mask_image=None,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/gradcam", response_model=GradcamResponse)
async def gradcam(file: UploadFile = File(...)):
    return await _run_full_analysis(file)


@router.post("/triage", response_model=GradcamResponse)
async def triage(file: UploadFile = File(...)):
    """Primary v2.2 Two-Stage 4-Class Respiratory Triage endpoint."""
    return await _run_full_analysis(file)
