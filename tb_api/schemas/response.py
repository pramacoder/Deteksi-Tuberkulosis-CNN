from typing import Dict, Optional
from pydantic import BaseModel


class PredictResponse(BaseModel):
    # Backward-compatible core fields
    label: str                                      # "Normal" | "Tuberculosis" | "Pneumonia" | "COVID-19" (or legacy "TB")
    probability: float                              # Probability of predicted label (0-1)
    confidence: str                                 # "High" / "Medium" / "Low"
    threshold_used: float

    # v2.2 Two-Stage 4-Class Respiratory Triage extensions
    pipeline_version: str = "1.0-legacy-tb-binary"
    engine_mode: str = "legacy_binary_tb_numpy"
    class_probabilities: Dict[str, float] = {}
    tb_probability: float = 0.0
    tb_screening_alert: bool = False
    lung_focus_ratio: Optional[float] = None
    lung_area_ratio: Optional[float] = None
    stage1_mask_used: bool = False
    clinical_summary: str = ""
    inference_time_ms: Optional[float] = None


class GradcamResponse(PredictResponse):
    gradcam_image: str                              # base64 data URI PNG (Grad-CAM overlay)
    lung_mask_image: Optional[str] = None           # base64 data URI PNG (Stage-1 Lung Segmentation overlay)
