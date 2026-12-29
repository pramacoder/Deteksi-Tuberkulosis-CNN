import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

MODEL_DIR = Path(__file__).resolve().parent
V22_BUNDLE_DIR = Path(os.getenv("V22_BUNDLE_DIR", str(MODEL_DIR / "v22_bundle")))
LOCAL_LEGACY_PATH = MODEL_DIR / "best_BasicCNN_v2_fixed.keras"
LEGACY_MODEL_PATH = str(LOCAL_LEGACY_PATH) if LOCAL_LEGACY_PATH.exists() else os.getenv(
    "MODEL_PATH", "../outputs/best_BasicCNN_v2_fixed.keras"
)

loaded_model = None
engine_mode = "uninitialized"
pipeline_version = "unknown"
class_names = ["Normal", "TB"]


def _is_v22_bundle_ready(bundle_dir: Path) -> bool:
    required = [
        "triage_inference_config_v22.json",
        "stage1_lung_unet.onnx",
        "stage2_v22_head_weights.npz",
    ]
    if not all((bundle_dir / f).exists() for f in required):
        return False
    return any(bundle_dir.glob("stage2_v22_*.onnx"))


def load_model(force_reload: bool = False):
    global loaded_model, engine_mode, pipeline_version, class_names

    if loaded_model is not None and not force_reload:
        return loaded_model

    # Priority 1: v2.2 Two-Stage M-GAP 4-Class ONNX Bundle (if extracted into tb_api/model/v22_bundle/)
    if _is_v22_bundle_ready(V22_BUNDLE_DIR):
        try:
            from model.triage_v22_engine import TwoStageTriageV22Engine

            print(f"Loading v2.2 Two-Stage M-GAP ONNX bundle from {V22_BUNDLE_DIR}...")
            loaded_model = TwoStageTriageV22Engine(V22_BUNDLE_DIR)
            engine_mode = "v22_two_stage_mgap_onnx"
            pipeline_version = loaded_model.pipeline_version
            class_names = list(loaded_model.class_names)
            print(f"Loaded v2.2 Two-Stage M-GAP engine successfully! Classes: {class_names}")
            return loaded_model
        except Exception as e:
            print(f"[WARN] Failed to load v2.2 ONNX bundle ({e}). Falling back to legacy TB binary engine.")

    # Priority 2: Legacy verified Binary TB engine (NumPyBasicCNN / Keras fallback)
    print(f"Loading legacy TB model from {LEGACY_MODEL_PATH}...")
    if not os.path.exists(LEGACY_MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at {LEGACY_MODEL_PATH}")

    try:
        import keras  # type: ignore

        loaded_model = keras.models.load_model(LEGACY_MODEL_PATH)
        engine_mode = "legacy_binary_tb_keras"
        pipeline_version = "1.0-legacy-tb-binary"
        class_names = ["Normal", "Tuberculosis"]
        print("Legacy model loaded with Keras.")
    except Exception as e:
        print(f"Keras load fallback ({e}). Using NumpyBasicCNN engine.")
        from model.numpy_engine import NumpyBasicCNN

        loaded_model = NumpyBasicCNN(LEGACY_MODEL_PATH)
        engine_mode = "legacy_binary_tb_numpy"
        pipeline_version = "1.0-legacy-tb-binary"
        class_names = ["Normal", "Tuberculosis"]
        print("Legacy model loaded with NumPy engine.")

    return loaded_model


def get_model():
    if loaded_model is None:
        return load_model()
    return loaded_model


def get_engine_info() -> dict:
    return {
        "engine_mode": engine_mode,
        "pipeline_version": pipeline_version,
        "class_names": class_names,
        "v22_bundle_dir": str(V22_BUNDLE_DIR),
        "v22_bundle_ready": _is_v22_bundle_ready(V22_BUNDLE_DIR),
    }
