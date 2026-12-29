from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from model.loader import load_model, get_model, get_engine_info
from routes import predict, gradcam

app = FastAPI(title="Respiratory Triage & TB Detection API (v2.2 M-GAP)", version="2.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event():
    load_model()


@app.get("/")
def read_root():
    return {"message": "Welcome to Respiratory Triage & TB Detection API (v2.2 M-GAP)", **get_engine_info()}


@app.get("/health")
def health_check():
    model_loaded = get_model() is not None
    return {"status": "ok", "model_loaded": model_loaded, **get_engine_info()}


@app.post("/reload-model")
def reload_model_endpoint():
    """Reload model bundle without restarting the server (e.g., right after dropping v22_bundle/)."""
    load_model(force_reload=True)
    return {"status": "reloaded", **get_engine_info()}


app.include_router(predict.router, tags=["Predict"])
app.include_router(gradcam.router, tags=["Grad-CAM & Triage"])

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
