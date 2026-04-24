import os
import io
import torch
import numpy as np
from PIL import Image
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from src.config import DEVICE, CIFAR10_CLASSES, CIFAR10_MEAN, CIFAR10_STD, OUTPUT_DIR
from src.models import SelfPruningNetwork, PrunableLinear

MEAN = torch.tensor(CIFAR10_MEAN).view(3, 1, 1)
STD = torch.tensor(CIFAR10_STD).view(3, 1, 1)

model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    model_path = os.path.join(OUTPUT_DIR, "best_model.pth")

    model = SelfPruningNetwork().to(DEVICE)

    if os.path.exists(model_path):
        state_dict = torch.load(model_path, map_location=DEVICE, weights_only=True)
        model.load_state_dict(state_dict)
        print(f"[API] Loaded model from {model_path}")
    else:
        print(f"[API] WARNING: No trained model found at {model_path}")
        print(f"[API] Run `python -m src.main` to train first.")

    model.eval()
    yield
    print("[API] Shutting down.")


app = FastAPI(
    title="Self-Pruning Neural Network API",
    description="Inference API for a self-pruning CIFAR-10 classifier.",
    version="1.0.0",
    lifespan=lifespan,
)


class PredictionResult(BaseModel):
    predicted_class: str
    confidence: float
    class_probabilities: dict[str, float]


class ModelInfo(BaseModel):
    device: str
    total_params: int
    total_prunable_weights: int
    active_prunable_weights: int
    pruned_weights: int
    effective_params: int
    sparsity_pct_at_1e2: float
    sparsity_pct_at_1e3: float
    param_reduction_pct: float
    prunable_layers: list[dict]


def preprocess_image(image_bytes: bytes) -> torch.Tensor:
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {str(e)}")

    image = image.resize((32, 32), Image.BILINEAR)
    tensor = torch.from_numpy(np.array(image)).float().permute(2, 0, 1) / 255.0
    tensor = (tensor - MEAN) / STD
    return tensor.unsqueeze(0).to(DEVICE)


@app.get("/", tags=["General"])
async def root():
    return {
        "name": "Self-Pruning Neural Network API",
        "version": "1.0.0",
        "description": "CIFAR-10 classifier with dynamic weight pruning",
        "endpoints": {
            "GET /health": "Health check",
            "GET /model/info": "Model architecture and sparsity info",
            "POST /predict": "Classify a single image",
            "POST /predict/batch": "Classify multiple images",
        },
    }


@app.get("/health", tags=["General"])
async def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "device": str(DEVICE),
    }


@app.get("/model/info", response_model=ModelInfo, tags=["Model"])
async def get_model_info():
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    param_summary = model.get_parameter_summary(threshold=1e-2)
    sparsity_1e2 = model.compute_sparsity(threshold=1e-2)
    sparsity_1e3 = model.compute_sparsity(threshold=1e-3)

    layer_info = []
    for name, module in model.named_modules():
        if isinstance(module, PrunableLinear):
            gates = module.get_gates()
            active, total = module.get_num_active_params(threshold=1e-2)
            layer_info.append({
                "name": name,
                "shape": f"{module.in_features} x {module.out_features}",
                "total_weights": total,
                "active_weights": active,
                "sparsity_pct": ((total - active) / total) * 100.0,
                "gate_mean": float(gates.mean()),
                "gate_min": float(gates.min()),
                "gate_max": float(gates.max()),
            })

    return ModelInfo(
        device=str(DEVICE),
        total_params=param_summary["total_params"],
        total_prunable_weights=param_summary["total_prunable_weights"],
        active_prunable_weights=param_summary["active_prunable_weights"],
        pruned_weights=param_summary["pruned_weights"],
        effective_params=param_summary["effective_params"],
        sparsity_pct_at_1e2=sparsity_1e2,
        sparsity_pct_at_1e3=sparsity_1e3,
        param_reduction_pct=param_summary["param_reduction_pct"],
        prunable_layers=layer_info,
    )


@app.post("/predict", response_model=PredictionResult, tags=["Inference"])
async def predict(image: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    image_bytes = await image.read()
    tensor = preprocess_image(image_bytes)

    with torch.no_grad():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1).squeeze()

    predicted_idx = probabilities.argmax().item()
    confidence = probabilities[predicted_idx].item()

    class_probs = {
        CIFAR10_CLASSES[i]: round(probabilities[i].item(), 4)
        for i in range(10)
    }

    return PredictionResult(
        predicted_class=CIFAR10_CLASSES[predicted_idx],
        confidence=round(confidence, 4),
        class_probabilities=class_probs,
    )


@app.post("/predict/batch", tags=["Inference"])
async def predict_batch(images: list[UploadFile] = File(...)):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if len(images) > 32:
        raise HTTPException(status_code=400, detail="Maximum 32 images per batch request")

    results = []
    for img_file in images:
        image_bytes = await img_file.read()
        tensor = preprocess_image(image_bytes)

        with torch.no_grad():
            logits = model(tensor)
            probabilities = torch.softmax(logits, dim=1).squeeze()

        predicted_idx = probabilities.argmax().item()
        confidence = probabilities[predicted_idx].item()

        results.append({
            "filename": img_file.filename,
            "predicted_class": CIFAR10_CLASSES[predicted_idx],
            "confidence": round(confidence, 4),
        })

    return {"predictions": results, "count": len(results)}
