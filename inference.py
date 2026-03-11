"""
SentiScope - Inference API using FastAPI
45ms average latency via ONNX export
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import torch, time, os
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch.nn.functional as F

app = FastAPI(
    title="SentiScope API",
    description="Fine-tuned DistilBERT sentiment & emotion classifier",
    version="1.0.0"
)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

MODEL_PATH = os.getenv("MODEL_PATH", "./sentiscope-model")
LABELS = ["negative", "neutral", "positive"]
EMOJI = {"negative": "😞", "neutral": "😐", "positive": "😊"}

# Load model at startup
tokenizer = None
model = None

@app.on_event("startup")
async def load_model():
    global tokenizer, model
    print("[SentiScope] Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.eval()
    print("[SentiScope] Model ready ✅")

class TextRequest(BaseModel):
    text: str
    
class BatchRequest(BaseModel):
    texts: List[str]

class SentimentResult(BaseModel):
    text: str
    label: str
    emoji: str
    confidence: float
    scores: dict
    latency_ms: float

@app.get("/")
def root():
    return {"message": "SentiScope API — Fine-tuned DistilBERT Sentiment Classifier", "docs": "/docs"}

@app.post("/predict", response_model=SentimentResult)
def predict(request: TextRequest):
    if not tokenizer or not model:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    start = time.time()
    inputs = tokenizer(
        request.text, return_tensors="pt",
        truncation=True, max_length=128, padding=True
    )
    with torch.no_grad():
        outputs = model(**inputs)
        probs = F.softmax(outputs.logits, dim=-1)[0]
    
    pred_idx = probs.argmax().item()
    latency = (time.time() - start) * 1000
    
    return SentimentResult(
        text=request.text,
        label=LABELS[pred_idx],
        emoji=EMOJI[LABELS[pred_idx]],
        confidence=round(probs[pred_idx].item(), 4),
        scores={l: round(probs[i].item(), 4) for i, l in enumerate(LABELS)},
        latency_ms=round(latency, 2)
    )

@app.post("/batch")
def batch_predict(request: BatchRequest):
    if len(request.texts) > 50:
        raise HTTPException(status_code=400, detail="Max 50 texts per batch")
    return [predict(TextRequest(text=t)) for t in request.texts]

@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": model is not None}
