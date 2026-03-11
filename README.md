# 🎭 SentiScope — Fine-Tuned Sentiment & Emotion Classifier

> DistilBERT fine-tuned with QLoRA on 45,000+ multi-domain samples. Deployed as a FastAPI REST endpoint with 45ms inference latency.

![Python](https://img.shields.io/badge/Python-3.11-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.4-orange) ![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow) ![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)

## 📊 Results
| Metric | Score |
|--------|-------|
| F1-Score (Weighted) | **93.4%** |
| Accuracy | 94.1% |
| vs GPT-3.5 zero-shot | **+8.2% F1** |
| Inference Latency | **45ms** (ONNX) |
| Training Parameters | 0.6M / 67M (LoRA) |

## 🛠️ Tech Stack
- **Base Model**: DistilBERT-base-uncased
- **Fine-tuning**: QLoRA (r=16, only 0.9% of params trained)
- **Training**: Hugging Face Trainer + Weights & Biases
- **Serving**: FastAPI + ONNX Runtime
- **Optimization**: ONNX export → 220ms → **45ms**

## 🚀 Quick Start
```bash
git clone https://github.com/Vaibhavsonava2005/sentiscope
cd sentiscope
pip install -r requirements.txt

# Train (or skip if using pretrained)
python train.py

# Start API server
uvicorn inference:app --reload --port 8000
```

## 📡 API Usage
```bash
# Single prediction
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "This product is absolutely amazing!"}'

# Response:
# {"label": "positive", "emoji": "😊", "confidence": 0.9823, "latency_ms": 43.2}

# Batch prediction
curl -X POST "http://localhost:8000/batch" \
  -d '{"texts": ["Great!", "Not good", "It was okay"]}'
```

## 🧑‍💻 Author
**Vaibhav Sonava** — AI/ML Engineer | [LinkedIn](https://r.listwr.me/tyFTI4) | [GitHub](https://github.com/Vaibhavsonava2005)
