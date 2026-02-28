# SeedGuard Pro — AI Fake Seed Detection

A FastAPI-powered web application for detecting counterfeit seeds using MobileNetV3 deep learning with explainable AI (Grad-CAM heatmaps).

## Features

- **Real-time inference**: Upload seed images for instant authenticity predictions
- **Explainability**: Grad-CAM heatmaps show which image regions influenced the decision
- **High precision**: F0.5-optimized model for minimal false positives
- **Modern UI**: Responsive Tailwind CSS frontend with real-time results

## Setup

### 1. Install Dependencies

```bash
pip install fastapi uvicorn torch torchvision timm opencv-python pillow
```

### 2. Prepare Model

Generate a dummy model file for testing:

```bash
python create_dummy_model.py
```

This creates `best_model.pth`. For production, replace with your trained model weights.

### 3. Run the Server

```bash
python -m uvicorn app:app --host 0.0.0.0 --port 8000
```

Server runs at `http://localhost:8000`

## API Endpoints

### GET /
Returns the web UI (HTML).

### POST /predict
Accepts a multipart `file` upload (image/jpeg, image/png).

**Request:**
```
curl -F "file=@seed.jpg" http://localhost:8000/predict
```

**Response:**
```json
{
  "label": "GENUINE",
  "confidence": "50.16%",
  "heatmap": "data:image/jpeg;base64,..."
}
```

## Project Structure

```
seed-guard-app/
├── app.py                      # FastAPI server
├── model_utils.py              # Model, transforms, Grad-CAM
├── best_model.py               # Script to save model weights
├── best_model.pth              # Trained model (binary)
├── create_dummy_model.py       # Generate dummy model for testing
├── test_client.py              # Quick test script
├── static/
│   └── style.css               # Custom styles
├── templates/
│   └── index.html              # Web UI
└── README.md                   # This file
```

## Key Files

- **[app.py](app.py)** — FastAPI route handlers, image preprocessing, response formatting
- **[model_utils.py](model_utils.py)** — `FakeSeedModel` class, image transforms, robust Grad-CAM implementation
- **[templates/index.html](templates/index.html)** — Interactive web interface with Tailwind CSS + FontAwesome

## Grad-CAM Implementation

The `generate_gradcam()` function in `model_utils.py` uses `torch.autograd.grad()` to compute gradients of the model output w.r.t. feature maps from the final convolutional layer. The approach:

1. Register a forward hook on `model.backbone.conv_head`
2. Perform a forward pass and save activations
3. Compute gradients using `torch.autograd.grad(score, activations)`
4. Compute neuron importance weights (gradient average-pooling)
5. Generate weighted activation sum, post-process, and resize to 224×224

If Grad-CAM fails, the function gracefully falls back to a Gaussian-blurred input map.

## Troubleshooting

**Model not found error:**
```
FileNotFoundError: best_model.pth
```
Run `python create_dummy_model.py` to generate a dummy model.

**500 error on `/predict`:**
Check server logs for full traceback. Common causes:
- Image format not supported (ensure JPEG/PNG)
- Model device mismatch (check `DEVICE` in `app.py`)
- Missing dependencies (re-run pip install)

**Heatmap is blank/solid:**
This usually means the Grad-CAM fallback was triggered (check server logs). Ensure the model architecture matches `mobilenetv3_small_100`.

## Development

### Quick Test

```bash
python test_client.py
```

Generates a synthetic image and POSTs to `/predict`, printing the response.

### Production Deployment

For production, consider:
- Use `gunicorn` + `uvicorn` workers: `gunicorn app:app -w 4 -k uvicorn.workers.UvicornWorker`
- Enable CORS if needed: add `CORSMiddleware` to FastAPI app
- Use GPU: ensure PyTorch/CUDA are properly installed; model will use GPU automatically
- Load model from cloud storage (S3, etc.) instead of local file
- Add request validation and error handling for edge cases

## License

Internal use only.
