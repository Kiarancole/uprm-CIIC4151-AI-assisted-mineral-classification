# AI-Assisted Mineral Identification

A senior software engineering capstone project at the University of Puerto Rico at Mayagüez that uses computer vision to assist in mineral identification.

## Overview

The application classifies photographs of 15 supported minerals, providing the most likely mineral and its confidence score. When confidence falls below the established threshold, alternative predictions are displayed.

## Technical Approach

We trained and evaluated ResNet-18, EfficientNet-B0, and EfficientNet-B3 using PyTorch and TorchVision in Google Colab.

EfficientNet-B0 was selected for its balance of classification performance and computational cost. The final model was trained from scratch for 40 epochs on a dataset of 47,697 images, incorporating background removal and PCA-based techniques.

The application uses Streamlit for the frontend and FastAPI for the prediction service.

## Run Locally

### 1. Install dependencies

From the repository root:

```bash
python -m pip install -e ".[background]"
python -m pip install -r src/api/requirements.txt
python -m pip install -r src/web/requirements.txt
```

### 2. Start the API

```bash
python -m uvicorn api_main:app --app-dir src/api --host 127.0.0.1 --port 8000
```

### 3. Start the frontend

In a separate terminal:

```bash
python -m streamlit run src/web/app.py
```

Open http://localhost:8501 in your browser. Both services must remain running for predictions to work.

## Limitations

The classifier recognizes only the 15 supported minerals. Prediction performance may vary depending on image quality, lighting, and similarities between specimens. The application is not a substitute for expert identification or laboratory testing.

## Team

University of Puerto Rico at Mayagüez — Fall 2026

- Kiara N. Pérez Rivera
- Jorge L. Rivera González
- Cruz Y. Díaz Rivera

**Advisor:** Dr. Venkataramani Kumar
