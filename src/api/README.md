# API Component

The FastAPI service receives mineral photographs through the `/predict` endpoint and returns classification results, confidence scores, and alternative predictions.

The service uses the trained EfficientNet-B0 model stored in `artifacts/final_model/`. Image preprocessing, background removal, and inference are handled by the shared model component.

See the [root README](../../README.md) for installation and startup instructions.
