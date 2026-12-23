# Deep Fake Image Detection (No Dataset Mode)

This version runs as a single-image upload forensic detector:
- No local training required
- No dataset required
- Uses ELA + compression/block artifacts + noise inconsistency
- Can use pretrained model automatically if placed in `models/`

## Run

```powershell
cd Deep-Fake-Image-Detection
python app.py
```

Open the local Gradio URL and upload one image.

## Use a Pretrained Model (Recommended)

Place one file in `models/` with this name:
- `deepfake_model.onnx` (recommended)
- or `deepfake_model.keras`
- or `deepfake_model.h5`
- or TorchScript `deepfake_model.pt`

Then run:

```powershell
python app.py
```

The app auto-detects and uses the model.

## Download Model Utility

If you have a direct model URL:

```powershell
python -m src.download_model --url "<DIRECT_MODEL_URL>" --out models/deepfake_model.onnx
```

## Real-Time Mode

```powershell
cd Deep-Fake-Image-Detection
python -m src.realtime --camera 0 --every_n_frames 4
```

Controls:
- `q` quit
- `space` force one immediate analysis

## Output

- Real/Fake prediction
- Confidence
- Reliability note
- Forensic heatmap
- Artifact scores (ELA, block, noise)
