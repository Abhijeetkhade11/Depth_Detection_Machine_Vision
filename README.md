# 🔭 Depth Vision

Simple depth estimation app with object detection and pixel-level distance measurement.

## Folder Structure

```
depth_app/
├── app.py              ← Run this
├── models.py           ← All model logic
├── requirements.txt
├── checkpoints/
│   ├── model1_depth_estimator.pth        ← copy here
│   └── model2_object_depth_detector.pth  ← copy here
└── README.md
```

## Setup

```bash
# 1. Copy your checkpoints
cp /path/to/model1_depth_estimator.pth  checkpoints/

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run
python app.py

# Open http://localhost:7860
```

## Features

| Feature | Description |
|---------|-------------|
| Model 1 Depth | U-Net ResNet-50 trained on your data |
| Ensemble Depth | 40% U-Net + 60% MiDaS |
| Object Detection | YOLOv8m with distance labels |
| Click-to-Measure | Click any pixel → distance in metres |
| Risk Zones | 🔴 <1m  🟡 <2.5m  🟠 <5m  🟢 >5m |

## Settings

- **Max Scene Depth** — set to your scene's approximate max distance (e.g. 5m indoor, 30m outdoor)
- **Detection Confidence** — lower value = more detections
- **Colourmap** — colour scheme for depth maps

## Improving Distance Accuracy

Set **Max Scene Depth** to match your actual scene. For indoor rooms use 5–8m, for outdoor use 20–50m.
