# Climbing Video Analysis Pipeline

Computer vision pipeline for analyzing indoor rock climbing videos. Detects climbing holds, tracks the climber's body, and estimates hand/foot positions relative to holds.

## Pipeline Overview

1. **Hold Detection** — YOLOv11m fine-tuned on ~6,800 labeled climbing wall images to detect holds (mAP50: 0.874)
2. **Climber Tracking** — SAM 2 (Segment Anything Model 2) segments and tracks the climber across video frames
3. **Pose Estimation** — ViTPose estimates body keypoints (wrists, ankles) per frame, with temporal smoothing

## Notebooks

- `notebooks/climbing_hold_yolo_detector.ipynb` — Training the hold detector on Colab (L4 GPU recommended)
- `notebooks/SAM2_climbing_beta.ipynb` — Full video analysis pipeline: SAM2 tracking + ViTPose + hold detection

## Data Sources

- [Climbing Holds and Volumes](https://universe.roboflow.com/blackcreed-xpgxh/climbing-holds-and-volumes) (Roboflow)
- [Just Hold](https://universe.roboflow.com/jm-studio/just-hold) (Roboflow)
- Video frames hosted on S3: `s3://sam2-climbing/video_frames`

## Weights

- `weights/hold_detector_yolov11m.pt` — Fine-tuned YOLOv11m hold detector (not tracked in git; ~40 MB)

## Setup

Both notebooks are designed to run on **Google Colab** with a GPU runtime (L4 or A100 recommended).

```bash
pip install ultralytics transformers timm opencv-python matplotlib
pip install --no-deps 'git+https://github.com/facebookresearch/sam2.git'
```
