# Tube Orientation Detection using YOLO

A computer vision pipeline for detecting tube orientation and verifying the angle of the tube using a trained YOLO model.

# Overview

This project contains:

- YOLO model training pipeline
- Tube segmentation and orientation verification
- Angle detection and validation
- Final processed outputs stored in `output.zip`

# 1. Training the YOLO Model

The first part of the project is used for training the YOLO model on the tube orientation dataset.

## Steps

### Step 1: Unzip the Dataset

Extract the dataset files into your desired directory.

### Step 2: Update Dataset Path

Open the `data.yaml` file and enter the correct dataset path.

Example:

```yaml
train: path/to/train/images
val: path/to/val/images
```

### Step 3: Run the Training Script

```bash
python train.py
```

This will train the YOLO model on the dataset.

---

# 2. Tube Orientation Verification and Final Output

The second part performs:

- Tube segmentation
- Orientation verification
- Angle detection
- Final output generation

## Steps

### Step 1: Update Required Paths

Inside `segment.py`, provide the correct paths for:

- Trained YOLO model
- CSV annotation file
- Image dataset

### Step 2: Run the Segmentation Script

```bash
python segment.py
```

The script will process the images and generate the final outputs.

---

# Final Output

The processed outputs are available inside:

```bash
output.zip
```

This contains the final segmented images along with tube orientation and angle verification results.

---

# Requirements

Install the required dependencies before running the project.

```bash
pip install -r requirements.txt
```

# Usage Summary

| Task | File |
|------|------|
| Train YOLO Model | `train.py` |
| Segment & Verify Orientation | `segment.py` |
| Final Results | `output.zip` |

---
