# 🥊 MMA Vision
### AI-Powered MMA Sparring Analysis

MMA Vision is an experimental computer vision system designed to analyse MMA sparring footage and extract structured combat-action information.

By combining YOLO-based action detection, pose estimation, multi-object tracking, and temporal event grouping, MMA Vision attempts to identify combat actions, maintain fighter identities, and generate per-fighter statistics from video footage.

The project explores the application of deep learning and computer vision to combat sports analytics.

![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c?logo=pytorch)
![YOLO](https://img.shields.io/badge/YOLO-Ultralytics-purple)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green?logo=opencv)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red?logo=streamlit)
![Status](https://img.shields.io/badge/Status-Experimental-orange)

---

## Demo

<!-- Add your demo GIF here -->
![MMA Vision Demo](assets/demo.gif)

## Overview

MMA Vision takes sparring footage containing two fighters and processes it to extract candidate combat events.

The system aims to:

- Recognize punches, kicks, and grappling actions.
- Track fighters across video frames.
- Maintain Fighter A and Fighter B identities.
- Associate detected actions with individual fighters.
- Group frame-level detections into temporal events.
- Generate fighter-specific statistics and a fight timeline.
- Export detected events as CSV.

## Features

### Action Recognition
Uses a YOLO-based action detection model to identify:
- Punches
- Kicks
- Grappling
- Standing

### Fighter Tracking
Uses YOLO11n-Pose and ByteTrack to detect and track people across video frames.

### Fighter Identity Assignment
An identity management component uses appearance-based information to maintain Fighter A and Fighter B assignments.

### Temporal Event Grouping
Frame-level action detections are grouped into candidate events based on:
- Action type
- Fighter attribution
- Temporal proximity

### Interactive Dashboard
A Streamlit application provides:
- Video upload and annotated processing preview.
- Fighter A vs Fighter B statistics.
- Action distribution.
- Fight timeline.
- Timestamped event log.
- CSV export.

## System Architecture

```text
             Sparring Video
                    |
                    v
             Frame Extraction
                    |
          +---------+---------+
          |                   |
          v                   v
    Action Detection     Pose Estimation
          |                   |
          |                ByteTrack
          |                   |
          |                   v
          |             Fighter Tracking
          |                   |
          |                   v
          |             Identity Manager
          |                   |
          +---------+---------+
                    |
                    v
             Action Attribution
                    |
                    v
            Temporal Grouping
                    |
                    v
             Event Generation
                    |
                    v
             Fight Statistics
                    |
                    v
            Streamlit Dashboard
```

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python |
| Deep Learning | PyTorch |
| Action Detection | Ultralytics YOLO |
| Pose Estimation | YOLO11n-Pose |
| Multi-Object Tracking | ByteTrack |
| Video Processing | OpenCV |
| Data Processing | Pandas |
| Frontend | Streamlit |

## Project Structure

```text
mma-vision/
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── pipeline.py
│   ├── IdentityManager.py
│   └── bytetrack_custom.yaml
├── external/
│   └── mma-action-yolo/
├── models/
├── data/
│   ├── raw/
│   └── processed/
└── assets/
    ├── screenshots/
    └── demo.gif
```

## Installation

### Prerequisites

- Python 3.10 or newer.
- NVIDIA GPU recommended.
- CUDA-compatible PyTorch installation recommended.

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd mma-vision
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

For GPU acceleration, install the appropriate PyTorch build for your CUDA environment using the official [PyTorch installation guide](https://pytorch.org/get-started/locally/).

### 4. Configure model weights

The action detection model is expected at:

```text
external/mma-action-yolo/best.pt
```

The pose estimation model is loaded through Ultralytics:

```text
yolo11n-pose.pt
```

Model weights are not included in this repository. Obtain the required weights from their original sources and follow their respective licensing requirements.

### 5. Run the application

```bash
streamlit run app.py
```

Open the local URL provided by Streamlit, upload a sparring video, and start the analysis.

## Output

MMA Vision generates candidate events with the following information:

| Field | Description |
|---|---|
| Fighter | Fighter A, Fighter B, or Unknown |
| Action | Punch, kick, or grappling |
| Start Time | Beginning of the grouped event |
| End Time | End of the grouped event |
| Confidence | Maximum detection confidence |
| Detections | Number of frame-level detections grouped into the event |

The dashboard aggregates these events into fighter-specific statistics and provides CSV export.

## Limitations

MMA Vision is an experimental proof of concept, not a production-grade fight analysis system.

- Action recognition depends on the performance of the underlying detection model.
- Fighter identity assignment can be affected by occlusion and overlapping fighters.
- Some actions cannot be confidently attributed to either fighter.
- A grouped event does not necessarily represent one individual strike.
- Candidate event counts should not be interpreted as verified punch or kick counts.
- Performance depends on video quality, camera positioning, and available hardware.

## Future Improvements

- Improve fighter identity consistency during occlusion.
- Improve action-to-fighter attribution.
- Evaluate recognition accuracy against manually annotated footage.
- Explore more robust temporal action recognition.
- Optimize inference speed for longer videos.

## Acknowledgements

- [Ultralytics](https://github.com/ultralytics/ultralytics) for YOLO and pose estimation.
- [OpenCV](https://opencv.org/) for video processing.
- [Streamlit](https://streamlit.io/) for the application interface.
- The original authors of the action detection model used in this project.

<!-- Add the original action model repository and licence here. -->

---

**MMA Vision — Turning sparring footage into structured fight insights.**