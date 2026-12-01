# Campus Surveillance & Human Activity Monitoring

A practical computer vision case study implementing **pedestrian detection (recognition)** and **dense optical flow (motion estimation)** on real-world elevated CCTV footage, fused into an end-to-end activity monitoring pipeline.

## Overview

- **Application Domain:** Campus / Facility Surveillance and Human Activity Monitoring
- **Primary Technique (Recognition):** Pedestrian detection using **HOG (Histogram of Oriented Gradients) + Linear SVM**
- **Supporting Technique (Motion Estimation):** Dense Optical Flow using the **Farneback method**
- **Input Dataset:** OpenCV's official sample surveillance clip (`vtest.avi`) — 795 frames at 10.0 FPS (`768x576`), captured from a fixed elevated camera overlooking a campus walkway.

## Repository Contents

- [`CV_Case_Study_Implementation.ipynb`](CV_Case_Study_Implementation.ipynb) — Self-contained Jupyter / Google Colab notebook with full implementation, visualizations, and saved cell outputs.

## Pipeline Architecture

```text
Input Video (CCTV feed: vtest.avi)
        │
        ▼
Preprocessing (grayscale conversion + histogram equalization)
        │
        ├──► Technique 1: HOG + Linear SVM Pedestrian Detection ──► Bounding boxes (who / where)
        │
        └──► Technique 2: Farneback Dense Optical Flow ──────────► Motion vectors (direction / speed)
                                                                          │
                                                                          ▼
                                                    Fusion Layer: Sample flow vectors inside
                                                    each detected pedestrian bounding box
                                                                          │
                                                                          ▼
                                                    Per-Pedestrian Motion Decision Label
                                                    (e.g., MOVING LEFT / MOVING RIGHT / STATIONARY)
```

## Implemented Stages & Outputs

1. **Pedestrian Detection (HOG + Linear SVM):**
   - Preprocesses frames with grayscale conversion and `cv2.equalizeHist` to improve local edge contrast under outdoor lighting.
   - Runs `cv2.HOGDescriptor_getDefaultPeopleDetector()` with multi-scale sliding windows (`winStride=(4,4)`, `padding=(8,8)`, `scale=1.03`) and filters confident detections (`weight > 0.3`).

2. **Dense Optical Flow (Farneback):**
   - Computes dense pixel-level motion vectors between Frame A (`t = 30`) and Frame B (`t = 33`).
   - Visualizes motion using both HSV color-coded flow maps and overlaid arrow vector fields.

3. **Fusion Layer & Activity Decision:**
   - Restricts optical flow sampling to pixels inside each detected pedestrian's bounding box.
   - Assigns a per-pedestrian motion label and mean speed (e.g., `MOVING RIGHT`, `MOVING LEFT`).

4. **Extended Analysis:**
   - **HOG Gradient Visualization:** Renders `8x8` cell gradient-orientation glyphs via `scikit-image` (`6,840`-dimensional feature vector for a cropped detection).
   - **Multi-Frame Pedestrian Trajectories:** Runs HOG detection every 5 frames across the first 200 frames and links detections via nearest-neighbor centroid tracking (retaining 6 sustained pedestrian tracks).
   - **Full-Video Foot-Traffic Density Heatmap:** Aggregates 379 detections across 80 sampled frames over the entire clip to highlight high-traffic walkway regions and persistent false-positive locations.
   - **Continuous Annotated Video Pipeline:** Runs the fused detection + flow + decision pipeline across 90 consecutive frames (re-running HOG every 3rd frame) and exports `pipeline_output.mp4`.

## Observed Limitations

- **Merged Detections:** Stationary objects near moving pedestrians (such as the parked van near a pedestrian group) can occasionally be merged into a single oversized bounding box, reducing the reliability of the fused motion label for that box.
- **Persistent False Positives:** Static background structures with vertical edge patterns can trigger recurring low/medium-confidence false positives in fixed locations, visible in the full-video density heatmap.

## Requirements & Running Locally

The notebook is self-contained and designed for Google Colab or local Jupyter environments:

```bash
pip install opencv-python-headless numpy matplotlib scikit-image
```

Open [`CV_Case_Study_Implementation.ipynb`](CV_Case_Study_Implementation.ipynb) and run all cells; the notebook automatically downloads `vtest.avi` from the official OpenCV repository.
