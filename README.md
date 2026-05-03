# Visual Anomaly Detection from a Robot's Perspective

A study of classical visual feature descriptors (**SIFT**, **ORB**, **HOG**) applied to anomaly detection in egocentric robot video, developed for the Computer Vision course at Bilkent University (MSc Computer Engineering).

## What this project does

The premise: a robot operating in a familiar environment should be able to flag frames that contain something *unusual* — an out-of-place object, an unexpected pose, a surface that has changed. Rather than training a deep model end-to-end, this project asks how far classical hand-crafted descriptors can take you on this problem when paired with a simple distance-to-normal scoring scheme.

For each frame from the input video stream the pipeline:

1. Converts the frame to grayscale.
2. Extracts three feature sets — **SIFT** keypoints, **ORB** keypoints, and a global **HOG** descriptor.
3. Visualizes the keypoint matches and HOG energy maps for qualitative inspection.
4. Aggregates descriptors across the trial and compares incoming frames against the learned "normal" descriptor distribution to flag anomalous frames.

The dataset is the **place-action egocentric robot dataset** (`place_action_test/test/trial_<id>/rgb/`), where each trial is a sequence of RGB frames captured from the robot's point of view.

## Files

| File | What it is |
|---|---|
| `main.ipynb` | End-to-end notebook: SIFT / ORB / HOG extraction, visualization, and anomaly scoring |
| `Project Report.pdf` | Full report |
| `Visual Anomaly Detection ... robot's perspective.pptx` | Final presentation |

## Running it

```bash
pip install opencv-python opencv-contrib-python scikit-image numpy
jupyter notebook main.ipynb
```

The notebook expects the place-action dataset to be available at `./place_action_test/test/`. The dataset is **not bundled** with the repo — see the report for the dataset reference.

## Stack

`Python` · `OpenCV` (`SIFT`, `ORB`) · `scikit-image` (`HOG`) · `NumPy` · `Jupyter`

## Course

CS 554 — Computer Vision, Bilkent University.
