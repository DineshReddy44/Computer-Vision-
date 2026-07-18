# Computer-Vision-
OLO11-based UAV detection and tracking system on the DUT-Anti-UAV dataset using YOLO11n, ByteTrack, BoT-SORT, and TrackEval.
# YOLO11-Based UAV Detection and Tracking on DUT-Anti-UAV Dataset

## Project Overview

This project implements a complete UAV/drone detection and tracking pipeline using the **DUT-Anti-UAV dataset**. The main objective of the project is to detect UAVs from images using **YOLO11n** and then perform object tracking using **ByteTrack** and **BoT-SORT**.

The project starts from raw XML annotations, converts them into YOLO format, trains a YOLO11 object detection model, evaluates detection performance, runs prediction on test images, and finally applies tracking algorithms on UAV video sequences.

This project is useful for applications such as:

* UAV detection
* Drone surveillance
* Anti-UAV monitoring
* Object tracking
* Computer vision research
* Defense and security-based vision systems

---

## Dataset

The dataset used in this project is the **DUT-Anti-UAV dataset**.

The dataset contains two main parts:

```text
1. Detection dataset
2. Tracking dataset
```

For object detection, the dataset contains images and XML annotations. For tracking, the dataset contains video frame sequences and ground-truth tracking files.

### Detection Dataset Summary

| Split      | Number of Images |
| ---------- | ---------------: |
| Train      |            5,200 |
| Validation |            2,600 |
| Test       |            2,200 |
| Total      |           10,000 |

Additional dataset details:

| Item                       |  Count |
| -------------------------- | -----: |
| Total XML annotation files | 10,000 |
| Original UAV annotations   | 10,109 |
| Converted YOLO annotations | 10,108 |
| Invalid boxes skipped      |      1 |
| Empty label files          |      3 |
| Number of classes          |      1 |
| Class name                 |    UAV |

---

## Project Workflow

The project was completed in the following stages:

```text
1. Dataset folder setup
2. Original dataset checking
3. XML annotation analysis
4. XML-to-YOLO label conversion
5. YOLO label verification
6. YOLO11n training
7. Detection evaluation
8. Prediction on test images
9. Tracking dataset inspection
10. ByteTrack tracking
11. BoT-SORT tracking
12. TrackEval preparation
13. Tracking evaluation
14. ByteTrack vs BoT-SORT comparison
```

---

## Project Folder Structure

```text
Dut-Anit-UAV(DataSet)/
│
├── configs/
│   └── dut_antiuav.yaml
│
├── detection/
│   ├── train/
│   ├── val/
│   └── test/
│
├── detection_yolo/
│   ├── images/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   │
│   ├── labels/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   │
│   └── dut_antiuav.yaml
│
├── tracking/
│   ├── Anti-UAV-Tracking-V0/
│   └── Anti-UAV-Tracking-V0GT/
│
├── scripts/
│   ├── 01_check_dataset.py
│   ├── 02_convert_xml_to_yolo.py
│   ├── 03_verify_yolo_labels.py
│   ├── 04_train_yolo11.py
│   ├── 04_train_yolo11_full.py
│   ├── 05_evaluate_yolo11.py
│   ├── 06_predict_yolo11.py
│   ├── 07_check_tracking_dataset.py
│   ├── 08_run_bytetrack.py
│   ├── 09_run_botsort.py
│   ├── 10_prepare_tracking_evaluation.py
│   ├── 11_evaluate_tracking.py
│   └── fix_trackeval_numpy_aliases.py
│
├── outputs/
│   ├── models/
│   ├── metrics/
│   ├── runs/
│   └── tracking/
│
├── requirements.txt
└── README.md
```

---

## Annotation Conversion

The original annotations were available in XML format using Pascal VOC-style bounding boxes:

```text
xmin, ymin, xmax, ymax
```

YOLO requires labels in normalized format:

```text
class_id x_center y_center width height
```

The conversion formulas used were:

```text
x_center = ((xmin + xmax) / 2) / image_width

y_center = ((ymin + ymax) / 2) / image_height

width = (xmax - xmin) / image_width

height = (ymax - ymin) / image_height
```

The class label used in this project is:

```text
0: uav
```

---

## Model Used

The object detection model used in this project is:

```text
YOLO11n
```

The pretrained model used:

```text
yolo11n.pt
```

YOLO11n was fine-tuned on the DUT-Anti-UAV dataset using transfer learning.

### Why YOLO11n?

YOLO11n was selected because:

* It is lightweight.
* It trains faster than larger YOLO models.
* It is suitable for baseline UAV detection.
* It works well on limited GPU memory.
* It can be extended later to YOLO11s or YOLO11m for better accuracy.

---

## Training Configuration

The final YOLO11n model was trained using the following configuration:

| Parameter  | Value            |
| ---------- | ---------------- |
| Model      | YOLO11n          |
| Task       | Object Detection |
| Dataset    | DUT-Anti-UAV     |
| Classes    | 1                |
| Class Name | UAV              |
| Epochs     | 100              |
| Image Size | 960              |
| Device     | GPU              |
| Framework  | Ultralytics YOLO |
| Backend    | PyTorch          |

---

## Detection Evaluation Results

The trained YOLO11n model was evaluated on validation and test sets.

### Validation Results

| Metric    |  Value |
| --------- | -----: |
| Precision | 94.32% |
| Recall    | 86.15% |
| F1-score  | 90.05% |
| mAP50     | 91.00% |
| mAP50-95  | 58.82% |

### Test Results

| Metric    |  Value |
| --------- | -----: |
| Precision | 94.28% |
| Recall    | 91.36% |
| F1-score  | 92.80% |
| mAP50     | 94.44% |
| mAP50-95  | 64.01% |

The detection results show that the model performs strongly for UAV detection. The test precision of **94.28%** indicates that most predicted UAV detections are correct. The recall of **91.36%** shows that the model successfully detects most UAV objects in the test set.

The difference between mAP50 and mAP50-95 indicates that while the model detects UAVs well, precise bounding-box localization can still be improved, especially for small UAVs.

---

## Tracking Algorithms Used

After detection, the trained YOLO11n model was combined with two tracking algorithms:

```text
1. ByteTrack
2. BoT-SORT
```

### ByteTrack

ByteTrack associates detections across frames using detection confidence and motion-based matching. It is effective for real-time multi-object tracking and can use low-confidence detections to maintain object tracks.

### BoT-SORT

BoT-SORT improves tracking stability by using stronger association strategies. It is designed to reduce identity switches and maintain more consistent tracking IDs across frames.

---

## Tracking Evaluation

Tracking evaluation was performed using **TrackEval**.

The following metrics were used:

| Metric | Meaning                        |
| ------ | ------------------------------ |
| HOTA   | Overall tracking quality       |
| DetA   | Detection accuracy             |
| AssA   | Association accuracy           |
| MOTA   | Multi-object tracking accuracy |
| MOTP   | Localization precision         |
| IDF1   | Identity consistency score     |
| FP     | False positives                |
| FN     | False negatives                |
| IDSW   | Identity switches              |
| Frag   | Track fragmentation            |

The tracking evaluation was performed on **20 tracking sequences**.

---

## Final Tracking Results

| Tracker   |   HOTA |   DetA |   AssA |   MOTA |   MOTP |   IDF1 |   FP |   FN | IDSW | Frag | IDs |
| --------- | -----: | -----: | -----: | -----: | -----: | -----: | ---: | ---: | ---: | ---: | --: |
| ByteTrack | 39.253 | 49.171 | 32.180 | 49.100 | 76.106 | 39.881 | 5922 | 5123 |  264 |  623 | 452 |
| BoT-SORT  | 41.148 | 49.782 | 34.737 | 51.584 | 76.665 | 41.691 | 5952 | 4637 |  168 |  550 | 345 |

### Tracking Result Analysis

BoT-SORT performed better than ByteTrack overall.

BoT-SORT achieved:

* Higher HOTA
* Higher DetA
* Higher AssA
* Higher MOTA
* Higher MOTP
* Higher IDF1
* Fewer false negatives
* Fewer ID switches
* Fewer fragmented tracks
* Fewer unique tracking IDs

ByteTrack produced slightly fewer false positives, but BoT-SORT showed better identity consistency and overall tracking stability.

Therefore, **BoT-SORT was selected as the better tracker for this UAV tracking experiment**.

---

## Algorithms and Techniques Used

The major algorithms and techniques used in this project are:

```text
YOLO11n object detection
Transfer learning
Pascal VOC XML parsing
XML-to-YOLO annotation conversion
Bounding-box normalization
IoU calculation
Non-Maximum Suppression
Confidence thresholding
ByteTrack tracking
BoT-SORT tracking
TrackEval tracking evaluation
```

---

## Hardware and Software

### Software

```text
Python
PyTorch
Ultralytics YOLO
OpenCV
Pandas
NumPy
TrackEval
```

### Hardware

```text
GPU: NVIDIA GeForce RTX 5050 Laptop GPU
CUDA-enabled PyTorch
```

---

## How to Run the Project

### 1. Create virtual environment

```bash
python -m venv .venv
```

### 2. Activate environment

For Windows PowerShell:

```bash
.\.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Check detection dataset

```bash
python scripts/01_check_dataset.py
```

### 5. Convert XML annotations to YOLO format

```bash
python scripts/02_convert_xml_to_yolo.py
```

### 6. Verify YOLO labels visually

```bash
python scripts/03_verify_yolo_labels.py
```

### 7. Train YOLO11n

```bash
python scripts/04_train_yolo11_full.py
```

### 8. Evaluate YOLO11n

```bash
python scripts/05_evaluate_yolo11.py
```

### 9. Predict on test images

```bash
python scripts/06_predict_yolo11.py
```

### 10. Check tracking dataset

```bash
python scripts/07_check_tracking_dataset.py
```

### 11. Run ByteTrack

```bash
python scripts/08_run_bytetrack.py
```

### 12. Run BoT-SORT

```bash
python scripts/09_run_botsort.py
```

### 13. Prepare TrackEval data

```bash
python scripts/10_prepare_tracking_evaluation.py
```

### 14. Evaluate tracking

```bash
python scripts/11_evaluate_tracking.py
```

---

## Important Note

The dataset, trained weights, and generated output folders may be large. They are not recommended to be directly pushed to GitHub.

Recommended files to push:

```text
scripts/
configs/
README.md
requirements.txt
.gitignore
sample results
```

Recommended files/folders to ignore:

```text
.venv/
detection/
detection_yolo/
tracking/
outputs/
runs/
*.pt
*.mp4
*.avi
*.zip
```

---

## Conclusion

This project successfully implemented a complete UAV detection and tracking pipeline using the DUT-Anti-UAV dataset.

The YOLO11n detector achieved strong detection performance with:

```text
Test Precision: 94.28%
Test Recall: 91.36%
Test F1-score: 92.80%
Test mAP50: 94.44%
Test mAP50-95: 64.01%
```

For tracking, BoT-SORT performed better than ByteTrack across most major tracking metrics. It achieved higher HOTA, MOTA, IDF1, and fewer identity switches.

Overall, this project demonstrates a full deep learning-based UAV detection and tracking workflow using YOLO11, ByteTrack, BoT-SORT, and TrackEval.
