from pathlib import Path
from ultralytics import YOLO
import torch
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Change this based on your trained experiment name
EXPERIMENT_NAME = "yolo11n_full_100epochs"

MODEL_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "runs"
    / "detect"
    / EXPERIMENT_NAME
    / "weights"
    / "best.pt"
)

TEST_IMAGES_DIR = PROJECT_ROOT / "detection_yolo" / "images" / "test"

PREDICT_RUNS_DIR = PROJECT_ROOT / "outputs" / "runs" / "detect"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"

PREDICT_NAME = f"{EXPERIMENT_NAME}_test_predictions"

IMG_SIZE = 960
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.7

DEVICE = 0 if torch.cuda.is_available() else "cpu"


def main():
    print("=" * 70)
    print("YOLO11 DUT Anti-UAV Test Prediction")
    print("=" * 70)

    print(f"Model path      : {MODEL_PATH}")
    print(f"Test images     : {TEST_IMAGES_DIR}")
    print(f"Image size      : {IMG_SIZE}")
    print(f"Confidence      : {CONF_THRESHOLD}")
    print(f"Device          : {DEVICE}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not TEST_IMAGES_DIR.exists():
        raise FileNotFoundError(f"Test images folder not found: {TEST_IMAGES_DIR}")

    model = YOLO(str(MODEL_PATH))

    results = model.predict(
        source=str(TEST_IMAGES_DIR),
        imgsz=IMG_SIZE,
        conf=CONF_THRESHOLD,
        iou=IOU_THRESHOLD,
        device=DEVICE,
        save=True,
        save_txt=True,
        save_conf=True,
        project=str(PREDICT_RUNS_DIR),
        name=PREDICT_NAME,
        exist_ok=True,
        stream=True
    )

    prediction_summary = []

    total_images = 0
    total_predictions = 0

    for result in results:
        total_images += 1

        image_name = Path(result.path).name
        boxes = result.boxes

        if boxes is not None and len(boxes) > 0:
            num_predictions = len(boxes)
            confidences = boxes.conf.cpu().numpy().tolist()

            max_conf = max(confidences)
            avg_conf = sum(confidences) / len(confidences)
        else:
            num_predictions = 0
            max_conf = 0
            avg_conf = 0

        total_predictions += num_predictions

        prediction_summary.append({
            "image_name": image_name,
            "num_predictions": num_predictions,
            "max_confidence": max_conf,
            "avg_confidence": avg_conf
        })

    df = pd.DataFrame(prediction_summary)

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = METRICS_DIR / f"{EXPERIMENT_NAME}_test_prediction_summary.csv"
    df.to_csv(csv_path, index=False)

    output_folder = PREDICT_RUNS_DIR / PREDICT_NAME

    print("\nPrediction completed.")
    print(f"Total test images     : {total_images}")
    print(f"Total predictions     : {total_predictions}")
    print(f"Prediction images at  : {output_folder}")
    print(f"Prediction labels at  : {output_folder / 'labels'}")
    print(f"Summary CSV saved at  : {csv_path}")


if __name__ == "__main__":
    main()