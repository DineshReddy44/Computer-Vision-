from pathlib import Path
from ultralytics import YOLO
import torch
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_YAML = PROJECT_ROOT / "detection_yolo" / "dut_antiuav.yaml"

# Change this depending on your training name
EXPERIMENT_NAME = "yolo11n_full_100epochs"


def resolve_model_path(exp_name):
    candidates = [
        PROJECT_ROOT / "outputs" / "models" / f"{exp_name}_best.pt",
        PROJECT_ROOT / "outputs" / "models" / f"{exp_name}.pt",
        PROJECT_ROOT / "outputs" / "runs" / "detect" / exp_name / "weights" / "best.pt",
        PROJECT_ROOT / "outputs" / "runs" / "detect" / exp_name / "weights" / "last.pt",
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    fallback_models = sorted((PROJECT_ROOT / "outputs" / "models").glob("*.pt"))
    if fallback_models:
        return fallback_models[-1]

    raise FileNotFoundError(
        f"No YOLO model found for experiment '{exp_name}'. Checked: "
        + ", ".join(str(path) for path in candidates)
    )


MODEL_PATH = resolve_model_path(EXPERIMENT_NAME)

METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
EVAL_RUNS_DIR = PROJECT_ROOT / "outputs" / "runs" / "detect"

METRICS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = 0 if torch.cuda.is_available() else "cpu"


def evaluate_model(split_name):
    print("=" * 70)
    print(f"Evaluating on {split_name} set")
    print("=" * 70)

    model = YOLO(str(MODEL_PATH))

    metrics = model.val(
        data=str(DATA_YAML),
        split=split_name,
        imgsz=960,
        batch=4,
        device=DEVICE,
        workers=0,
        plots=True,
        project=str(EVAL_RUNS_DIR),
        name=f"{EXPERIMENT_NAME}_{split_name}_evaluation",
        exist_ok=True
    )

    precision = metrics.box.mp
    recall = metrics.box.mr
    map50 = metrics.box.map50
    map50_95 = metrics.box.map

    if precision + recall > 0:
        f1_score = 2 * precision * recall / (precision + recall)
    else:
        f1_score = 0

    result = {
        "model": EXPERIMENT_NAME,
        "split": split_name,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "mAP50": map50,
        "mAP50-95": map50_95,
    }

    print(f"Precision  : {precision:.4f}")
    print(f"Recall     : {recall:.4f}")
    print(f"F1-score   : {f1_score:.4f}")
    print(f"mAP50      : {map50:.4f}")
    print(f"mAP50-95   : {map50_95:.4f}")

    return result


def main():
    print("=" * 70)
    print("YOLO11 DUT Anti-UAV Evaluation")
    print("=" * 70)

    print(f"Model path : {MODEL_PATH}")
    print(f"Data YAML  : {DATA_YAML}")
    print(f"Device     : {DEVICE}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    val_result = evaluate_model("val")
    test_result = evaluate_model("test")

    results = [val_result, test_result]

    df = pd.DataFrame(results)

    csv_path = METRICS_DIR / f"{EXPERIMENT_NAME}_evaluation_metrics.csv"
    txt_path = METRICS_DIR / f"{EXPERIMENT_NAME}_evaluation_metrics.txt"

    df.to_csv(csv_path, index=False)

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("YOLO11 DUT Anti-UAV Evaluation Metrics\n")
        f.write("=" * 50 + "\n\n")

        for result in results:
            f.write(f"Model      : {result['model']}\n")
            f.write(f"Split      : {result['split']}\n")
            f.write(f"Precision  : {result['precision']:.4f}\n")
            f.write(f"Recall     : {result['recall']:.4f}\n")
            f.write(f"F1-score   : {result['f1_score']:.4f}\n")
            f.write(f"mAP50      : {result['mAP50']:.4f}\n")
            f.write(f"mAP50-95   : {result['mAP50-95']:.4f}\n")
            f.write("-" * 50 + "\n")

    print("\nEvaluation completed.")
    print(f"CSV saved at : {csv_path}")
    print(f"TXT saved at : {txt_path}")


if __name__ == "__main__":
    main()