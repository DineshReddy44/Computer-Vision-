from pathlib import Path
from ultralytics import YOLO
import torch
import shutil

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_YAML = PROJECT_ROOT / "detection_yolo" / "dut_antiuav.yaml"
OUTPUT_RUNS_DIR = PROJECT_ROOT / "outputs" / "runs" / "detect"
OUTPUT_MODELS_DIR = PROJECT_ROOT / "outputs" / "models"

OUTPUT_MODELS_DIR.mkdir(parents=True, exist_ok=True)

# -------------------------------
# Training settings
# -------------------------------
MODEL_NAME = "yolo11n.pt"        # First baseline model
EXPERIMENT_NAME = "yolo11n_test_3epochs"

EPOCHS = 3                       # Small test training
IMG_SIZE = 640
BATCH_SIZE = 8
PATIENCE = 20

# Use GPU if available
DEVICE = 0 if torch.cuda.is_available() else "cpu"


def main():
    print("=" * 70)
    print("YOLO11 DUT Anti-UAV Training")
    print("=" * 70)

    print(f"Project root : {PROJECT_ROOT}")
    print(f"Data YAML    : {DATA_YAML}")
    print(f"Model        : {MODEL_NAME}")
    print(f"Epochs       : {EPOCHS}")
    print(f"Image size   : {IMG_SIZE}")
    print(f"Batch size   : {BATCH_SIZE}")
    print(f"Device       : {DEVICE}")

    if not DATA_YAML.exists():
        raise FileNotFoundError(f"YAML file not found: {DATA_YAML}")

    model = YOLO(MODEL_NAME)

    results = model.train(
        data=str(DATA_YAML),
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,
        workers=0,
        patience=PATIENCE,
        project=str(OUTPUT_RUNS_DIR),
        name=EXPERIMENT_NAME,
        exist_ok=True,
        plots=True
    )

    run_dir = OUTPUT_RUNS_DIR / EXPERIMENT_NAME
    best_model_path = run_dir / "weights" / "best.pt"
    last_model_path = run_dir / "weights" / "last.pt"

    print("\nTraining completed.")
    print(f"Run folder      : {run_dir}")
    print(f"Best model path : {best_model_path}")
    print(f"Last model path : {last_model_path}")

    if best_model_path.exists():
        copied_model_path = OUTPUT_MODELS_DIR / "yolo11n_test_3epochs_best.pt"
        shutil.copy2(best_model_path, copied_model_path)
        print(f"Best model copied to: {copied_model_path}")

    print("\nCheck these files after training:")
    print(f"Results CSV        : {run_dir / 'results.csv'}")
    print(f"Confusion matrix   : {run_dir / 'confusion_matrix.png'}")
    print(f"Training curves    : {run_dir / 'results.png'}")


if __name__ == "__main__":
    main()