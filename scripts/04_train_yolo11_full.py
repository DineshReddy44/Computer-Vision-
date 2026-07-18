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
# Full Training Settings
# -------------------------------
MODEL_NAME = "yolo11n.pt"
EXPERIMENT_NAME = "yolo11n_full_100epochs"

EPOCHS = 100
IMG_SIZE = 960
BATCH_SIZE = 4          # Safer for 8GB GPU. Later try 8 if memory allows.
PATIENCE = 30

if torch.cuda.is_available():
    DEVICE = 0
    print("GPU detected:", torch.cuda.get_device_name(0))
else:
    DEVICE = "cpu"
    print("GPU not detected. Training will run on CPU.")


def main():
    print("=" * 70)
    print("YOLO11 Full Training on DUT Anti-UAV")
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
        plots=True,
        pretrained=True
    )

    run_dir = OUTPUT_RUNS_DIR / EXPERIMENT_NAME
    best_model_path = run_dir / "weights" / "best.pt"
    last_model_path = run_dir / "weights" / "last.pt"

    print("\nFull training completed.")
    print(f"Run folder      : {run_dir}")
    print(f"Best model path : {best_model_path}")
    print(f"Last model path : {last_model_path}")

    if best_model_path.exists():
        copied_model_path = OUTPUT_MODELS_DIR / "yolo11n_full_100epochs_best.pt"
        shutil.copy2(best_model_path, copied_model_path)
        print(f"Best model copied to: {copied_model_path}")

    print("\nImportant output files:")
    print(f"Results CSV      : {run_dir / 'results.csv'}")
    print(f"Training curves  : {run_dir / 'results.png'}")
    print(f"Confusion matrix : {run_dir / 'confusion_matrix.png'}")
    print(f"PR curve         : {run_dir / 'PR_curve.png'}")


if __name__ == "__main__":
    main()