from pathlib import Path
import random
import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]

YOLO_ROOT = PROJECT_ROOT / "detection_yolo"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "label_verification"
SUMMARY_PATH = PROJECT_ROOT / "outputs" / "metrics" / "label_verification_summary.txt"

SPLITS = ["train", "val", "test"]
IMG_EXTS = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]

CLASS_NAMES = {
    0: "uav"
}

NUM_SAMPLES_PER_SPLIT = 10


def find_image_by_stem(image_dir, stem):
    for ext in IMG_EXTS:
        image_path = image_dir / f"{stem}{ext}"
        if image_path.exists():
            return image_path
    return None


def yolo_to_xyxy(x_center, y_center, width, height, img_w, img_h):
    x_center *= img_w
    y_center *= img_h
    width *= img_w
    height *= img_h

    x1 = int(x_center - width / 2)
    y1 = int(y_center - height / 2)
    x2 = int(x_center + width / 2)
    y2 = int(y_center + height / 2)

    x1 = max(0, min(x1, img_w - 1))
    y1 = max(0, min(y1, img_h - 1))
    x2 = max(0, min(x2, img_w - 1))
    y2 = max(0, min(y2, img_h - 1))

    return x1, y1, x2, y2


def read_label_file(label_path):
    boxes = []
    invalid_lines = 0

    lines = label_path.read_text(encoding="utf-8").strip().splitlines()

    for line in lines:
        parts = line.strip().split()

        if len(parts) != 5:
            invalid_lines += 1
            continue

        try:
            cls_id = int(parts[0])
            x_center = float(parts[1])
            y_center = float(parts[2])
            width = float(parts[3])
            height = float(parts[4])

            values = [x_center, y_center, width, height]

            if cls_id not in CLASS_NAMES:
                invalid_lines += 1
                continue

            if not all(0 <= v <= 1 for v in values):
                invalid_lines += 1
                continue

            if width <= 0 or height <= 0:
                invalid_lines += 1
                continue

            boxes.append((cls_id, x_center, y_center, width, height))

        except Exception:
            invalid_lines += 1

    return boxes, invalid_lines


def draw_boxes(image_path, label_path, output_path):
    image = cv2.imread(str(image_path))

    if image is None:
        return False, 0, 0

    img_h, img_w = image.shape[:2]

    boxes, invalid_lines = read_label_file(label_path)

    for box in boxes:
        cls_id, x_center, y_center, width, height = box

        x1, y1, x2, y2 = yolo_to_xyxy(
            x_center, y_center, width, height, img_w, img_h
        )

        label = CLASS_NAMES[cls_id]

        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            image,
            label,
            (x1, max(y1 - 5, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    cv2.imwrite(str(output_path), image)

    return True, len(boxes), invalid_lines


def main():
    print("=" * 70)
    print("YOLO Label Verification")
    print("=" * 70)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)

    summary_lines = []

    total_labels = 0
    total_boxes = 0
    total_invalid_lines = 0
    total_empty_labels = 0
    total_missing_images = 0

    for split in SPLITS:
        print("-" * 70)
        print(f"Checking split: {split}")

        image_dir = YOLO_ROOT / "images" / split
        label_dir = YOLO_ROOT / "labels" / split
        split_output_dir = OUTPUT_DIR / split
        split_output_dir.mkdir(parents=True, exist_ok=True)

        label_files = sorted(label_dir.glob("*.txt"))

        split_labels = len(label_files)
        split_boxes = 0
        split_invalid_lines = 0
        split_empty_labels = 0
        split_missing_images = 0

        non_empty_label_files = []

        for label_path in label_files:
            image_path = find_image_by_stem(image_dir, label_path.stem)

            if image_path is None:
                split_missing_images += 1
                continue

            boxes, invalid_lines = read_label_file(label_path)

            split_boxes += len(boxes)
            split_invalid_lines += invalid_lines

            if len(boxes) == 0:
                split_empty_labels += 1
            else:
                non_empty_label_files.append(label_path)

        print(f"Label files        : {split_labels}")
        print(f"Boxes found        : {split_boxes}")
        print(f"Empty labels       : {split_empty_labels}")
        print(f"Invalid label rows : {split_invalid_lines}")
        print(f"Missing images     : {split_missing_images}")

        summary_lines.append(f"\nSplit: {split}")
        summary_lines.append(f"Label files        : {split_labels}")
        summary_lines.append(f"Boxes found        : {split_boxes}")
        summary_lines.append(f"Empty labels       : {split_empty_labels}")
        summary_lines.append(f"Invalid label rows : {split_invalid_lines}")
        summary_lines.append(f"Missing images     : {split_missing_images}")

        sample_files = random.sample(
            non_empty_label_files,
            min(NUM_SAMPLES_PER_SPLIT, len(non_empty_label_files))
        )

        print(f"Saving {len(sample_files)} visual samples to: {split_output_dir}")

        for idx, label_path in enumerate(sample_files, start=1):
            image_path = find_image_by_stem(image_dir, label_path.stem)

            output_path = split_output_dir / f"{split}_{idx}_{image_path.name}"

            success, box_count, invalid_count = draw_boxes(
                image_path,
                label_path,
                output_path
            )

            if not success:
                print(f"Could not read image: {image_path}")

        total_labels += split_labels
        total_boxes += split_boxes
        total_invalid_lines += split_invalid_lines
        total_empty_labels += split_empty_labels
        total_missing_images += split_missing_images

    print("=" * 70)
    print("Final Verification Summary")
    print("=" * 70)
    print(f"Total label files   : {total_labels}")
    print(f"Total boxes         : {total_boxes}")
    print(f"Total empty labels  : {total_empty_labels}")
    print(f"Invalid label rows  : {total_invalid_lines}")
    print(f"Missing images      : {total_missing_images}")

    summary_lines.append("\nFinal Verification Summary")
    summary_lines.append(f"Total label files   : {total_labels}")
    summary_lines.append(f"Total boxes         : {total_boxes}")
    summary_lines.append(f"Total empty labels  : {total_empty_labels}")
    summary_lines.append(f"Invalid label rows  : {total_invalid_lines}")
    summary_lines.append(f"Missing images      : {total_missing_images}")

    SUMMARY_PATH.write_text("\n".join(summary_lines), encoding="utf-8")

    print("\nVisual verification images saved at:")
    print(OUTPUT_DIR)

    print("\nSummary saved at:")
    print(SUMMARY_PATH)

    print("\nLabel verification completed.")


if __name__ == "__main__":
    main()