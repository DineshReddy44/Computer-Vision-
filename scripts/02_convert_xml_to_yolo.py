from pathlib import Path
import xml.etree.ElementTree as ET
from PIL import Image
from collections import Counter
import shutil

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ORIGINAL_DETECTION_ROOT = PROJECT_ROOT / "detection"
YOLO_OUTPUT_ROOT = PROJECT_ROOT / "detection_yolo"
CONFIGS_ROOT = PROJECT_ROOT / "configs"

SPLITS = ["train", "val", "test"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

CLASS_NAME = "uav"
CLASS_ID = 0

# Set True only if you want to recreate detection_yolo from zero
CLEAN_OUTPUT = True


def get_split_base(split_name):
    """
    Your dataset structure is:
    detection/train/train/img
    detection/train/train/xml

    detection/val/val/img
    detection/val/val/xml

    detection/test/test/img
    detection/test/test/xml
    """

    nested_path = ORIGINAL_DETECTION_ROOT / split_name / split_name
    direct_path = ORIGINAL_DETECTION_ROOT / split_name

    if (nested_path / "img").exists() and (nested_path / "xml").exists():
        return nested_path

    if (direct_path / "img").exists() and (direct_path / "xml").exists():
        return direct_path

    raise FileNotFoundError(f"Could not find img/xml folders for split: {split_name}")


def get_image_size(image_path, xml_root):
    """
    Try to read image width and height from XML.
    If XML does not contain size, read actual image using PIL.
    """

    size = xml_root.find("size")

    if size is not None:
        width = size.findtext("width")
        height = size.findtext("height")

        if width is not None and height is not None:
            return int(float(width)), int(float(height))

    with Image.open(image_path) as img:
        width, height = img.size

    return width, height


def voc_to_yolo_bbox(xmin, ymin, xmax, ymax, img_width, img_height):
    """
    Convert Pascal VOC bbox format to YOLO format.

    VOC format:
    xmin, ymin, xmax, ymax

    YOLO format:
    x_center, y_center, width, height

    All YOLO values must be normalized between 0 and 1.
    """

    xmin = float(xmin)
    ymin = float(ymin)
    xmax = float(xmax)
    ymax = float(ymax)

    # Clip box values inside image boundary
    xmin = max(0, min(xmin, img_width - 1))
    xmax = max(0, min(xmax, img_width - 1))
    ymin = max(0, min(ymin, img_height - 1))
    ymax = max(0, min(ymax, img_height - 1))

    # Invalid box check
    if xmax <= xmin or ymax <= ymin:
        return None

    x_center = ((xmin + xmax) / 2) / img_width
    y_center = ((ymin + ymax) / 2) / img_height
    box_width = (xmax - xmin) / img_width
    box_height = (ymax - ymin) / img_height

    return x_center, y_center, box_width, box_height


def convert_one_xml_to_yolo(xml_path, image_path):
    """
    Converts one XML file into YOLO label lines.
    """

    label_lines = []
    invalid_boxes = 0
    object_count = 0

    try:
        root = ET.parse(xml_path).getroot()
        img_width, img_height = get_image_size(image_path, root)

        for obj in root.findall(".//object"):
            object_count += 1

            box = obj.find("bndbox")

            if box is None:
                invalid_boxes += 1
                continue

            xmin = box.findtext("xmin")
            ymin = box.findtext("ymin")
            xmax = box.findtext("xmax")
            ymax = box.findtext("ymax")

            if None in [xmin, ymin, xmax, ymax]:
                invalid_boxes += 1
                continue

            yolo_box = voc_to_yolo_bbox(
                xmin, ymin, xmax, ymax, img_width, img_height
            )

            if yolo_box is None:
                invalid_boxes += 1
                continue

            x_center, y_center, box_width, box_height = yolo_box

            label_line = (
                f"{CLASS_ID} "
                f"{x_center:.6f} "
                f"{y_center:.6f} "
                f"{box_width:.6f} "
                f"{box_height:.6f}"
            )

            label_lines.append(label_line)

    except Exception as e:
        print(f"Error while converting: {xml_path}")
        print(e)
        invalid_boxes += 1

    return label_lines, object_count, invalid_boxes


def create_yaml_file():
    """
    Create YOLO dataset YAML file.
    """

    yaml_text = f"""path: {YOLO_OUTPUT_ROOT.as_posix()}

train: images/train
val: images/val
test: images/test

names:
  0: {CLASS_NAME}
"""

    yaml_path = YOLO_OUTPUT_ROOT / "dut_antiuav.yaml"
    yaml_path.write_text(yaml_text, encoding="utf-8")

    CONFIGS_ROOT.mkdir(parents=True, exist_ok=True)
    config_yaml_path = CONFIGS_ROOT / "dut_antiuav.yaml"
    config_yaml_path.write_text(yaml_text, encoding="utf-8")

    return yaml_path, config_yaml_path


def main():
    print("=" * 70)
    print("Converting DUT Anti-UAV XML annotations to YOLO format")
    print("=" * 70)

    if CLEAN_OUTPUT and YOLO_OUTPUT_ROOT.exists():
        print(f"Removing old YOLO output folder: {YOLO_OUTPUT_ROOT}")
        shutil.rmtree(YOLO_OUTPUT_ROOT)

    for split in SPLITS:
        (YOLO_OUTPUT_ROOT / "images" / split).mkdir(parents=True, exist_ok=True)
        (YOLO_OUTPUT_ROOT / "labels" / split).mkdir(parents=True, exist_ok=True)

    total_images = 0
    total_xml = 0
    total_objects_before = 0
    total_objects_after = 0
    total_invalid_boxes = 0
    total_empty_labels = 0

    split_summary = {}

    for split in SPLITS:
        print("-" * 70)
        print(f"Converting split: {split}")

        base_path = get_split_base(split)

        image_dir = base_path / "img"
        xml_dir = base_path / "xml"

        output_image_dir = YOLO_OUTPUT_ROOT / "images" / split
        output_label_dir = YOLO_OUTPUT_ROOT / "labels" / split

        image_files = sorted(
            [p for p in image_dir.iterdir() if p.suffix.lower() in IMG_EXTS]
        )

        split_images = 0
        split_xml = 0
        split_objects_before = 0
        split_objects_after = 0
        split_invalid_boxes = 0
        split_empty_labels = 0

        for image_path in image_files:
            split_images += 1
            total_images += 1

            xml_path = xml_dir / f"{image_path.stem}.xml"

            output_image_path = output_image_dir / image_path.name
            output_label_path = output_label_dir / f"{image_path.stem}.txt"

            # Copy image
            shutil.copy2(image_path, output_image_path)

            if xml_path.exists():
                split_xml += 1
                total_xml += 1

                label_lines, object_count, invalid_boxes = convert_one_xml_to_yolo(
                    xml_path, image_path
                )

                split_objects_before += object_count
                split_objects_after += len(label_lines)
                split_invalid_boxes += invalid_boxes

                total_objects_before += object_count
                total_objects_after += len(label_lines)
                total_invalid_boxes += invalid_boxes

                if len(label_lines) == 0:
                    split_empty_labels += 1
                    total_empty_labels += 1

                output_label_path.write_text("\n".join(label_lines), encoding="utf-8")

            else:
                # Create empty label file if XML is missing
                output_label_path.write_text("", encoding="utf-8")
                split_empty_labels += 1
                total_empty_labels += 1

        split_summary[split] = {
            "images": split_images,
            "xml": split_xml,
            "objects_before": split_objects_before,
            "objects_after": split_objects_after,
            "invalid_boxes": split_invalid_boxes,
            "empty_labels": split_empty_labels,
        }

        print(f"Images copied           : {split_images}")
        print(f"XML files converted     : {split_xml}")
        print(f"Objects before convert  : {split_objects_before}")
        print(f"Objects after convert   : {split_objects_after}")
        print(f"Invalid boxes skipped   : {split_invalid_boxes}")
        print(f"Empty label files       : {split_empty_labels}")

    yaml_path, config_yaml_path = create_yaml_file()

    print("=" * 70)
    print("Final Conversion Summary")
    print("=" * 70)

    for split, info in split_summary.items():
        print(f"\n{split}:")
        print(f"  Images copied          : {info['images']}")
        print(f"  XML converted          : {info['xml']}")
        print(f"  Objects before convert : {info['objects_before']}")
        print(f"  Objects after convert  : {info['objects_after']}")
        print(f"  Invalid boxes skipped  : {info['invalid_boxes']}")
        print(f"  Empty label files      : {info['empty_labels']}")

    print("\nOverall:")
    print(f"  Total images copied          : {total_images}")
    print(f"  Total XML converted          : {total_xml}")
    print(f"  Total objects before convert : {total_objects_before}")
    print(f"  Total objects after convert  : {total_objects_after}")
    print(f"  Total invalid boxes skipped  : {total_invalid_boxes}")
    print(f"  Total empty label files      : {total_empty_labels}")

    print("\nYOLO dataset created at:")
    print(f"  {YOLO_OUTPUT_ROOT}")

    print("\nYAML file created at:")
    print(f"  {yaml_path}")

    print("\nYAML backup copied to:")
    print(f"  {config_yaml_path}")

    print("\nConversion completed successfully.")


if __name__ == "__main__":
    main()