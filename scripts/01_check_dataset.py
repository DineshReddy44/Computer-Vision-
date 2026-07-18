from pathlib import Path
import xml.etree.ElementTree as ET
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DETECTION_ROOT = PROJECT_ROOT / "detection"

SPLITS = ["train", "val", "test"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def get_split_base(split_name):
    """
    Your dataset has this type of structure:
    detection/train/train/img
    detection/val/val/img
    detection/test/test/img
    """

    nested_path = DETECTION_ROOT / split_name / split_name
    direct_path = DETECTION_ROOT / split_name

    if (nested_path / "img").exists() and (nested_path / "xml").exists():
        return nested_path

    if (direct_path / "img").exists() and (direct_path / "xml").exists():
        return direct_path

    return None


def check_xml(xml_path):
    """
    Reads one XML file and returns object names and invalid boxes.
    """

    object_names = []
    invalid_boxes = 0

    try:
        root = ET.parse(xml_path).getroot()

        for obj in root.findall(".//object"):
            name = obj.findtext("name", default="unknown").strip().lower()
            object_names.append(name)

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

            xmin = float(xmin)
            ymin = float(ymin)
            xmax = float(xmax)
            ymax = float(ymax)

            if xmax <= xmin or ymax <= ymin:
                invalid_boxes += 1

    except Exception as e:
        print(f"Error reading XML: {xml_path}")
        print(e)
        invalid_boxes += 1

    return object_names, invalid_boxes


def main():
    print("=" * 70)
    print("DUT Anti-UAV Detection Dataset Checking")
    print("=" * 70)
    print(f"Project root    : {PROJECT_ROOT}")
    print(f"Detection root  : {DETECTION_ROOT}")
    print()

    total_images = 0
    total_xmls = 0
    total_objects = 0
    total_invalid_boxes = 0
    total_missing_xml = 0
    total_extra_xml = 0

    global_class_counter = Counter()

    for split in SPLITS:
        print("-" * 70)
        print(f"Checking split: {split}")

        base_path = get_split_base(split)

        if base_path is None:
            print(f"ERROR: Could not find img/xml folders for {split}")
            continue

        img_dir = base_path / "img"
        xml_dir = base_path / "xml"

        image_files = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS])
        xml_files = sorted(list(xml_dir.glob("*.xml")))

        image_stems = {p.stem for p in image_files}
        xml_stems = {p.stem for p in xml_files}

        missing_xml = sorted(image_stems - xml_stems)
        extra_xml = sorted(xml_stems - image_stems)

        split_class_counter = Counter()
        split_objects = 0
        split_invalid_boxes = 0
        empty_xml_files = 0

        for xml_path in xml_files:
            object_names, invalid_boxes = check_xml(xml_path)

            if len(object_names) == 0:
                empty_xml_files += 1

            split_class_counter.update(object_names)
            split_objects += len(object_names)
            split_invalid_boxes += invalid_boxes

        print(f"Base path       : {base_path}")
        print(f"Image folder    : {img_dir}")
        print(f"XML folder      : {xml_dir}")
        print(f"Images count    : {len(image_files)}")
        print(f"XML count       : {len(xml_files)}")
        print(f"Objects count   : {split_objects}")
        print(f"Missing XML     : {len(missing_xml)}")
        print(f"Extra XML       : {len(extra_xml)}")
        print(f"Empty XML files : {empty_xml_files}")
        print(f"Invalid boxes   : {split_invalid_boxes}")

        print("\nClass count in this split:")
        if split_class_counter:
            for cls_name, count in split_class_counter.items():
                print(f"  {cls_name}: {count}")
        else:
            print("  No objects found")

        if missing_xml[:5]:
            print("\nFirst few missing XML files:")
            for name in missing_xml[:5]:
                print(f"  {name}")

        if extra_xml[:5]:
            print("\nFirst few extra XML files:")
            for name in extra_xml[:5]:
                print(f"  {name}")

        total_images += len(image_files)
        total_xmls += len(xml_files)
        total_objects += split_objects
        total_invalid_boxes += split_invalid_boxes
        total_missing_xml += len(missing_xml)
        total_extra_xml += len(extra_xml)
        global_class_counter.update(split_class_counter)

        print()

    print("=" * 70)
    print("Final Dataset Summary")
    print("=" * 70)
    print(f"Total images        : {total_images}")
    print(f"Total XML files     : {total_xmls}")
    print(f"Total objects       : {total_objects}")
    print(f"Total missing XML   : {total_missing_xml}")
    print(f"Total extra XML     : {total_extra_xml}")
    print(f"Total invalid boxes : {total_invalid_boxes}")

    print("\nOverall class distribution:")
    if global_class_counter:
        for cls_name, count in global_class_counter.items():
            print(f"  {cls_name}: {count}")
    else:
        print("  No classes found")

    print("\nDataset checking completed.")


if __name__ == "__main__":
    main()