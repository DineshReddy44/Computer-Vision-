from __future__ import annotations

from pathlib import Path
from collections import Counter
import json
import re

import cv2

# ============================================================
# Project paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRACKING_PARENT = PROJECT_ROOT / "tracking"

TRACKING_FOLDER = TRACKING_PARENT / "Anti-UAV-Tracking-V0"
GROUND_TRUTH_FOLDER = TRACKING_PARENT / "Anti-UAV-Tracking-V0GT"

REPORT_DIR = PROJECT_ROOT / "outputs" / "tracking" / "dataset_reports"

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
}

VIDEO_EXTENSIONS = {
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".wmv",
}




# ============================================================
# Helper functions
# ============================================================

def natural_sort_key(path: Path):
    """
    Sort names naturally.

    Example:
        frame1.jpg
        frame2.jpg
        frame10.jpg
    """

    parts = re.split(r"(\d+)", path.name.lower())

    return [
        int(part) if part.isdigit() else part
        for part in parts
    ]


def resolve_nested_folder(parent: Path) -> Path:
    """
    Handles both structures:

    tracking/Anti-UAV-Tracking-V0/video01

    and

    tracking/Anti-UAV-Tracking-V0/
        Anti-UAV-Tracking-V0/
            video01
    """

    nested_folder = parent / parent.name

    if nested_folder.exists() and nested_folder.is_dir():
        return nested_folder

    return parent


def find_ground_truth_file(
    ground_truth_root: Path,
    sequence_name: str,
) -> Path | None:
    """
    Find the GT file corresponding to a sequence.

    Supports files such as:
        video01_gt.txt
        video01_gt
        video01.txt
    """

    exact_candidates = [
        ground_truth_root / f"{sequence_name}_gt.txt",
        ground_truth_root / f"{sequence_name}_gt",
        ground_truth_root / f"{sequence_name}.txt",
    ]

    for candidate in exact_candidates:
        if candidate.exists() and candidate.is_file():
            return candidate

    # Windows may hide the .txt extension.
    possible_files = sorted(
        [
            path
            for path in ground_truth_root.glob(
                f"{sequence_name}*"
            )
            if path.is_file()
        ],
        key=natural_sort_key,
    )

    for path in possible_files:
        if "_gt" in path.stem.lower():
            return path

    return possible_files[0] if possible_files else None


def find_sequence_images(sequence_dir: Path) -> list[Path]:
    """
    Find image frames inside a video sequence.

    rglob is used because some sequences may contain an
    additional nested image folder.
    """

    images = [
        path
        for path in sequence_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    ]

    return sorted(images, key=natural_sort_key)


def find_sequence_videos(sequence_dir: Path) -> list[Path]:
    """
    Find actual video files, if the folder contains videos
    instead of extracted image frames.
    """

    videos = [
        path
        for path in sequence_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in VIDEO_EXTENSIONS
    ]

    return sorted(videos, key=natural_sort_key)


def get_image_resolution(
    image_files: list[Path],
) -> tuple[int | None, int | None]:
    """
    Read the resolution from the first valid frame.
    """

    for image_path in image_files:
        image = cv2.imread(str(image_path))

        if image is not None:
            height, width = image.shape[:2]
            return width, height

    return None, None


def inspect_ground_truth(
    gt_path: Path | None,
) -> dict:
    """
    Inspect a ground-truth file without assuming its exact
    annotation format.

    It reports:
        - number of rows
        - empty rows
        - number of numeric values per row
        - first five GT lines
    """

    result = {
        "line_count": 0,
        "empty_line_count": 0,
        "values_per_line": {},
        "sample_lines": [],
        "error": None,
    }

    if gt_path is None:
        return result

    try:
        lines = gt_path.read_text(
            encoding="utf-8",
            errors="ignore",
        ).splitlines()

    except Exception as error:
        result["error"] = str(error)
        return result

    value_count = Counter()

    number_pattern = re.compile(
        r"[-+]?(?:\d*\.\d+|\d+)"
        r"(?:[eE][-+]?\d+)?",
    )

    for line in lines:
        clean_line = line.strip()

        if not clean_line:
            result["empty_line_count"] += 1
            continue

        result["line_count"] += 1

        numeric_values = number_pattern.findall(clean_line)
        value_count[len(numeric_values)] += 1

        if len(result["sample_lines"]) < 5:
            result["sample_lines"].append(clean_line)

    result["values_per_line"] = dict(value_count)

    return result



# ============================================================
# Main inspection
# ============================================================

def main():
    print("=" * 80)
    print("DUT Anti-UAV Tracking Dataset Inspection")
    print("=" * 80)

    tracking_root = resolve_nested_folder(TRACKING_FOLDER)
    ground_truth_root = resolve_nested_folder(
        GROUND_TRUTH_FOLDER
    )

    print(f"Project root      : {PROJECT_ROOT}")
    print(f"Tracking root     : {tracking_root}")
    print(f"Ground-truth root : {ground_truth_root}")

    if not tracking_root.exists():
        raise FileNotFoundError(
            f"Tracking folder not found:\n{tracking_root}"
        )

    if not ground_truth_root.exists():
        raise FileNotFoundError(
            f"Ground-truth folder not found:\n"
            f"{ground_truth_root}"
        )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    sequence_folders = sorted(
        [
            path
            for path in tracking_root.iterdir()
            if path.is_dir()
        ],
        key=natural_sort_key,
    )

    if not sequence_folders:
        raise RuntimeError(
            f"No video sequence folders found in:\n"
            f"{tracking_root}"
        )

    print(f"\nSequences found: {len(sequence_folders)}")

    all_sequence_results = []

    total_frames = 0
    total_gt_rows = 0
    missing_gt_files = 0
    frame_gt_mismatches = 0

    for sequence_dir in sequence_folders:
        sequence_name = sequence_dir.name

        image_files = find_sequence_images(sequence_dir)
        video_files = find_sequence_videos(sequence_dir)

        width, height = get_image_resolution(image_files)

        gt_path = find_ground_truth_file(
            ground_truth_root,
            sequence_name,
        )

        gt_info = inspect_ground_truth(gt_path)

        frame_count = len(image_files)
        gt_row_count = gt_info["line_count"]

        total_frames += frame_count
        total_gt_rows += gt_row_count

        if gt_path is None:
            missing_gt_files += 1

        frame_gt_match = None

        if frame_count > 0 and gt_row_count > 0:
            frame_gt_match = frame_count == gt_row_count

            if not frame_gt_match:
                frame_gt_mismatches += 1

        sequence_result = {
            "sequence": sequence_name,
            "sequence_path": str(sequence_dir),
            "frame_count": frame_count,
            "video_file_count": len(video_files),
            "first_frame": (
                image_files[0].name
                if image_files
                else None
            ),
            "last_frame": (
                image_files[-1].name
                if image_files
                else None
            ),
            "width": width,
            "height": height,
            "ground_truth_file": (
                str(gt_path)
                if gt_path is not None
                else None
            ),
            "ground_truth_rows": gt_row_count,
            "frame_gt_count_match": frame_gt_match,
            "values_per_gt_line": (
                gt_info["values_per_line"]
            ),
            "sample_gt_lines": (
                gt_info["sample_lines"]
            ),
            "ground_truth_error": gt_info["error"],
        }

        all_sequence_results.append(sequence_result)

        print("\n" + "-" * 80)
        print(f"Sequence          : {sequence_name}")
        print(f"Image frames      : {frame_count}")
        print(f"Video files       : {len(video_files)}")
        print(f"Resolution        : {width} x {height}")

        print(
            f"First frame       : "
            f"{sequence_result['first_frame']}"
        )

        print(
            f"Last frame        : "
            f"{sequence_result['last_frame']}"
        )

        print(
            f"Ground-truth file : "
            f"{gt_path if gt_path else 'NOT FOUND'}"
        )

        print(f"GT rows           : {gt_row_count}")
        print(f"Frame/GT match    : {frame_gt_match}")

        print(
            f"Values per GT row : "
            f"{gt_info['values_per_line']}"
        )

        if gt_info["sample_lines"]:
            print("First GT lines:")

            for sample_line in gt_info["sample_lines"]:
                print(f"  {sample_line}")

        if gt_info["error"]:
            print(f"GT reading error  : {gt_info['error']}")

    final_report = {
        "project_root": str(PROJECT_ROOT),
        "tracking_root": str(tracking_root),
        "ground_truth_root": str(ground_truth_root),
        "number_of_sequences": len(sequence_folders),
        "total_image_frames": total_frames,
        "total_ground_truth_rows": total_gt_rows,
        "missing_ground_truth_files": missing_gt_files,
        "frame_gt_count_mismatches": frame_gt_mismatches,
        "sequences": all_sequence_results,
    }

    json_report_path = (
        REPORT_DIR / "tracking_dataset_report.json"
    )

    json_report_path.write_text(
        json.dumps(
            final_report,
            indent=4,
        ),
        encoding="utf-8",
    )

    text_report_path = (
        REPORT_DIR / "tracking_dataset_summary.txt"
    )

    text_lines = [
        "DUT Anti-UAV Tracking Dataset Summary",
        "=" * 60,
        f"Sequences: {len(sequence_folders)}",
        f"Total image frames: {total_frames}",
        f"Total GT rows: {total_gt_rows}",
        f"Missing GT files: {missing_gt_files}",
        (
            f"Frame/GT mismatches: "
            f"{frame_gt_mismatches}"
        ),
        "",
    ]

    for item in all_sequence_results:
        text_lines.extend(
            [
                f"Sequence: {item['sequence']}",
                f"Frames: {item['frame_count']}",
                (
                    f"Resolution: "
                    f"{item['width']} x "
                    f"{item['height']}"
                ),
                (
                    f"GT file: "
                    f"{item['ground_truth_file']}"
                ),
                (
                    f"GT rows: "
                    f"{item['ground_truth_rows']}"
                ),
                (
                    f"Frame/GT match: "
                    f"{item['frame_gt_count_match']}"
                ),
                (
                    f"Values per GT row: "
                    f"{item['values_per_gt_line']}"
                ),
                (
                    f"GT samples: "
                    f"{item['sample_gt_lines']}"
                ),
                "-" * 60,
            ]
        )

    text_report_path.write_text(
        "\n".join(text_lines),
        encoding="utf-8",
    )

    print("\n" + "=" * 80)
    print("Final Tracking Dataset Summary")
    print("=" * 80)

    print(
        f"Number of sequences       : "
        f"{len(sequence_folders)}"
    )

    print(f"Total image frames        : {total_frames}")
    print(f"Total ground-truth rows   : {total_gt_rows}")
    print(f"Missing GT files          : {missing_gt_files}")

    print(
        f"Frame/GT count mismatches : "
        f"{frame_gt_mismatches}"
    )

    print("\nReports saved at:")
    print(json_report_path)
    print(text_report_path)


if __name__ == "__main__":
    main()