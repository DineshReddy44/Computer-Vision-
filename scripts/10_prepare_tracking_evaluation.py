from __future__ import annotations

from collections import Counter
from pathlib import Path
import configparser
import csv
import math
import re

import cv2


# ============================================================
# Project paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRACKING_PARENT = PROJECT_ROOT / "tracking"

FRAME_FOLDER = TRACKING_PARENT / "Anti-UAV-Tracking-V0"
GT_SOURCE_FOLDER = TRACKING_PARENT / "Anti-UAV-Tracking-V0GT"

BYTETRACK_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "tracking"
    / "bytetrack"
)

BOTSORT_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "tracking"
    / "botsort"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "tracking"
    / "trackeval_data"
)


# ============================================================
# TrackEval configuration
# ============================================================

BENCHMARK_NAME = "DUTAntiUAV"
SPLIT_NAME = "train"

DATASET_FOLDER_NAME = f"{BENCHMARK_NAME}-{SPLIT_NAME}"

# First test only video01.
# Change to None after video01 is prepared successfully.
#SEQUENCES_TO_PREPARE = ["video01"]
SEQUENCES_TO_PREPARE = None

DEFAULT_FPS = 30

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
}


# ============================================================
# General helpers
# ============================================================

def natural_sort_key(path: Path):
    parts = re.split(r"(\d+)", path.name.lower())

    return [
        int(part) if part.isdigit() else part
        for part in parts
    ]


def resolve_nested_folder(parent: Path) -> Path:
    """
    Supports both:

    tracking/Anti-UAV-Tracking-V0/video01

    and:

    tracking/Anti-UAV-Tracking-V0/
        Anti-UAV-Tracking-V0/
            video01
    """

    nested = parent / parent.name

    if nested.exists() and nested.is_dir():
        return nested

    return parent


def find_frames(sequence_dir: Path) -> list[Path]:
    frames = [
        path
        for path in sequence_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    ]

    return sorted(frames, key=natural_sort_key)


def find_gt_file(
    gt_root: Path,
    sequence_name: str,
) -> Path | None:

    candidates = [
        gt_root / f"{sequence_name}_gt.txt",
        gt_root / f"{sequence_name}_gt",
        gt_root / f"{sequence_name}.txt",
    ]

    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate

    matches = sorted(
        [
            path
            for path in gt_root.glob(f"{sequence_name}*")
            if path.is_file()
        ],
        key=natural_sort_key,
    )

    return matches[0] if matches else None


def extract_numbers(line: str) -> list[float]:
    """
    Supports lines such as:

    100, 200, 20, 15
    [100, 200, 20, 15]
    100 200 20 15
    NaN, NaN, NaN, NaN
    """

    pattern = re.compile(
        r"(?i)nan|[-+]?(?:\d*\.\d+|\d+)"
        r"(?:[eE][-+]?\d+)?"
    )

    values = []

    for token in pattern.findall(line):
        if token.lower() == "nan":
            values.append(float("nan"))
        else:
            values.append(float(token))

    return values


def valid_bbox(
    x: float,
    y: float,
    width: float,
    height: float,
) -> bool:

    values = [x, y, width, height]

    if not all(math.isfinite(value) for value in values):
        return False

    if width <= 0 or height <= 0:
        return False

    # All-zero boxes normally represent an absent UAV.
    if x == 0 and y == 0 and width == 0 and height == 0:
        return False

    return True


def normalize_frame_number(
    frame_number: int,
    starts_from_zero: bool,
) -> int:

    if starts_from_zero:
        return frame_number + 1

    return frame_number


# ============================================================
# Ground-truth conversion
# ============================================================

def detect_gt_format(
    parsed_lines: list[tuple[int, list[float]]],
) -> str:
    """
    Detect common tracking annotation formats.

    Supported formats:

    4 columns:
        x, y, width, height

    5 columns:
        frame, x, y, width, height

        or

        x, y, width, height, presence

    6 columns:
        frame, id, x, y, width, height

    7 or more:
        frame, id, x, y, width, height, confidence, ...
    """

    column_counts = Counter(
        len(values)
        for _, values in parsed_lines
        if values
    )

    if not column_counts:
        raise ValueError("Ground-truth file contains no numeric values.")

    most_common_columns = column_counts.most_common(1)[0][0]

    if most_common_columns == 4:
        return "xywh_per_frame"

    if most_common_columns == 5:
        five_column_rows = [
            (line_number, values)
            for line_number, values in parsed_lines
            if len(values) == 5
        ]

        sequential_matches = 0

        for line_number, values in five_column_rows[:50]:
            first_value = values[0]

            if not math.isfinite(first_value):
                continue

            first_integer = int(round(first_value))

            if first_integer in {
                line_number,
                line_number - 1,
            }:
                sequential_matches += 1

        if five_column_rows:
            ratio = sequential_matches / min(
                len(five_column_rows),
                50,
            )

            if ratio >= 0.8:
                return "frame_xywh"

        return "xywh_presence"

    if most_common_columns == 6:
        return "frame_id_xywh"

    if most_common_columns >= 7:
        return "mot_like"

    raise ValueError(
        "Unsupported ground-truth format. "
        f"Column distribution: {dict(column_counts)}"
    )


def convert_ground_truth(
    source_gt_path: Path,
    output_gt_path: Path,
) -> tuple[str, int, int]:
    """
    Converts the source GT into MOTChallenge-style format:

    frame, id, left, top, width, height,
    mark, class, visibility, unused

    DUT Anti-UAV contains one UAV trajectory per sequence,
    so ID 1 is used when the original format has no ID.
    """

    raw_lines = source_gt_path.read_text(
        encoding="utf-8",
        errors="ignore",
    ).splitlines()

    parsed_lines = [
        (line_number, extract_numbers(line))
        for line_number, line in enumerate(
            raw_lines,
            start=1,
        )
        if line.strip()
    ]

    gt_format = detect_gt_format(parsed_lines)

    first_frame_values = []

    if gt_format in {
        "frame_xywh",
        "frame_id_xywh",
        "mot_like",
    }:
        for _, values in parsed_lines:
            if values and math.isfinite(values[0]):
                first_frame_values.append(int(round(values[0])))

    starts_from_zero = (
        bool(first_frame_values)
        and min(first_frame_values) == 0
    )

    converted_rows = []
    skipped_rows = 0

    for line_number, values in parsed_lines:
        try:
            if gt_format == "xywh_per_frame":
                frame_number = line_number
                track_id = 1
                x, y, width, height = values[:4]
                mark = 1

            elif gt_format == "frame_xywh":
                frame_number = normalize_frame_number(
                    int(round(values[0])),
                    starts_from_zero,
                )
                track_id = 1
                x, y, width, height = values[1:5]
                mark = 1

            elif gt_format == "xywh_presence":
                frame_number = line_number
                track_id = 1
                x, y, width, height = values[:4]
                presence = values[4]
                mark = 1 if presence > 0 else 0

            elif gt_format == "frame_id_xywh":
                frame_number = normalize_frame_number(
                    int(round(values[0])),
                    starts_from_zero,
                )
                track_id = int(round(values[1]))
                x, y, width, height = values[2:6]
                mark = 1

            elif gt_format == "mot_like":
                frame_number = normalize_frame_number(
                    int(round(values[0])),
                    starts_from_zero,
                )
                track_id = int(round(values[1]))
                x, y, width, height = values[2:6]

                if len(values) >= 7:
                    mark = int(round(values[6]))
                else:
                    mark = 1

            else:
                raise ValueError(
                    f"Unsupported GT format: {gt_format}"
                )

        except (IndexError, ValueError, OverflowError):
            skipped_rows += 1
            continue

        if mark == 0:
            skipped_rows += 1
            continue

        if not valid_bbox(x, y, width, height):
            skipped_rows += 1
            continue

        # TrackEval's MOTChallenge loader expects class 1
        # for the evaluated class.
        converted_rows.append(
            (
                frame_number,
                track_id,
                x,
                y,
                width,
                height,
                1,      # marked/valid
                1,      # class ID
                1,      # visibility
                -1,     # unused
            )
        )

    converted_rows.sort(
        key=lambda row: (row[0], row[1])
    )

    output_gt_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_gt_path.open(
        "w",
        encoding="utf-8",
    ) as output_file:

        for row in converted_rows:
            output_file.write(
                f"{int(row[0])},"
                f"{int(row[1])},"
                f"{row[2]:.3f},"
                f"{row[3]:.3f},"
                f"{row[4]:.3f},"
                f"{row[5]:.3f},"
                f"{int(row[6])},"
                f"{int(row[7])},"
                f"{row[8]:.3f},"
                f"{int(row[9])}\n"
            )

    return gt_format, len(converted_rows), skipped_rows


# ============================================================
# Tracker prediction conversion
# ============================================================

def convert_tracker_predictions(
    source_path: Path,
    output_path: Path,
) -> tuple[int, int]:
    """
    Converts the prediction file created by
    08_run_bytetrack.py or 09_run_botsort.py.

    Output format:

    frame, id, left, top, width, height,
    confidence, class, visibility, unused
    """

    converted_rows = []
    skipped_rows = 0

    lines = source_path.read_text(
        encoding="utf-8",
        errors="ignore",
    ).splitlines()

    for line in lines:
        if not line.strip():
            continue

        values = extract_numbers(line)

        if len(values) < 6:
            skipped_rows += 1
            continue

        try:
            frame_number = int(round(values[0]))
            track_id = int(round(values[1]))

            x = float(values[2])
            y = float(values[3])
            width = float(values[4])
            height = float(values[5])

            confidence = (
                float(values[6])
                if len(values) >= 7
                else 1.0
            )

        except (ValueError, IndexError, OverflowError):
            skipped_rows += 1
            continue

        if not valid_bbox(x, y, width, height):
            skipped_rows += 1
            continue

        converted_rows.append(
            (
                frame_number,
                track_id,
                x,
                y,
                width,
                height,
                confidence,
                1,      # evaluated class
                1,
                -1,
            )
        )

    converted_rows.sort(
        key=lambda row: (row[0], row[1])
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as output_file:

        for row in converted_rows:
            output_file.write(
                f"{int(row[0])},"
                f"{int(row[1])},"
                f"{row[2]:.3f},"
                f"{row[3]:.3f},"
                f"{row[4]:.3f},"
                f"{row[5]:.3f},"
                f"{row[6]:.6f},"
                f"{int(row[7])},"
                f"{row[8]:.3f},"
                f"{int(row[9])}\n"
            )

    return len(converted_rows), skipped_rows


# ============================================================
# Sequence metadata
# ============================================================

def create_seqinfo(
    output_path: Path,
    sequence_name: str,
    frame_paths: list[Path],
):
    first_image = cv2.imread(str(frame_paths[0]))

    if first_image is None:
        raise RuntimeError(
            f"Cannot read first frame: {frame_paths[0]}"
        )

    height, width = first_image.shape[:2]

    config = configparser.ConfigParser()

    config["Sequence"] = {
        "name": sequence_name,
        "imDir": "img1",
        "frameRate": str(DEFAULT_FPS),
        "seqLength": str(len(frame_paths)),
        "imWidth": str(width),
        "imHeight": str(height),
        "imExt": frame_paths[0].suffix.lower(),
    }

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as output_file:
        config.write(output_file)


# ============================================================
# Locate tracker prediction files
# ============================================================

def find_prediction_file(
    tracker_root: Path,
    sequence_name: str,
    tracker_name: str,
) -> Path:

    expected = (
        tracker_root
        / sequence_name
        / f"{sequence_name}_{tracker_name}_mot.txt"
    )

    if expected.exists():
        return expected

    matches = list(
        (tracker_root / sequence_name).glob("*_mot.txt")
    )

    if matches:
        return matches[0]

    raise FileNotFoundError(
        f"No MOT prediction file found for "
        f"{sequence_name} in:\n"
        f"{tracker_root / sequence_name}"
    )


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 80)
    print("Prepare DUT Anti-UAV Tracking Evaluation")
    print("=" * 80)

    frame_root = resolve_nested_folder(FRAME_FOLDER)
    source_gt_root = resolve_nested_folder(
        GT_SOURCE_FOLDER
    )

    if not frame_root.exists():
        raise FileNotFoundError(
            f"Frame folder not found:\n{frame_root}"
        )

    if not source_gt_root.exists():
        raise FileNotFoundError(
            f"Ground-truth folder not found:\n"
            f"{source_gt_root}"
        )

    sequence_dirs = sorted(
        [
            path
            for path in frame_root.iterdir()
            if path.is_dir()
        ],
        key=natural_sort_key,
    )

    if SEQUENCES_TO_PREPARE is not None:
        selected = {
            name.lower()
            for name in SEQUENCES_TO_PREPARE
        }

        sequence_dirs = [
            path
            for path in sequence_dirs
            if path.name.lower() in selected
        ]

    if not sequence_dirs:
        raise RuntimeError(
            "No tracking sequences were selected."
        )

    gt_dataset_root = (
        OUTPUT_ROOT
        / "gt"
        / "mot_challenge"
        / DATASET_FOLDER_NAME
    )

    seqmap_directory = (
        OUTPUT_ROOT
        / "gt"
        / "mot_challenge"
        / "seqmaps"
    )

    bytetrack_output_root = (
        OUTPUT_ROOT
        / "trackers"
        / "mot_challenge"
        / DATASET_FOLDER_NAME
        / "ByteTrack"
        / "data"
    )

    botsort_output_root = (
        OUTPUT_ROOT
        / "trackers"
        / "mot_challenge"
        / DATASET_FOLDER_NAME
        / "BoTSORT"
        / "data"
    )

    seqmap_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_rows = []
    prepared_sequence_names = []

    for sequence_dir in sequence_dirs:
        sequence_name = sequence_dir.name

        print("\n" + "-" * 80)
        print(f"Preparing sequence: {sequence_name}")

        frame_paths = find_frames(sequence_dir)

        if not frame_paths:
            print("No frames found. Skipping.")
            continue

        source_gt_path = find_gt_file(
            source_gt_root,
            sequence_name,
        )

        if source_gt_path is None:
            raise FileNotFoundError(
                f"Ground-truth file not found for "
                f"{sequence_name}"
            )

        bytetrack_source = find_prediction_file(
            BYTETRACK_ROOT,
            sequence_name,
            "bytetrack",
        )

        botsort_source = find_prediction_file(
            BOTSORT_ROOT,
            sequence_name,
            "botsort",
        )

        sequence_gt_folder = (
            gt_dataset_root
            / sequence_name
        )

        converted_gt_path = (
            sequence_gt_folder
            / "gt"
            / "gt.txt"
        )

        seqinfo_path = (
            sequence_gt_folder
            / "seqinfo.ini"
        )

        bytetrack_output_path = (
            bytetrack_output_root
            / f"{sequence_name}.txt"
        )

        botsort_output_path = (
            botsort_output_root
            / f"{sequence_name}.txt"
        )

        gt_format, gt_rows, gt_skipped = (
            convert_ground_truth(
                source_gt_path,
                converted_gt_path,
            )
        )

        bytetrack_rows, bytetrack_skipped = (
            convert_tracker_predictions(
                bytetrack_source,
                bytetrack_output_path,
            )
        )

        botsort_rows, botsort_skipped = (
            convert_tracker_predictions(
                botsort_source,
                botsort_output_path,
            )
        )

        create_seqinfo(
            seqinfo_path,
            sequence_name,
            frame_paths,
        )

        prepared_sequence_names.append(sequence_name)

        summary_rows.append(
            {
                "sequence": sequence_name,
                "frames": len(frame_paths),
                "detected_gt_format": gt_format,
                "gt_rows": gt_rows,
                "gt_skipped": gt_skipped,
                "bytetrack_rows": bytetrack_rows,
                "bytetrack_skipped": bytetrack_skipped,
                "botsort_rows": botsort_rows,
                "botsort_skipped": botsort_skipped,
            }
        )

        print(f"Frames              : {len(frame_paths)}")
        print(f"Detected GT format  : {gt_format}")
        print(f"GT rows prepared    : {gt_rows}")
        print(f"GT rows skipped     : {gt_skipped}")
        print(f"ByteTrack rows      : {bytetrack_rows}")
        print(f"BoT-SORT rows       : {botsort_rows}")

    seqmap_path = (
        seqmap_directory
        / f"{DATASET_FOLDER_NAME}.txt"
    )

    with seqmap_path.open(
        "w",
        encoding="utf-8",
    ) as seqmap_file:
        seqmap_file.write("name\n")

        for sequence_name in prepared_sequence_names:
            seqmap_file.write(f"{sequence_name}\n")

    summary_path = (
        OUTPUT_ROOT
        / "preparation_summary.csv"
    )

    with summary_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as summary_file:

        fieldnames = [
            "sequence",
            "frames",
            "detected_gt_format",
            "gt_rows",
            "gt_skipped",
            "bytetrack_rows",
            "bytetrack_skipped",
            "botsort_rows",
            "botsort_skipped",
        ]

        writer = csv.DictWriter(
            summary_file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(summary_rows)

    print("\n" + "=" * 80)
    print("Tracking evaluation preparation completed")
    print("=" * 80)

    print(f"Sequences prepared : {len(prepared_sequence_names)}")
    print(f"Output root        : {OUTPUT_ROOT}")
    print(f"Sequence map       : {seqmap_path}")
    print(f"Summary CSV        : {summary_path}")


if __name__ == "__main__":
    main()