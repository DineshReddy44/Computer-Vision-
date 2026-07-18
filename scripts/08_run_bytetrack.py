from __future__ import annotations

from pathlib import Path
import csv
import re
import time

import cv2
import torch
from ultralytics import YOLO


# ============================================================
# Project paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRACKING_FOLDER = (
    PROJECT_ROOT
    / "tracking"
    / "Anti-UAV-Tracking-V0"
)

# Use the trained model, not the original yolo11n.pt
MODEL_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "runs"
    / "detect"
    / "yolo11n_full_100epochs"
    / "weights"
    / "best.pt"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "tracking"
    / "bytetrack"
)


# ============================================================
# Tracking configuration
# ============================================================

TRACKER_CONFIG = "bytetrack.yaml"

IMG_SIZE = 960

# A lower threshold is useful for tracking because ByteTrack
# can use lower-confidence detections to maintain a track.
CONF_THRESHOLD = 0.15

IOU_THRESHOLD = 0.70

DEVICE = 0 if torch.cuda.is_available() else "cpu"

# The dataset contains image sequences rather than an FPS value.
# This affects only the speed of the saved output video.
OUTPUT_FPS = 30

# First run only video01.
# After confirming that it works, change this to None
# to process every sequence.
#SEQUENCES_TO_RUN = ["video01"]
SEQUENCES_TO_RUN = None
# Saving every annotated frame consumes a large amount of disk.
SAVE_ANNOTATED_FRAMES = False

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
}


# ============================================================
# Helper functions
# ============================================================

def natural_sort_key(path: Path):
    """
    Natural sorting:

    1.jpg, 2.jpg, 10.jpg

    instead of:

    1.jpg, 10.jpg, 2.jpg
    """

    parts = re.split(r"(\d+)", path.name.lower())

    return [
        int(part) if part.isdigit() else part
        for part in parts
    ]


def resolve_nested_folder(parent: Path) -> Path:
    """
    Handles both:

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


def find_sequence_frames(sequence_dir: Path) -> list[Path]:
    """
    Finds all image frames inside a sequence.
    """

    frame_paths = [
        path
        for path in sequence_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    ]

    return sorted(frame_paths, key=natural_sort_key)


def find_sequence_directories(
    tracking_root: Path,
) -> list[Path]:
    """
    Returns video01, video02, etc.
    """

    sequence_dirs = sorted(
        [
            path
            for path in tracking_root.iterdir()
            if path.is_dir()
        ],
        key=natural_sort_key,
    )

    if SEQUENCES_TO_RUN is None:
        return sequence_dirs

    selected_names = {
        name.lower()
        for name in SEQUENCES_TO_RUN
    }

    return [
        path
        for path in sequence_dirs
        if path.name.lower() in selected_names
    ]


def create_video_writer(
    output_path: Path,
    width: int,
    height: int,
) -> cv2.VideoWriter:
    """
    Creates an MP4 video writer.
    """

    codec = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(output_path),
        codec,
        OUTPUT_FPS,
        (width, height),
    )

    if not writer.isOpened():
        raise RuntimeError(
            f"Could not create output video:\n{output_path}"
        )

    return writer


# ============================================================
# Track one sequence
# ============================================================

def track_sequence(
    sequence_dir: Path,
) -> dict:
    """
    Runs YOLO11 + ByteTrack on one image sequence.
    """

    sequence_name = sequence_dir.name

    print("\n" + "=" * 80)
    print(f"Tracking sequence: {sequence_name}")
    print("=" * 80)

    frame_paths = find_sequence_frames(sequence_dir)

    if not frame_paths:
        print(f"No frames found inside: {sequence_dir}")

        return {
            "sequence": sequence_name,
            "frames": 0,
            "frames_with_detections": 0,
            "total_detections": 0,
            "unique_track_ids": 0,
            "elapsed_seconds": 0,
            "average_fps": 0,
            "status": "no_frames",
        }

    first_frame = cv2.imread(str(frame_paths[0]))

    if first_frame is None:
        raise RuntimeError(
            f"Could not read first frame:\n{frame_paths[0]}"
        )

    frame_height, frame_width = first_frame.shape[:2]

    sequence_output_dir = OUTPUT_ROOT / sequence_name
    sequence_output_dir.mkdir(parents=True, exist_ok=True)

    annotated_frames_dir = (
        sequence_output_dir / "annotated_frames"
    )

    if SAVE_ANNOTATED_FRAMES:
        annotated_frames_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

    output_video_path = (
        sequence_output_dir
        / f"{sequence_name}_bytetrack.mp4"
    )

    detailed_csv_path = (
        sequence_output_dir
        / f"{sequence_name}_bytetrack_predictions.csv"
    )

    mot_output_path = (
        sequence_output_dir
        / f"{sequence_name}_bytetrack_mot.txt"
    )

    video_writer = create_video_writer(
        output_video_path,
        frame_width,
        frame_height,
    )

    # Create a fresh model for every sequence.
    # This prevents tracker IDs from carrying from one
    # video sequence into the next.
    model = YOLO(str(MODEL_PATH))

    total_detections = 0
    frames_with_detections = 0
    unique_track_ids = set()

    start_time = time.perf_counter()

    try:
        with (
            detailed_csv_path.open(
                "w",
                newline="",
                encoding="utf-8",
            ) as csv_file,
            mot_output_path.open(
                "w",
                encoding="utf-8",
            ) as mot_file,
        ):
            csv_writer = csv.writer(csv_file)

            csv_writer.writerow(
                [
                    "frame_number",
                    "frame_name",
                    "track_id",
                    "class_id",
                    "class_name",
                    "confidence",
                    "x1",
                    "y1",
                    "x2",
                    "y2",
                    "width",
                    "height",
                ]
            )

            for frame_number, frame_path in enumerate(
                frame_paths,
                start=1,
            ):
                frame = cv2.imread(str(frame_path))

                if frame is None:
                    print(
                        f"Warning: could not read "
                        f"{frame_path.name}"
                    )
                    continue

                tracking_results = model.track(
                    source=frame,
                    persist=True,
                    tracker=TRACKER_CONFIG,
                    imgsz=IMG_SIZE,
                    conf=CONF_THRESHOLD,
                    iou=IOU_THRESHOLD,
                    classes=[0],
                    device=DEVICE,
                    verbose=False,
                )

                result = tracking_results[0]

                # Draw detection boxes, labels and tracking IDs.
                annotated_frame = result.plot()

                boxes = result.boxes

                detections_in_frame = 0

                if (
                    boxes is not None
                    and len(boxes) > 0
                    and boxes.id is not None
                ):
                    xyxy_values = (
                        boxes.xyxy
                        .detach()
                        .cpu()
                        .numpy()
                    )

                    confidence_values = (
                        boxes.conf
                        .detach()
                        .cpu()
                        .numpy()
                    )

                    class_values = (
                        boxes.cls
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(int)
                    )

                    track_id_values = (
                        boxes.id
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(int)
                    )

                    for (
                        xyxy,
                        confidence,
                        class_id,
                        track_id,
                    ) in zip(
                        xyxy_values,
                        confidence_values,
                        class_values,
                        track_id_values,
                    ):
                        x1, y1, x2, y2 = map(
                            float,
                            xyxy,
                        )

                        box_width = max(0.0, x2 - x1)
                        box_height = max(0.0, y2 - y1)

                        unique_track_ids.add(track_id)
                        detections_in_frame += 1
                        total_detections += 1

                        class_name = result.names.get(
                            class_id,
                            str(class_id),
                        )

                        csv_writer.writerow(
                            [
                                frame_number,
                                frame_path.name,
                                track_id,
                                class_id,
                                class_name,
                                float(confidence),
                                x1,
                                y1,
                                x2,
                                y2,
                                box_width,
                                box_height,
                            ]
                        )

                        # MOTChallenge-style tracking output:
                        #
                        # frame, id, x, y, width, height,
                        # confidence, class, visibility, unused
                        mot_file.write(
                            f"{frame_number},"
                            f"{track_id},"
                            f"{x1:.3f},"
                            f"{y1:.3f},"
                            f"{box_width:.3f},"
                            f"{box_height:.3f},"
                            f"{float(confidence):.6f},"
                            f"{class_id},"
                            f"1,"
                            f"-1\n"
                        )

                if detections_in_frame > 0:
                    frames_with_detections += 1

                video_writer.write(annotated_frame)

                if SAVE_ANNOTATED_FRAMES:
                    output_frame_path = (
                        annotated_frames_dir
                        / frame_path.name
                    )

                    cv2.imwrite(
                        str(output_frame_path),
                        annotated_frame,
                    )

                if (
                    frame_number % 100 == 0
                    or frame_number == len(frame_paths)
                ):
                    print(
                        f"Processed "
                        f"{frame_number}/{len(frame_paths)} "
                        f"frames | "
                        f"Detections: {total_detections} | "
                        f"Track IDs: {len(unique_track_ids)}"
                    )

    finally:
        video_writer.release()

    elapsed_seconds = (
        time.perf_counter() - start_time
    )

    average_fps = (
        len(frame_paths) / elapsed_seconds
        if elapsed_seconds > 0
        else 0
    )

    sequence_summary = {
        "sequence": sequence_name,
        "frames": len(frame_paths),
        "frames_with_detections": (
            frames_with_detections
        ),
        "frames_without_detections": (
            len(frame_paths)
            - frames_with_detections
        ),
        "total_detections": total_detections,
        "unique_track_ids": len(unique_track_ids),
        "elapsed_seconds": elapsed_seconds,
        "average_fps": average_fps,
        "video_output": str(output_video_path),
        "csv_output": str(detailed_csv_path),
        "mot_output": str(mot_output_path),
        "status": "completed",
    }

    print("\nSequence completed")
    print(f"Frames                  : {len(frame_paths)}")
    print(
        f"Frames with detections  : "
        f"{frames_with_detections}"
    )
    print(
        f"Frames without detection: "
        f"{len(frame_paths) - frames_with_detections}"
    )
    print(f"Total detections        : {total_detections}")
    print(
        f"Unique tracking IDs     : "
        f"{len(unique_track_ids)}"
    )
    print(f"Elapsed time            : {elapsed_seconds:.2f}s")
    print(f"Average processing FPS  : {average_fps:.2f}")
    print(f"Output video            : {output_video_path}")
    print(f"Prediction CSV          : {detailed_csv_path}")
    print(f"MOT prediction file     : {mot_output_path}")

    return sequence_summary


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 80)
    print("YOLO11n + ByteTrack on DUT Anti-UAV")
    print("=" * 80)

    tracking_root = resolve_nested_folder(
        TRACKING_FOLDER
    )

    print(f"Project root    : {PROJECT_ROOT}")
    print(f"Model path      : {MODEL_PATH}")
    print(f"Tracking root   : {tracking_root}")
    print(f"Output root     : {OUTPUT_ROOT}")
    print(f"Tracker         : {TRACKER_CONFIG}")
    print(f"Image size      : {IMG_SIZE}")
    print(f"Confidence      : {CONF_THRESHOLD}")
    print(f"IoU threshold   : {IOU_THRESHOLD}")
    print(f"Device          : {DEVICE}")

    if DEVICE != "cpu":
        print(
            f"GPU             : "
            f"{torch.cuda.get_device_name(0)}"
        )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found:\n"
            f"{MODEL_PATH}\n\n"
            "Update MODEL_PATH so that it points to "
            "your full-training best.pt file."
        )

    if not tracking_root.exists():
        raise FileNotFoundError(
            f"Tracking dataset not found:\n"
            f"{tracking_root}"
        )

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    sequence_dirs = find_sequence_directories(
        tracking_root
    )

    if not sequence_dirs:
        raise RuntimeError(
            "No matching tracking sequences were found.\n"
            f"Requested sequences: {SEQUENCES_TO_RUN}"
        )

    print(
        "\nSequences selected: "
        + ", ".join(
            path.name
            for path in sequence_dirs
        )
    )

    all_summaries = []

    for sequence_dir in sequence_dirs:
        summary = track_sequence(sequence_dir)
        all_summaries.append(summary)

    summary_csv_path = (
        OUTPUT_ROOT
        / "bytetrack_sequence_summary.csv"
    )

    with summary_csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as summary_file:
        fieldnames = [
            "sequence",
            "frames",
            "frames_with_detections",
            "frames_without_detections",
            "total_detections",
            "unique_track_ids",
            "elapsed_seconds",
            "average_fps",
            "video_output",
            "csv_output",
            "mot_output",
            "status",
        ]

        writer = csv.DictWriter(
            summary_file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for summary in all_summaries:
            writer.writerow(summary)

    print("\n" + "=" * 80)
    print("ByteTrack processing completed")
    print("=" * 80)

    print(f"Sequences processed: {len(all_summaries)}")
    print(f"Summary CSV       : {summary_csv_path}")


if __name__ == "__main__":
    main()