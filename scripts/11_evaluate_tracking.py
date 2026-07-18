from pathlib import Path
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRACKEVAL_ROOT = PROJECT_ROOT / "TrackEval"

TRACKEVAL_SCRIPT = (
    TRACKEVAL_ROOT
    / "scripts"
    / "run_mot_challenge.py"
)

EVAL_DATA_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "tracking"
    / "trackeval_data"
)

GT_FOLDER = (
    EVAL_DATA_ROOT
    / "gt"
    / "mot_challenge"
)

TRACKERS_FOLDER = (
    EVAL_DATA_ROOT
    / "trackers"
    / "mot_challenge"
)

BENCHMARK = "DUTAntiUAV"
SPLIT = "train"

TRACKERS_TO_EVAL = [
    "ByteTrack",
    "BoTSORT",
]


def main():
    print("=" * 80)
    print("DUT Anti-UAV Tracking Evaluation using TrackEval")
    print("=" * 80)

    print(f"Project root      : {PROJECT_ROOT}")
    print(f"TrackEval script  : {TRACKEVAL_SCRIPT}")
    print(f"GT folder         : {GT_FOLDER}")
    print(f"Trackers folder   : {TRACKERS_FOLDER}")
    print(f"Benchmark         : {BENCHMARK}")
    print(f"Split             : {SPLIT}")
    print(f"Trackers          : {TRACKERS_TO_EVAL}")

    if not TRACKEVAL_SCRIPT.exists():
        raise FileNotFoundError(
            f"TrackEval script not found:\n{TRACKEVAL_SCRIPT}\n\n"
            "Run this first:\n"
            "git clone https://github.com/JonathonLuiten/TrackEval.git"
        )

    if not GT_FOLDER.exists():
        raise FileNotFoundError(
            f"Ground-truth folder not found:\n{GT_FOLDER}\n\n"
            "Run scripts\\10_prepare_tracking_evaluation.py first."
        )

    if not TRACKERS_FOLDER.exists():
        raise FileNotFoundError(
            f"Trackers folder not found:\n{TRACKERS_FOLDER}\n\n"
            "Run scripts\\10_prepare_tracking_evaluation.py first."
        )

    command = [
        sys.executable,
        str(TRACKEVAL_SCRIPT),

        "--GT_FOLDER",
        str(GT_FOLDER),

        "--TRACKERS_FOLDER",
        str(TRACKERS_FOLDER),

        "--BENCHMARK",
        BENCHMARK,

        "--SPLIT_TO_EVAL",
        SPLIT,

        "--TRACKERS_TO_EVAL",
        *TRACKERS_TO_EVAL,

        "--METRICS",
        "HOTA",
        "CLEAR",
        "Identity",

        "--USE_PARALLEL",
        "False",

        "--NUM_PARALLEL_CORES",
        "1",

        # Important for custom/non-pedestrian datasets.
        # We already converted our UAV class into MOT class id 1.
        "--DO_PREPROC",
        "False",
    ]

    print("\nRunning command:")
    print(" ".join(command))

    print("\n" + "=" * 80)
    print("TrackEval output")
    print("=" * 80)

    result = subprocess.run(
        command,
        cwd=str(TRACKEVAL_ROOT),
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(
            "TrackEval failed. Check the error message above."
        )

    print("\n" + "=" * 80)
    print("Tracking evaluation completed")
    print("=" * 80)

    print("\nCheck these folders for results:")

    for tracker_name in TRACKERS_TO_EVAL:
        tracker_result_dir = (
            TRACKERS_FOLDER
            / f"{BENCHMARK}-{SPLIT}"
            / tracker_name
        )

        print(f"\n{tracker_name}:")
        print(tracker_result_dir)

        if tracker_result_dir.exists():
            for file_path in tracker_result_dir.rglob("*summary*.txt"):
                print(f"Summary file: {file_path}")

            for file_path in tracker_result_dir.rglob("*detailed*.csv"):
                print(f"Detailed CSV: {file_path}")


if __name__ == "__main__":
    main()