from pathlib import Path
import re

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRACKEVAL_ROOT = PROJECT_ROOT / "TrackEval"

if not TRACKEVAL_ROOT.exists():
    raise FileNotFoundError(f"TrackEval folder not found: {TRACKEVAL_ROOT}")

replacements = {
    r"\bnp\.float\b": "float",
    r"\bnp\.int\b": "int",
    r"\bnp\.bool\b": "bool",
}

changed_files = []

for py_file in TRACKEVAL_ROOT.rglob("*.py"):
    text = py_file.read_text(encoding="utf-8", errors="ignore")
    new_text = text

    for pattern, replacement in replacements.items():
        new_text = re.sub(pattern, replacement, new_text)

    if new_text != text:
        py_file.write_text(new_text, encoding="utf-8")
        changed_files.append(py_file)

print("Patch completed.")
print(f"Files changed: {len(changed_files)}")

for file in changed_files:
    print(file)