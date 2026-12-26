"""Run every phase in order: python run_all.py"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PHASES = [
    "Phase_1_Data_Collection/phase1_data_collection.py",
    "Phase_2_Data_Preprocessing/phase2_preprocessing.py",
    "Phase_3_Model_Training/phase3_training.py",
    "Phase_4_Evaluation/phase4_evaluation.py",
]

for script in PHASES:
    print(f"\n{'=' * 70}\n{script}\n{'=' * 70}")
    result = subprocess.run([sys.executable, str(ROOT / script)], cwd=ROOT)
    if result.returncode != 0:
        sys.exit(f"{script} failed (exit code {result.returncode})")
print("\nAll phases complete. See results/ for metrics and figures.")
