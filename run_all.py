"""Run the whole pipeline: python run_all.py   (needs the CSV files in data/raw, see data/raw/README.md)"""
import subprocess, sys
from pathlib import Path
src = Path(__file__).parent / "src"
for script in ["01_prepare_data.py", "02_analysis.py", "03_train_model.py"]:
    print(f"\n=== {script} ===")
    subprocess.run([sys.executable, script], cwd=src, check=True)
