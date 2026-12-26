"""Reproduce the whole dashboard from the locally downloaded UCI workbook."""
from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parent
steps=["retail_analysis_refactored.py","build_dashboard.py","retail_extended.py","retail_cancellations.py","retail_dashboard_polish.py","retail_validation.py","retail_finalize.py"]
for script in steps:
    print("\nRUNNING",script,flush=True)
    args=["--no-package"] if script=="retail_finalize.py" else []
    subprocess.run([sys.executable,str(ROOT/script),*args],cwd=ROOT,check=True)
