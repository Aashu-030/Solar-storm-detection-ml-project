"""
run_project.py

One-click launcher for the Space Weather AI Mission Control Platform.
- Automatically switches working directory to the project root.
- Verifies dataset and trained model artifacts exist; runs pipeline.py if missing.
- Launches the hardened Streamlit dashboard (app.py).
"""

import os
from pathlib import Path
import subprocess
import sys


def main() -> int:
    project_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(project_dir)
    print(f"[Launcher] Working directory set to: {project_dir}")

    data_file = Path("data/real_nasa_omni_data_v3.csv")
    mlp_weights = Path("models/mlp_weights.pt")
    checksums = Path("models/checksums.sha256")

    if not data_file.exists():
        print(f"[Launcher] Dataset missing: {data_file}")
        print("[Launcher] Running pipeline.py to verify/build artifacts...")
        subprocess.run([sys.executable, "pipeline.py"], check=True)
    elif not mlp_weights.exists() or not checksums.exists():
        print("[Launcher] Trained model artifacts missing. Running pipeline.py...")
        subprocess.run([sys.executable, "pipeline.py"], check=True)
    else:
        print("[Launcher] Dataset and model artifacts verified on disk.")

    print("[Launcher] Starting Space Weather AI Mission Control (app.py)...")
    try:
        result = subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py"])
        return result.returncode
    except KeyboardInterrupt:
        print("\n[Launcher] Shutting down Mission Control.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
