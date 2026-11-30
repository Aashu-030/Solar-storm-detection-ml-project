"""
start_mission_control.py

One-click full-stack launcher for Space Weather Operations:
- Locks working directory to the project root.
- Starts FastAPI backend (uvicorn api:app on 127.0.0.1:8000).
- Starts Vite React frontend (npm run dev on 127.0.0.1:3000) inside frontend/.
- Polls both endpoints until healthy, then opens http://localhost:3000 in the default browser.
- Cleanly terminates both process trees on Ctrl + C.
"""

import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser


API_HEALTH_URL = "http://127.0.0.1:8000/api/health"
FRONTEND_URL = "http://127.0.0.1:3005"
BROWSER_URL = "http://localhost:3005"


def is_url_ready(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=1.5) as resp:
            return 200 <= resp.status < 400
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def terminate_process(proc: subprocess.Popen, name: str) -> None:
    if proc.poll() is not None:
        return
    print(f"[Launcher] Stopping {name} (PID {proc.pid})...")
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> int:
    project_dir = Path(os.path.dirname(os.path.abspath(__file__)))
    os.chdir(project_dir)
    frontend_dir = project_dir / "frontend"

    if not frontend_dir.exists():
        print(f"[Launcher] ERROR: frontend directory not found at {frontend_dir}")
        return 1

    print(f"[Launcher] Working directory: {project_dir}")
    print("[Launcher] Starting FastAPI backend on http://127.0.0.1:8000 ...")
    api_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=str(project_dir),
    )

    print("[Launcher] Starting Vite React frontend on http://127.0.0.1:3005 ...")
    if os.name == "nt":
        web_proc = subprocess.Popen(
            "npm run dev -- --port 3005 --host 127.0.0.1",
            cwd=str(frontend_dir),
            shell=True,
        )
    else:
        web_proc = subprocess.Popen(
            ["npm", "run", "dev", "--", "--port", "3005", "--host", "127.0.0.1"],
            cwd=str(frontend_dir),
        )

    try:
        print("[Launcher] Waiting for backend and frontend services to become ready...")
        api_ready = False
        web_ready = False
        deadline = time.time() + 60.0

        while time.time() < deadline:
            if api_proc.poll() is not None:
                print(f"[Launcher] ERROR: FastAPI exited prematurely with code {api_proc.returncode}.")
                return 1
            if web_proc.poll() is not None:
                print(f"[Launcher] ERROR: Vite dev server exited prematurely with code {web_proc.returncode}.")
                return 1

            if not api_ready and is_url_ready(API_HEALTH_URL):
                api_ready = True
                print("[Launcher] FastAPI backend is healthy (http://127.0.0.1:8000/api/health).")
            if not web_ready and is_url_ready(FRONTEND_URL):
                web_ready = True
                print("[Launcher] Vite frontend is ready (http://127.0.0.1:3005).")

            if api_ready and web_ready:
                break
            time.sleep(0.5)

        if api_ready and web_ready:
            print(f"[Launcher] Opening {BROWSER_URL} in default browser...")
            webbrowser.open(BROWSER_URL)
            print("[Launcher] Mission Control is running. Press Ctrl + C to stop both servers.")
        else:
            print("[Launcher] WARNING: Timed out waiting for one or more services. Opening browser anyway...")
            webbrowser.open(BROWSER_URL)

        while True:
            if api_proc.poll() is not None or web_proc.poll() is not None:
                print("[Launcher] One of the services stopped unexpectedly. Shutting down.")
                break
            time.sleep(1.0)

    except KeyboardInterrupt:
        print("\n[Launcher] Interrupt received (Ctrl + C). Shutting down Mission Control...")
    finally:
        terminate_process(web_proc, "Vite frontend")
        terminate_process(api_proc, "FastAPI backend")
        print("[Launcher] All services stopped cleanly.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
