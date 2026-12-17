"""Launch SMS Shield with either `python app.py` or `streamlit run app.py`.

No ChatGPT account, OpenAI API key or sign-in service is used by this app.
"""
from __future__ import annotations

import runpy
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def main() -> int:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
    except ImportError:
        print("Streamlit is not installed. Install the requirements first:")
        print(f'"{sys.executable}" -m pip install -r "{ROOT / "requirements.txt"}"')
        return 1

    if get_script_run_ctx(suppress_warning=True) is None:
        # cwd makes configuration and relative paths independent of the caller.
        # Streamlit opens the default browser. Keep this terminal running.
        command = [sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"),
                   "--server.headless=false", *sys.argv[1:]]
        try:
            return subprocess.call(command, cwd=ROOT)
        except KeyboardInterrupt:
            return 0

    runpy.run_path(str(ROOT / "streamlit_app.py"), run_name="__main__")
    return 0


if __name__ == "__main__":
    status = main()
    if status:
        raise SystemExit(status)
