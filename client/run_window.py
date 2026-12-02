"""The operator window:  python client/run_window.py --start-api     (see fada_client/window.py for the options)"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "common"), str(ROOT / "client")]
from fada_client.window import main

if __name__ == "__main__":
    main()
