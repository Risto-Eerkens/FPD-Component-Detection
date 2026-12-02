"""Some tests need photos of the dataset and model weights. Neither is in the repository: without them the test says SKIP and ends normally."""
import sys
from pathlib import Path


def need(*files):
    missing = [str(f) for f in files if not Path(f).exists()]
    if missing:
        print(f"SKIP: needs files that are not in the repository (dataset photos, model weights): {', '.join(missing)}")
        sys.exit(0)
