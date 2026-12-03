"""Helper (D3): turn a RealSense Viewer .ply plus its colour photo into a 16-bit depth PNG in millimetres, aligned to the photo.
The API does the same when you send the .ply as `depth`; use this script to see or keep the depth map.
Run from the repository root:  python common/tools/ply_to_depth.py <photo.png> <cloud.ply> <out_depth.png>
Prints the fitted intrinsics (fx = fy, cx, cy) and the colour error of the fit (lower is better). The fit is an estimate, not the factory calibration."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "client" / "config.yaml"))
from fada_common.core.ply import cloud_to_depth

if len(sys.argv) != 4:
    sys.exit(__doc__)
img = Image.open(sys.argv[1]).convert("RGB")
depth, (fx, fy, cx, cy), qc = cloud_to_depth(Path(sys.argv[2]).read_bytes(), img)
Image.fromarray(depth).save(sys.argv[3])
print(f"depth {img.width}x{img.height}: {np.count_nonzero(depth) / depth.size:.0%} of the pixels have a value; colour fit error {qc:.1f}")
print(f"intrinsics: fx={fx:.2f} fy={fy:.2f} cx={cx:.2f} cy={cy:.2f}")
