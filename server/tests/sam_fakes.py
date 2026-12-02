"""A fake CVAT folder (only the SAM function files) and a fake nuctl program, for the tests of the SAM installation. Nothing here touches Docker."""
import stat
from pathlib import Path

YAML_CPU = """metadata:
  name: pth-facebookresearch-sam-vit-h
  namespace: cvat
  annotations:
    name: Segment Anything
    version: 2
spec:
  build:
    image: cvat.pth.facebookresearch.sam.vit_h
    directives:
      preCopy:
        - kind: RUN
          value: curl -O https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
"""
YAML_GPU = YAML_CPU.replace("vit_h\n", "vit_h:latest-gpu\n") + "        - kind: ENV\n          value: NVIDIA_VISIBLE_DEVICES=all\n"
HANDLER = 'class ModelHandler:\n    def __init__(self):\n        self.sam_checkpoint = "/opt/nuclio/sam/sam_vit_h_4b8939.pth"\n        self.model_type = "vit_h"\n'


def make_fake_cvat(root, fail_flag=None, sleep=0.3):
    """Returns {'nuctl': path, 'dir': path, 'calls': file with the arguments of every call}."""
    root = Path(root)
    fn = root / "cvat" / "serverless/pytorch/facebookresearch/sam/nuclio"
    fn.mkdir(parents=True)
    (fn / "function.yaml").write_text(YAML_CPU)
    (fn / "function-gpu.yaml").write_text(YAML_GPU)
    (fn / "model_handler.py").write_text(HANDLER)
    calls = root / "nuctl_calls.txt"
    nuctl = root / "nuctl"
    flag = f'[ -e "{fail_flag}" ] && [ "$1" = "deploy" ] && echo "boom: build failed" && exit 3\n' if fail_flag else ""
    nuctl.write_text(f'#!/bin/bash\necho "$@" >> "{calls}"\nsleep {sleep}\n{flag}exit 0\n')
    nuctl.chmod(nuctl.stat().st_mode | stat.S_IEXEC)
    return {"nuctl": str(nuctl), "dir": str(root / "cvat"), "calls": calls}
