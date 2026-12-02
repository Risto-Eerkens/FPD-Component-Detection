"""FOR THE DEVELOPER: forget the SAM hardware and model chosen in Edit profile, so the root can choose them again"""
import sys
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))
from fada_common.settings import load_settings
from fada_server.training_page import TrainingStore

store = TrainingStore(load_settings().data_dir / "training.db")
model, when = store.sam_model()
gpu, name = store.sam_gpu()
if not model:
    sys.exit("SAM is not configured: nothing to reset.")
print(f"Now: model {model} (chosen {when}), hardware {'GPU ' + name if gpu else 'CPU'}.")
if input("Type RESET to forget them: ") != "RESET":
    sys.exit("nothing changed")
store.reset_sam()
print("done: the root can choose again in Edit profile (restart the server so a reserved GPU is offered to Training again).")
