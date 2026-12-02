"""Build the file lists and dataset yaml of the hand detector that also sees gloves"""
import argparse
import random
from pathlib import Path

H = Path("hands")
ap = argparse.ArgumentParser()
ap.add_argument("--n-bare-public", type=int, default=3000)
ap.add_argument("--glove-repeat", type=int, default=2)
a = ap.parse_args()

def imgs(p):
    return sorted(str(f.resolve()) for f in Path(p).glob("*.jpg"))
pub = [l.strip() for l in (H / "train_4000.txt").read_text().splitlines() if l.strip()]   # the same fixed random 4000 of the first run
random.Random(0).shuffle(pub)
pub = pub[:a.n_bare_public]
ipa_bare = imgs(H / "data_ipa/bare/images")
gl = imgs(H / "data_ipa/gloved/images")
gl_tr = [f for f in gl if Path(f).name.startswith("tr_")]
gl_te = [f for f in gl if Path(f).name.startswith("te_")]
num = lambda f: int(Path(f).stem.rsplit("_", 1)[1])
gl_te_val = [f for f in gl_te if num(f) <= 3300]
gl_te_test = [f for f in gl_te if num(f) > 3300]
ipa_val = imgs(H / "data_ipa/val/images")
pub_val = [l.strip() for l in (H / "val_small.txt").read_text().splitlines() if l.strip()]

train = pub + ipa_bare + gl_tr * a.glove_repeat
val = pub_val + ipa_val + gl_te_val
lists = {"train_mixed": train, "val_mixed": val, "val_bare_public": pub_val, "val_bare_ipa": ipa_val, "val_gloved": gl_te_val, "test_gloved": gl_te_test}
for k, v in lists.items():
    (H / f"{k}.txt").write_text("\n".join(v) + "\n")
    print(f"{k:16s} {len(v):6d} images")
root = (H / "data").resolve()
for k in lists:
    if k == "train_mixed":
        continue
    (H / f"hands_{k}.yaml").write_text(f"path: {root}\ntrain: {(H / 'train_mixed.txt').resolve()}\nval: {(H / (k + '.txt')).resolve()}\nnames:\n  0: hand\n")
(H / "hands_mixed.yaml").write_text(f"path: {root}\ntrain: {(H / 'train_mixed.txt').resolve()}\nval: {(H / 'val_mixed.txt').resolve()}\nnames:\n  0: hand\n")
print("yaml: hands/hands_mixed.yaml (train + val), hands/hands_<set>.yaml for each evaluation set")
