# Hand detector

A YOLO26 nano model with one class, `hand`, used by the privacy filter and the automatic capture. It is not a certified safety function.

Run from the repository root:
```bash
python hands/prepare_hands.py        # Ultralytics Hand Keypoints dataset (AGPL-3.0)
python hands/train_hands.py          # first model, bare hands; also writes the list used below
python hands/prepare_ipa.py          # part of the Fraunhofer IPA dataset with gloves (CC BY 4.0)
python hands/prepare_mixed.py
python hands/train_hands_gloves.py   # mixed model (bare and gloved hands)
```
Put the resulting `best.pt` in `client/models/hands.pt`. The datasets are downloaded from their authors and are not republished here. The gloved data holds one kind of glove only: test with the gloves you use.
