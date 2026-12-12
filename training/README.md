# Training

Run from this folder. The dataset is not distributed: use your own, in YOLO segmentation format.

```text
training/dataset/data.yaml          class names, same ids and order as common/fada_common/classes.yaml
training/dataset/images/train/      photos
training/dataset/labels/train/      one .txt per photo (class id and polygon, normalised)
training/metadata.csv               columns image, display_id: which physical display each photo shows
```

1. Folds, leave one display out: `python make_folds.py --data dataset --meta metadata.csv --test <display kept for the final test>`
2. Train one fold: `python train.py --fold <display> --model yolo26s-seg.pt` (add `--no-amp` if the loss becomes NaN, seen on GTX 16xx cards)
3. Evaluate every fold: `python evaluate.py --model yolo26s-seg`

Keep the test display out of training and tuning, and run it once at the end.

### Settings of the reported results
The results in the report (cross-validation and final test) used `--copy-paste 0.5`; the default of `train.py` is 0.3. The other settings are the defaults of `train.py` (100 epochs, early stopping with patience 30, batch 2, image size 640, rotation 45, seed 0):
```bash
python train.py --fold <display> --model yolo26x-seg.pt --copy-paste 0.5
```
The best epoch is chosen on a validation display that is not the test display. Add `--no-amp` on GTX 16xx cards. The large model (`yolo26x-seg`) was trained on a 12 GB GPU; use a smaller batch on smaller cards.

## Training page of the server

The page reads the same `metadata.csv` and `dataset/` folder: any set of photos works, and a new display appears as soon as its photos and rows are added. Reviewed photos sent by the stations are added from the page. Optional rules (display kept for the final test, training-only displays, displays used before) are set in `server/config.yaml`, section `admin.training`.
