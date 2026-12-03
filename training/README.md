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

## Training page of the server

The page reads the same `metadata.csv` and `dataset/` folder: any set of photos works, and a new display appears as soon as its photos and rows are added. Reviewed photos sent by the stations are added from the page. Optional rules (display kept for the final test, training-only displays, displays used before) are set in `server/config.yaml`, section `admin.training`.
