# digit-yolo

Reads house numbers in photos. A fine-tuned YOLO11n finds the individual digits, and a small set of geometric rules joins them into whole numbers such as `380`.

On the 13,068 photos of the SVHN test set, it reads **84.5% of the numbers completely correctly**.

## How it works

```
photo  ->  YOLO11n  ->  3, 8, 0 with boxes  ->  join_digits  ->  "380"
```

1. **Detection.** The model has ten classes, one per digit. For every digit it finds, it predicts the class, a box and a confidence.
2. **Joining.** `join_digits` goes through the digits from left to right and puts neighbours in the same number when they are close, level and of similar height. The limits are relative to digit height, so they don't depend on the distance to the number.

I detect digits rather than whole numbers because there are only ten digits, while a model with one class per number could never read a number it wasn't trained on. It also means one photo can contain several numbers of any length. The price is that one missed digit makes the whole number wrong.

Numbers are returned as text, so `007` keeps its zeros. The confidence of a number is that of its least certain digit.

## Results

| Test set | |
| --- | --- |
| Whole numbers read correctly | 84.5% |
| mAP50, single digits | 0.906 |
| Precision / recall | 0.908 / 0.880 |
| mAP50-95 | 0.433 |

A number counts as correct only if the output matches the label exactly, with nothing missing and nothing extra. The confidence limit (0.25) was chosen on the validation photos, not on the test set.

| Digits in the number | Correct | Photos |
| --- | --- | --- |
| 1 | 77% | 2,483 |
| 2 | 86% | 8,356 |
| 3 | 85% | 2,081 |
| 4 | 83% | 146 |
| 5 | 0% | 2 |

## Data

[SVHN](http://ufldl.stanford.edu/housenumbers/) in its original format: 46,470 street photos with a box around each of their 99,289 digits. I hold out 10% of the training photos for validation, split by photo so that digits from one photo never end up in two sets.

Two properties of the data shaped the training setup:

- **The photos are tiny** (median 104 x 47 pixels in the training set), so training runs at 320 pixels.
- **They are cropped around the number**, so the digits look large. Strong scale augmentation (`scale=0.7`) shows the model smaller digits as well.

Flips are turned off, because a mirrored digit is no longer the same digit.

## Limitations

- **Vertical numbers are not joined.** An `8` above a `5` comes out as two numbers.
- **Similar shapes get confused** in blurry photos. The most common mix-up is an `8` read as a `6`.
- **Ordinary photos are untested.** The scores are for SVHN photos at 320 pixels. `07_read_numbers.ipynb` predicts at 640 to help with smaller numbers, but I haven't measured accuracy there.
- **Some labels look incomplete.** At least one "mistake" I looked at seems to be a correct reading of a digit the label left out. I don't know how common this is.

Joining vertical numbers and checking the single-digit mistakes for label errors are the next things I would work on.

## Project structure

| Notebook | Purpose | Output |
| --- | --- | --- |
| `01_load_data.ipynb` | Download SVHN and flatten its MATLAB labels | `data/raw/`, `data/labels.csv` |
| `02_eda.ipynb` | Digit balance, number length, digit size | |
| `03_preprocessing.ipynb` | Clean boxes, split, convert to YOLO format | `data/yolo/` |
| `04_training.ipynb` | Fine-tune YOLO11n | `best.pt` |
| `05_evaluation.ipynb` | Score digits and whole numbers, look at mistakes | `metrics.json` |
| `06_save_to_huggingface.ipynb` | Publish the weights and model card | Hugging Face repository |
| `07_read_numbers.ipynb` | Read new photos or a webcam | |

Each notebook uses files written by earlier ones. The data, weights and metrics are not tracked in git.

## Running it

The project uses Python 3.12 and [uv](https://docs.astral.sh/uv/). PyTorch comes in two variants:

```bash
uv sync --extra gpu   # NVIDIA GPU
uv sync --extra cpu   # everything else
uv run --no-sync jupyter lab
```

Training took about 25 minutes on an RTX 4090. The other notebooks run without a GPU, though evaluation is slower.

On a server without a desktop, OpenCV may fail with a missing `libGL.so.1`. Installing `libgl1` and `libglib2.0-0` fixes that.

## Licences

SVHN is for non-commercial use only. Ultralytics YOLO and the trained weights are under AGPL-3.0.
