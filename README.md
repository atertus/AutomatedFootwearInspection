# Shoe scanner

Software for a footwear scanning rig that sorts used shoes for recycling. One capture
photographs a table of shoes from five cameras. The software finds every shoe, matches
each shoe's views across the cameras, and gives each one a **brand** and a **condition
grade**. Shoes it is unsure about are flagged for a person to check. Corrections feed
back into training.

Everything runs locally on open models (CLIP, OWLv2, DINOv2). No photos leave the machine.

## The rig
| Camera | Position | Used as |
|---|---|---|
| `gige2` | above, straight down (20 MP) | `top`: the reference all views are matched to |
| `gige1`, `gige3` | above, angled (20 MP) | `angled_a`, `angled_b`: side views |
| `cam0`, `cam1` | below the glass, wide-angle IMX519 | `bottom`: soles |

## How it works
1. **Find shoes** (`shoe_preprocess.py`). OWLv2 detects shoes in each photo, in tiles, and saves a crop per shoe.
2. **Group views.**
   - Top cameras are matched to `gige2` automatically, with DINOv2 appearance matching and RANSAC.
   - Bottom cameras are matched through points clicked once per rig set-up (`rig_setup/points_cam*.json`).
3. **Brand** (`shoe_ai.py`). Two opinions are combined: CLIP compared with brand names (`brands.txt`), and a small model trained on brand-sorted rig shoes (`brand.npz`). Each view is tried at four rotations, and the views are combined per shoe.
4. **Condition.** A small model on CLIP features (`condition.npz`) grades each shoe as `1_like_new`, `2_good`, `3_worn` or `4_damaged`. An inspector checks for dirt, creasing, scuffs, sole wear and yellowing compared with the typical rig shoe, and can move the grade one step.
5. **Report.** `report.csv` has one line per shoe, with blank `correct_brand` / `correct_condition` columns for a person to fill in. `report_N.jpg` shows each shoe's photos with its guesses.
6. **Learn.** `import-corrections` turns those columns into training data, and `train-brand` / `train-condition` retrain.

Millimetre measurement and shoe size need the rig calibrated. See [calibration_kit/CALIBRATION.md](calibration_kit/CALIBRATION.md).

## Install
```
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```
The first run downloads the model weights (CLIP, OWLv2) from Hugging Face, and DINOv2 through `torch.hub`. A GPU is optional; everything also runs on a CPU, more slowly.

Check the install without any downloads:
```
python shoe_ai.py selftest
python shoe_preprocess.py selftest
```

## Use it
### Notebook
Open [shoe_scanner.ipynb](shoe_scanner.ipynb). It walks through scanning, looking at results, correcting, and retraining:
```python
from shoe_notebook import Scanner
sc = Scanner()
scan = sc.scan("capture_0003")        # folder with the five camera photos
scan.unsure()                         # shoes flagged for checking
scan.show("shoe_07")                  # photos, guesses and marks found
scan.correct("shoe_07", brand="Nike", condition="2_good")
sc.import_corrections(scan)
sc.train_brand()
```

### Command line
```
python shoe_ai.py scan --images capture_0003/ --out scan_0003/
python shoe_ai.py import-corrections scan_0003/report.csv
python shoe_ai.py train-brand --images rig_labelled/
python shoe_ai.py train-condition --labels rig_condition.csv --out condition_try.npz
python shoe_preprocess.py pick-points --crops scan_0003/ --camera cam0   # once per rig set-up
```
Run any script with `-h` for every command.

## Files
| File | What it is |
|---|---|
| `shoe_preprocess.py` | Finding shoes, grouping views, calibration (lens, table), fake-rig demo |
| `shoe_ai.py` | Brand, condition, inspector, reports, training and testing |
| `shoe_notebook.py` | Notebook front end (`Scanner`, `Scan`) |
| `shoe_scanner.ipynb` | Example notebook |
| `shoe_pipeline.py` | Watched-folder service with a local database and dashboard upload (untested draft) |
| `shoe_errors.py` | `ShoeError`, raised for problems you can fix |
| `brands.txt` | Brands to recognise, one per line. Keep it to brands that actually arrive: a long list lowers accuracy |
| `brand.npz`, `condition.npz` | Current trained brand and condition models (small, about 64 KB together) |
| `rig_condition.csv` | Hand-graded rig shoes (`slot_dir,grade`) |
| `rig_setup/` | Clicked points matching the bottom cameras to the top camera |
| `calibration_kit/` | Printable checkerboard and calibration guide |

## Data (not in this repository)
Photos stay on the local disk and are excluded by `.gitignore`:
- **Rig captures and scans:** `capture_*/`, `5cameratest/`, `scan_*/`, `rig_crops/`.
- **Brand-sorted rig shoes:** `rig_labelled/<Brand>/<shoe>/`, used by `train-brand`.
- **Web listing photos sorted by grade:** `condition_photos/<grade>/`. These were used to train the current `condition.npz`.
- **Optional UT Zappos50K sneaker copies:** `zappos_labelled/`, made with `import-zappos`. That dataset is licensed for academic, non-commercial use only.

## Results so far
These come from small samples: one capture of 36 shoes, of which 26–30 are labelled. Treat them as directions.

| | Result |
|---|---|
| Brand, per shoe, held out of training | 48–54% with both opinions combined (23% names only, 28–35% trained model only) |
| Condition, against 30 hand grades | 57% exact, 90% within one grade (always answering "good" gets 50%) |
| Adding UT Zappos50K sneakers | No gain: catalogue photos look too unlike worn shoes on the rig |
| Removing backgrounds (SAM 2 cut-outs) | No clear gain |

The main limit is labelled rig data. About 150 hand-graded rig shoes should let a model trained on rig grades take over condition.
