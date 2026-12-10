# Galaxy Morphology Classification

Deep learning model that classifies galaxy images into 10 morphology classes (Galaxy10 DECaLS), served as a web API in a Docker container. Educational project.

## Problem description

The shape of a galaxy (spiral, elliptical, edge-on, merging...) is a clue to its history, but sky surveys produce millions of images and classifying them by hand does not scale. The labels used here come from volunteer votes in Galaxy Zoo.

A model can pre-classify new images and return a probability for each class. In practice, confident predictions could be accepted automatically and uncertain ones sent to a human reviewer. This project builds and evaluates that classifier and exposes it through an API: you upload an image and get the predicted class with its probabilities.

## Data

[Galaxy10 DECaLS](https://astronn.readthedocs.io/en/stable/galaxy10.html): 17,736 RGB images of 256x256 pixels in 10 classes. Images come from the DESI Legacy Imaging Surveys and labels from Galaxy Zoo. Both are published under CC BY 4.0. The file is 2.5 GB, so it is **not** included: `src/download_data.py` downloads it and verifies its SHA-256 checksum.

| Class | Images | | Class | Images |
|---|---|---|---|---|
| Disturbed | 1,081 | | Unbarred tight spiral | 1,829 |
| Merging | 1,853 | | Unbarred loose spiral | 2,628 |
| Round smooth | 2,645 | | Edge-on, no bulge | 1,423 |
| In-between round smooth | 2,027 | | Edge-on, with bulge | 1,873 |
| Cigar shaped smooth | 334 | | Barred spiral | 2,043 |

Only the split indices (`data/splits.npz`, a stratified 70/15/15 split with seed 42) are committed, so every experiment uses the same sets. The sample images in `examples/` come from the test split.

## Exploratory analysis (`notebook.ipynb`)

![One example per class](docs/examples.png)
- No missing images or labels. The dataset is moderately imbalanced: the rare class has only 334 images (1.9%), so besides accuracy I report macro F1, per-class recall and confusion matrices.
- Several classes look alike (round, in-between and cigar-shaped smooth galaxies; tight and loose spirals) and some labels are ambiguous, so 100% accuracy is not expected.
- Galaxies have no preferred orientation, so flips and rotations are valid augmentations.
- Redshift is not used as an input: it overlaps across classes, has missing values and would not be available for a new image. Only the image is used.

## Experiments

All experiments train on the training split and are compared on the validation split (one run each unless stated). The test split was used only once, at the end. With 2,661 validation images the standard error of the accuracy is about 0.7 points, and re-running the same configuration changed the result by a few tenths of a point, so differences below about 1.5 points are not interpreted.

| Experiment (ResNet18 pretrained on ImageNet unless stated) | Accuracy | Macro F1 |
|---|---|---|
| Center crop 176, input 176 px, 12 epochs | 0.869 | 0.848 |
| Center crop 176, input 128 px, 20 epochs | 0.866 | 0.848 |
| Input 224 px (about 2.7x slower) | 0.866 | 0.843 |
| Center crop 176, input 128 px | 0.868 | 0.842 |
| Full image, 128 px, 20 epochs | 0.856 | 0.836 |
| Full image, 128 px (baseline, two runs) | 0.852 to 0.854 | 0.827 to 0.832 |
| Baseline + dropout 0.3 | 0.850 | 0.827 |
| Baseline + learning rate 1e-3 | 0.848 | 0.822 |
| Baseline + class weights | 0.840 | 0.818 |
| EfficientNet-B0 | 0.840 | 0.814 |
| Baseline + learning rate 1e-4 | 0.831 | 0.811 |
| Baseline without augmentation | 0.796 | 0.762 |
| Small CNN trained from scratch (20 epochs) | 0.774 | 0.735 |

What the experiments show:
- **Augmentation matters most.** Without flips and rotations the accuracy drops by about 5 points and the training loss goes to 0.007, a clear case of overfitting.
- **Transfer learning beats training from scratch** by about 8 points, with fewer epochs and less time.
- **A center crop helps**, probably because the galaxy fills more of the input. Dropout, other learning rates, class weights, EfficientNet-B0 and longer training do not give a clear gain.
- The search ends on a plateau around 0.87 accuracy and 0.85 macro F1. Two further planned runs (crop 128 at 128 px, and crop 176 at 176 px for 20 epochs) were interrupted when the notebook kernel died (cause not confirmed) and were not repeated. The final seed repeats were run as separate processes (`src/run_one.py`, `run_seeds.sh`).

**Selected configuration** (chosen on validation): ResNet18 pretrained, center crop 176 without resizing, 12 epochs, AdamW (lr 3e-4, weight decay 1e-4), cosine schedule, batch size 64, no dropout, flips and rotations as augmentation. Three seeds on validation: accuracy 0.869 ± 0.002, macro F1 0.850 ± 0.002.

## Final results (test split, used once)

| Seed | Accuracy | Macro F1 |
|---|---|---|
| 1 | 0.862 | 0.845 |
| 2 | 0.872 | 0.858 |
| 3 | 0.871 | 0.853 |
| **Mean ± std** | **0.868 ± 0.006** | **0.852 ± 0.006** |

Test results agree with validation, so there is no sign of overfitting to the validation set. With 2,661 test images the standard error of the accuracy is about 0.65 points, so the differences between seeds are within noise. The deployed model is seed 2 (best on validation).

Per class (seed 2): the best classes reach F1 of 0.93 to 0.94 (edge-on with bulge, in-between round smooth, edge-on without bulge, round smooth). The weakest is **Disturbed** (recall 0.49, F1 0.60), often predicted as unbarred loose spiral (14%), round smooth (9%) or in-between round smooth (9%). Tight and loose spirals are confused with each other (about 10%), which is expected since they are two ends of a continuous scale. Cigar shaped smooth reaches recall 0.96, but there are only 50 test images, so that value is uncertain.

## Limitations

- Labels come from volunteers and some classes are ambiguous.
- One dataset, one split and three seeds: the numbers are not a guarantee on other surveys or image conditions.
- The search covered three architectures and a small set of hyperparameters (no search over the size of an extra hidden layer).
- The API expects images that look like the training data (256x256 DECaLS cutouts); other images are resized, with unpredictable results. Probabilities have not been checked for calibration.
- Not deployed to a cloud service.

## Project structure

```
galaxy-morphology/
├── data/splits.npz            # train/validation/test indices (the dataset itself is not committed)
├── docs/examples.png      # the API answering a request
├── examples/                  # 4 test images to try the API
├── models/final.pt            # trained model for the API (CPU weights, about 45 MB)
├── results/                   # JSON results of the seed runs and the test evaluation
├── src/
│   ├── download_data.py       # downloads Galaxy10 DECaLS and checks its checksum
│   ├── check_data.py          # counts per class and example grid
│   ├── galaxy.py              # data loading, models and training loop
│   ├── run_one.py             # runs one experiment in its own process
│   ├── export_final.py        # packages a checkpoint for the API
│   └── save_samples.py        # saves example test images
├── notebook.ipynb             # EDA, experiments and final evaluation
├── train.py                   # trains the final model and saves models/final.pt
├── predict.py                 # FastAPI service
├── run_seeds.sh               # seed repeats
├── requirements.txt           # dependencies (training and notebook)
├── requirements-docker.txt    # dependencies of the container
├── Dockerfile
└── README.md
```

## How to run

Tested on Ubuntu with Python 3.11 and a GTX 1060 (6 GB). PyTorch 2.2.0 has no builds for Python 3.13, so use 3.11. Training also works on CPU, but much more slowly.

### 1. Environment

```bash
git clone https://github.com/Gus-IA/galaxy-morphology.git
cd galaxy-morphology
python3.11 -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
```

If `python3.11` is not installed, use conda instead: `conda create -n galaxy python=3.11` and `conda activate galaxy`.

PyTorch 2.2.0 is not compatible with NumPy 2, so NumPy is pinned to 1.26.4 in the requirements files. Use Python 3.11, check it with `python --version`, and install with `python -m pip` so that packages go to this interpreter.


Install PyTorch first, then the rest (with an NVIDIA GPU; for CPU use `https://download.pytorch.org/whl/cpu` instead):

```bash
pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### 2. Data

```bash
python src/download_data.py        # 2.5 GB, checks the checksum
python src/check_data.py           # optional: counts per class and docs/examples.png
```

### 3. Notebook (EDA, experiments, evaluation)

```bash
jupyter notebook notebook.ipynb
```

The notebook recreates `data/splits.npz` with the same seed. Training cells take a long time, and the seed repeats were run with `bash run_seeds.sh` (results in `results/`).

### 4. Train the final model

```bash
python train.py
```

It trains the selected configuration with seed 2 and overwrites `models/final.pt`. It takes several minutes on a GPU. GPUs are not fully deterministic, so the metrics can differ from the reported ones by a few tenths of a point.

A clean re-run of `train.py` in a fresh environment gave validation accuracy 0.870 and macro F1 0.851 (the reported run: 0.872 and 0.852).

### 5. Run the API locally

```bash
uvicorn predict:app --port 9696
```

Interactive documentation: http://localhost:9696/docs. In another terminal:

```bash
curl -F "file=@examples/class5.png" http://localhost:9696/predict
```

Example of the answer (shortened):

```json
{"prediction": "Barred spiral", "probability": 0.9957,
 "top3": [{"class": "Barred spiral", "probability": 0.9957},
          {"class": "Unbarred tight spiral", "probability": 0.0014},
          {"class": "Unbarred loose spiral", "probability": 0.0011}]}
```

`GET /health` returns `{"status": "ok"}`. The endpoint `/predict` only accepts POST with an image file (maximum 5 MB).

![API demo](docs/service_demo.png)

### 6. Run with Docker

```bash
docker build -t galaxy-morphology .
docker run --rm -p 9696:9696 galaxy-morphology
```

Then send the same `curl` request. The image uses CPU-only PyTorch and takes a few GB.

## Credits and license

- Data: Galaxy10 DECaLS (CC BY 4.0), with images from the DESI Legacy Imaging Surveys and labels from Galaxy Zoo. The images in `examples/` and `docs/` are taken from that dataset.
- Code: MIT license.
