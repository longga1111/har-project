# Human Activity Recognition: Deep Learning vs Naive Bayes

Recognising what a person is doing in a single still image (calling, cycling, dancing,
eating and 11 other activities), and comparing two very different approaches:

| | **EfficientNetB0** (deep learning) | **Gaussian Naive Bayes** (statistical / PGM) |
|---|---|---|
| Input | Raw image pixels (224×224) | 151 pose features from MediaPipe body landmarks |
| How it learns | Transfer learning from ImageNet, then fine-tuning | One Gaussian per feature per class, features assumed independent |
| Strength | Accuracy: uses objects and scene context (phone, bike, laptop) | Interpretability: every prediction splits into per-feature evidence |

## Results

| Model | Accuracy | Weighted F1 | Training time | Interpretable |
|---|---|---|---|---|
| **EfficientNetB0** | **78.13%** | **78.12%** | 15.9 min (2× GPU) | No |
| Gaussian Naive Bayes | 27.48% | 24.70% | 3 s (CPU) | Yes |

Chance level for 15 balanced classes is 6.7%. Full per-class reports are in
[`results/metrics.md`](results/metrics.md).

**Takeaways**

- The CNN is almost 3× more accurate. Many activities differ mainly in the *object* involved
  (texting vs calling vs using a laptop), which pose alone cannot see: Naive Bayes scores
  F1 0.04 on *texting* and 0.04 on *clapping*, while the CNN reaches 0.67 and 0.78.
- Both models do best on activities with a distinctive body shape: *cycling* (CNN F1 0.98,
  NB 0.39), *sleeping* and *running*.
- Naive Bayes trains in seconds and can explain itself, e.g. *"predicted cycling because both
  wrists are at handlebar height (0.53 vs 0.41 typical for dancing) and the hip angle is 102°"*.
- MediaPipe finds a person in 89.5% of images; Naive Bayes cannot classify the rest.

<p align="center">
  <img src="results/figures/01_overall_metrics.png" width="90%"><br>
  <img src="results/figures/07_per_class_f1_dl_vs_nb.png" width="90%">
</p>

More figures (confusion matrices, training curve, pose profiles, example explanations) are in
[`results/figures/`](results/figures/).

## Repository structure

```
har-project/
├── README.md                     ← you are here
├── requirements.txt              Python dependencies
├── run_all.sh                    runs the whole pipeline
├── train_cnn.py                  1. train + evaluate EfficientNetB0
├── extract_pose_features.py      2. MediaPipe pose → 151 features per image (cached)
├── train_naive_bayes.py          3. train + evaluate Naive Bayes, print explanations
├── compare_models.py             4. comparison table, charts, outputs/comparison.md
├── predict.py                    classify your own images with either model
├── src/
│   ├── config.py                 all hyper-parameters and paths in one place
│   ├── data.py                   dataset loading + stratified split
│   ├── cnn.py                    tf.data pipeline, MixUp, model, two-stage training
│   ├── pose_features.py          MediaPipe landmarks + feature engineering
│   ├── naive_bayes.py            NB pipeline + per-feature explanations
│   ├── metrics.py                metrics, saving / loading results
│   └── plots.py                  comparison charts
├── notebooks/
│   └── HAR_EfficientNetB0_vs_NaiveBayes.ipynb   original experiment, with outputs
├── results/
│   ├── metrics.md                per-class reports of the reported run
│   └── figures/                  charts from the reported run
├── tests/test_core.py            fast tests (no dataset or GPU needed)
├── data/README.md                how to download the dataset
└── models/                       downloaded / trained model files (git-ignored)
```

## How to run

### 1. Set up the environment

Python 3.10–3.12 is recommended (TensorFlow and MediaPipe publish wheels for these).

```bash
git clone https://github.com/<your-username>/har-project.git
cd har-project

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

A GPU is strongly recommended for `train_cnn.py`. On CPU the full CNN run takes hours; the other
steps run fine on CPU.

### 2. Download the dataset

Follow [`data/README.md`](data/README.md). In short:

```bash
kaggle datasets download -d meetnagadia/human-action-recognition-har-dataset -p data --unzip
```

### 3. Check that everything works (optional)

```bash
python -m pytest tests/            # 5 tests, no dataset or GPU needed
./run_all.sh --quick               # whole pipeline on 600 images, 1+1 CNN epochs (a few minutes)
```

### 4. Run the full pipeline

Either in one go:

```bash
./run_all.sh
```

or step by step:

```bash
python train_cnn.py                # ~16 min on GPU  → outputs/models/EfficientNetB0_HAR.keras
python extract_pose_features.py    # slowest step on CPU → outputs/features/pose_features.npz
python train_naive_bayes.py        # seconds         → outputs/models/naive_bayes.joblib
python compare_models.py           # → outputs/comparison.md and outputs/figures/
```

Every script accepts `--help`. Useful options:

| Option | Scripts | Meaning |
|---|---|---|
| `--data-dir PATH` | train_cnn, extract_pose_features | dataset folder (default `data/Human Action Recognition`) |
| `--output-dir PATH` | all | where outputs go (default `outputs/`) |
| `--quick` | train_cnn, extract_pose_features | small smoke-test run |
| `--sample-size N` | train_cnn, extract_pose_features | number of images to use (default 12,600) |
| `--warmup-epochs N`, `--finetune-epochs N` | train_cnn | CNN training length (default 3 + 15) |
| `--explain N` | train_naive_bayes | print explanations for N validation images |

### 5. Classify your own images

After training:

```bash
python predict.py my_photo.jpg                  # both models
python predict.py my_photo.jpg --model cnn
python predict.py my_photo.jpg --model nb       # includes a plain-language explanation
```

Example Naive Bayes output:

```
[Naive Bayes] my_photo.jpg
    cycling                100.0%
    dancing                  0.0%
Predicted "cycling" (100%) over "dancing" (0%)
  Evidence for "cycling":
    • L wrist height = 0.53  (typical cycling: 0.47, typical dancing: 0.41)
    • L hip angle = 102°  (typical cycling: 110°, typical dancing: 130°)
  ...
```

### 6. Use the notebook (optional)

`notebooks/HAR_EfficientNetB0_vs_NaiveBayes.ipynb` is the original experiment with all outputs
saved, so it can be read without running it. It was written for Kaggle: to rerun it elsewhere,
change `BASE_DIR` and `OUTPUT_DIR` in its configuration cell, then run `jupyter notebook`.
The scripts above reproduce the same pipeline.

## Method

**Data.** A stratified sample of 12,600 labelled images (the full labelled set, 840 per class),
split 80/20 into train and validation with seed 42.

**EfficientNetB0.** ImageNet-pretrained backbone, global average pooling, batch norm,
dropout 0.35 and a 15-way softmax. Images are letterboxed to 224×224 and augmented (flip,
rotation, zoom, translation, contrast); 20% of batches also get MixUp (α = 0.2). Training has two
stages: 3 epochs with the backbone frozen (AdamW, lr 5e-4), then 15 epochs fine-tuning the last 160
backbone layers (BatchNorm kept frozen, cosine-decayed lr from 5e-5) with early stopping. Loss is
cross-entropy with label smoothing 0.05; the checkpoint with the best validation accuracy is kept.
Mixed precision is used on GPU.

**Pose features.** MediaPipe's Pose Landmarker (full model) finds 33 body landmarks. From them
we compute 151 features:

- 8 joint angles: elbows, knees, hips, armpits
- 9 vertical positions: nose, shoulders, hips, knees, ankles, wrists
- 2 body ratios: arm span / torso and leg length / torso
- the 132 raw landmark values (x, y, z, visibility × 33)

**Naive Bayes.** Features are standardised and passed through a Yeo-Johnson power transform so
they are closer to Gaussian, then fed to Gaussian NB (`var_smoothing = 1e-6`). Because the model
is a sum of per-feature log-likelihoods, `src/naive_bayes.py` can show exactly which features
pushed a prediction towards one class rather than another.

## Limitations

- The two models are evaluated on slightly different validation sets: Naive Bayes only sees
  images where a pose was detected.
- Validation accuracy is used both for checkpoint selection and for reporting. The dataset's
  test split has no labels, so there is no separate held-out test set.
- Pose features ignore objects and scene, which limits any pose-only model on this dataset.
- The independence assumption of Naive Bayes is clearly violated (e.g. left and right knee
  heights are strongly correlated), which costs accuracy.
- Results come from a single run with one seed.

## Code sources and AI use

Not all code in this repository was written directly by the author. Sources by file:

| Files | Source |
|---|---|
| `notebooks/HAR_EfficientNetB0_vs_NaiveBayes.ipynb` | Experiment notebook by the author, **inspired by and partly adapted from** the Kaggle notebook [*EfficientNetB3 (Deep Learning) vs PGM Models*](https://www.kaggle.com/code/ramisamscproject/efficientnetb3-deep-learning-vs-pgm-models) by **ramisamscproject**, which compares EfficientNetB3 with probabilistic graphical models on the same HAR dataset and includes an interpretability demo ("Why PGMs Are Explainable"). The overall design of this project comes from that notebook: deep learning vs PGM comparison, pose features for the PGM side, and an interpretability demo. This project uses EfficientNetB0 instead of B3 and Gaussian Naive Bayes as the statistical model. *[Author: list here which cells you adapted from it, e.g. data pipeline, feature extraction, comparison charts, interpretability demo.]* The copy in this repo had small edits made with AI assistance: unused `pgmpy`/`hmmlearn` installs and an empty cell removed, one comment translated to English, and a configuration note added. |
| `src/*.py`, `train_cnn.py`, `extract_pose_features.py`, `train_naive_bayes.py`, `compare_models.py`, `predict.py` | **Generated with AI assistance** (Anthropic Claude, model Opus 5.5, December 2026). The AI restructured the notebook's code into modules and command-line scripts. The model architecture, hyper-parameters, feature engineering and Naive Bayes explanation method come from the notebook. The CLI wrappers, result saving/loading and `predict.py` are new code written by the AI. |
| `tests/test_core.py`, `run_all.sh` | **Generated with AI assistance** (Anthropic Claude, Opus 5.5). |
| `README.md`, `data/README.md`, `results/metrics.md`, `requirements.txt`, `.gitignore` | **Drafted with AI assistance** (Anthropic Claude, Opus 5.5). The numbers in `results/metrics.md` and the figures in `results/figures/` are copied from the notebook's saved outputs. |

Every AI-generated Python file starts with a comment saying so.

**Third-party code, models and data used (not written by the author):**

- **EfficientNetB0** architecture and ImageNet weights from `tf.keras.applications` (TensorFlow/Keras, Apache 2.0).
- **MediaPipe Pose Landmarker** (`pose_landmarker_full.task`) and the MediaPipe Tasks API from Google (Apache 2.0). It is downloaded at run time.
- **scikit-learn** (`GaussianNB`, `StandardScaler`, `PowerTransformer`, metrics), **NumPy, pandas, OpenCV, Matplotlib, seaborn**: open-source libraries, used through their public APIs.
- The **MixUp** augmentation follows Zhang et al. (2018), and EfficientNet follows Tan & Le (2019) (see References).
- **Dataset:** Human Action Recognition (HAR) Dataset by Meet Nagadia on Kaggle (see `data/README.md`).
- **Inspiration / adapted work:** Kaggle notebook *EfficientNetB3 (Deep Learning) vs PGM Models* by ramisamscproject, https://www.kaggle.com/code/ramisamscproject/efficientnetb3-deep-learning-vs-pgm-models

## References

- ramisamscproject. *EfficientNetB3 (Deep Learning) vs PGM Models*, Kaggle notebook.
  https://www.kaggle.com/code/ramisamscproject/efficientnetb3-deep-learning-vs-pgm-models
- Dataset: Nagadia, M. *Human Action Recognition (HAR) Dataset*, Kaggle.
  https://www.kaggle.com/datasets/meetnagadia/human-action-recognition-har-dataset
- Tan, M. and Le, Q. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural
  Networks.* ICML.
- Bazarevsky, V. et al. (2020). *BlazePose: On-device Real-time Body Pose Tracking.*
  (MediaPipe Pose)
- Zhang, H. et al. (2018). *mixup: Beyond Empirical Risk Minimization.* ICLR.
