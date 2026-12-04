# Dataset

This project uses the **Human Action Recognition (HAR) Dataset** from Kaggle
(`meetnagadia/human-action-recognition-har-dataset`): about 12,600 labelled RGB images
across 15 activity classes.

The images are not stored in this repository. Download them with one of these options.

**Option A: Kaggle CLI** (needs a Kaggle API token in `~/.kaggle/kaggle.json`)

```bash
pip install kaggle
kaggle datasets download -d meetnagadia/human-action-recognition-har-dataset -p data --unzip
```

**Option B: browser.** Download the zip from
https://www.kaggle.com/datasets/meetnagadia/human-action-recognition-har-dataset
and unzip it into this `data/` folder.

Either way you should end up with:

```
data/
└── Human Action Recognition/
    ├── Training_set.csv      # columns: filename, label
    ├── Testing_set.csv       # unlabelled, not used
    ├── train/                # Image_1.jpg, Image_2.jpg, ...
    └── test/
```

If you keep the dataset somewhere else, pass `--data-dir "path/to/Human Action Recognition"`
to `train_cnn.py` and `extract_pose_features.py`.

**Classes (15):** calling, clapping, cycling, dancing, drinking, eating, fighting, hugging,
laughing, listening_to_music, running, sitting, sleeping, texting, using_laptop.
