# Kidney CT Image Classification and Segmentation

CLS-411 Artificial Intelligence, BSE-5C, Bahria University Karachi Campus

A classifier labels a kidney CT image as **Normal** or **Stone**. For Stone, a U-Net marks the stone.
Cyst and Tumor are not included in this version. For education and research only; this is not a medical diagnosis.

## How to run

**Google Colab:** open `Kidney_Stone_Detection.ipynb`, choose a GPU runtime, select *Run all*, and upload `kidney_stone_project.zip` when asked.

**Gradio app on a computer (Python 3.10 or newer):**

    pip install -r requirements.txt
    python app.py

Then open the address that is printed.

## Contents

| Path | What it is |
|---|---|
| `Kidney_Stone_Detection.ipynb` | Notebook: data checks, preprocessing, training code, results, graphs, visual comparison, app |
| `models/stone_classifier.keras` | Trained classifier (DenseNet121), 512 x 512 input |
| `models/stone_segmenter.keras` | Trained U-Net (EfficientNetV2-B0 encoder), 1024 x 1024 input |
| `models/config.json` | Input sizes and thresholds |
| `app.py`, `stonesense/` | Gradio application |
| `ksd/` | Image preparation, models, training, prediction and evaluation code |
| `tools/build_dataset.py` | How the images were split |
| `data/train`, `data/val`, `data/test` | Images and masks (0 = background, 1 = stone; they look black in an image viewer) |
| `data/splits.csv` | Each image with its mask, class (`label`: 0 Normal, 1 Stone), split and patient group |
| `data/annotations/` | Stone outlines as polygons, one JSON file per Stone image |
| `data/duplicates_removed.csv` | Repeated images left out before annotation |
| `reports/` | Training history and test results |

## Data source

CT Kidney Dataset: Normal-Cyst-Tumor and Stone, Islam et al., [Kaggle](https://www.kaggle.com/datasets/nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone).
