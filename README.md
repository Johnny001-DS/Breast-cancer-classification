# Breast Cancer Classification with Computer Vision

## Purpose

Build a computer vision workflow that classifies breast tumor histopathology images as benign or malignant. The project uses the BreaKHis breast cancer image dataset, performs image quality checks, filters the data for stronger magnification factors, trains multiple deep learning architectures, compares transfer learning models, and tests a stacked ensemble for improved classification performance.

This project is intended as a machine learning research and prototyping workflow, not as a standalone clinical diagnostic system.

## Problem Solved and Benefits

Early breast cancer detection can improve treatment outcomes, but microscopic image review requires expert pathologists and can be time-intensive. Computer vision can support faster screening workflows by learning visual patterns in histopathology images.

This project helps explore that problem by:

- Turning raw histopathology images into TensorFlow datasets.
- Detecting and removing duplicate or suspicious image records.
- Handling class imbalance with evaluation metrics beyond accuracy.
- Comparing a custom CNN against ImageNet-based transfer learning models.
- Evaluating models with ROC-AUC, accuracy, loss, and confusion matrices.
- Testing whether stacked model predictions can improve discrimination.
- Saving trained models for future deployment experiments.

## What I Built

- Image classification notebook: `detecting-breast-cancer-with-computer-vision.ipynb`
- Data exploration: Introduced breast cancer prevalence context and reviewed the BreaKHis dataset structure.
- Fold-based split selection: Used the provided `Folds.csv` file and selected fold 2 for the study.
- Magnification filtering: Kept images with magnification factor `>= 200X`, following prior research cited in the notebook.
- Image validation: Used CleanVision `Imagelab` to detect duplicate images and removed duplicate records.
- TensorFlow data pipeline: Loaded PNG files, decoded images, resized them to 224 x 224, batched, cached, shuffled, and prefetched data.
- Data augmentation: Applied brightness shifts, horizontal/vertical flips, and rotations.
- Custom CNN: Built a lightweight convolutional neural network from scratch.
- Transfer learning: Compared MobileNetV3Large, EfficientNetV2B1, VGG16, and ResNet50V2 backbones.
- Model evaluation: Used ROC-AUC, accuracy, loss, ROC curves, precision-recall curves, and confusion matrices.
- Stacking ensemble: Used `LogisticRegressionCV` on model prediction outputs to test ensemble performance.
- Model export: Saved trained Keras models as `.h5` files for future serving experiments.

## Project Architecture

```mermaid
flowchart LR
    A["BreaKHis Images + Folds.csv"] --> B["Fold Selection"]
    B --> C["Magnification Filter >= 200X"]
    C --> D["CleanVision Duplicate Detection"]
    D --> E["Train / Validation / Test Split"]
    E --> F["TensorFlow Image Loading"]
    F --> G["Resize to 224 x 224"]
    G --> H["Cache, Shuffle, Prefetch"]
    H --> I["Data Augmentation"]
    I --> J["Custom CNN"]
    I --> K["Transfer Learning Models"]
    J --> L["Model Evaluation"]
    K --> L
    L --> M["Stacking Ensemble"]
    L --> N["Saved Keras Models"]
    M --> O["Model Comparison and Findings"]
```

## Dataset

The notebook uses the Breast Cancer Histopathological Database, commonly known as BreaKHis.

Dataset summary from the notebook:

| Magnification | Benign | Malignant | Total |
| --- | ---: | ---: | ---: |
| 40X | 652 | 1370 | 1995 |
| 100X | 644 | 1437 | 2081 |
| 200X | 623 | 1390 | 2013 |
| 400X | 588 | 1232 | 1820 |
| Total | 2480 | 5429 | 7909 |

The data includes tumor tissue microscopy images from 82 patients.

Classes:

- Benign:
  - Adenosis
  - Fibroadenoma
  - Phyllodes tumor
  - Tubular adenoma
- Malignant:
  - Ductal carcinoma
  - Lobular carcinoma
  - Mucinous carcinoma
  - Papillary carcinoma

The notebook reads from Kaggle-style paths:

```text
/kaggle/input/breakhis/Folds.csv
/kaggle/input/breakhis/BreaKHis_v1/
```

## Methodology

### 1. Exploratory Data Analysis

The notebook starts with breast cancer prevalence context, then inspects the dataset structure and the official fold strategy. The provided folds are important because they are designed so training and test images come from different individuals, reducing leakage across patient-level image groups.

Fold 2 is selected because the notebook identifies it as having the highest proportion of training images.

### 2. Magnification Filtering

The notebook filters the selected fold to keep only images with magnification factor `>= 200X`.

Why this was done:

- The notebook cites previous work suggesting that magnifications of at least 200X produce stronger deep learning performance.
- Higher magnification can expose more useful cellular detail for distinguishing benign and malignant tissue.

### 3. Image Validation

The notebook uses CleanVision `Imagelab` to inspect image quality issues.

Key finding:

- About 256 duplicate images, roughly 3.16%, were detected.

The notebook removes duplicate images before modeling. This matters because duplicate or near-duplicate images can inflate model performance and may introduce confusing label conflicts when duplicate-looking slides appear under different tumor types.

### 4. Target Distribution and Metric Choice

The notebook identifies a meaningful class imbalance: malignant images are more common than benign images.

It shows why accuracy alone is risky:

- A model that always predicts malignant would achieve about 65.94% accuracy.
- That same model would have an ROC-AUC of 50%, which is no better than random discrimination.

Because of this, the project uses:

- ROC-AUC
- Accuracy
- Loss
- Confusion matrices
- Precision-recall curves

This is especially important for a medical classification task because false negatives can represent missed cancer cases, while false positives can create unnecessary concern and follow-up testing.

### 5. Image Preprocessing

Images are converted into TensorFlow datasets.

The image pipeline:

1. Read PNG file paths.
2. Decode images into 3-channel tensors.
3. Resize each image with padding to `224 x 224`.
4. Split training data into training and validation sets.
5. Shuffle the test set.
6. Batch images with batch size `28`.
7. Cache and prefetch datasets for training efficiency.

Key settings:

| Setting | Value |
| --- | ---: |
| Image size | 224 x 224 |
| Batch size | 28 |
| Max epochs | 25 |
| Base learning rate | 0.001 |
| Random seed | 51432 |

### 6. Data Augmentation

The notebook applies data augmentation to make models more robust to image variation.

Augmentations used:

- Random brightness
- Random horizontal and vertical flips
- Random rotations

These augmentations are useful because tissue orientation, slide positioning, and lighting can vary in microscopy images.

### 7. Model Training

All neural network models use:

- Adam optimizer
- Binary cross-entropy loss
- ROC-AUC and binary accuracy metrics
- Early stopping with restored best weights
- ReduceLROnPlateau learning rate scheduling

Models trained:

- Custom CNN
- MobileNetV3Large transfer learning model
- EfficientNetV2B1 transfer learning model
- VGG16 transfer learning model
- ResNet50V2 transfer learning model

The pretrained models use ImageNet weights, remove the original classification head, freeze the pretrained convolutional base, and add dense classification layers for benign vs malignant prediction.

## Model Architecture Summary

### Custom CNN

The custom model includes:

- Input layer for `224 x 224 x 3` images.
- Augmentation layers.
- Rescaling and batch normalization.
- Three convolutional blocks with 32, 64, and 128 filters.
- Global average pooling.
- Dropout.
- Dense layers with 256 and 32 units.
- Sigmoid output for binary classification.

### Transfer Learning Models

The transfer learning models follow the same high-level pattern:

1. Input image.
2. Data augmentation.
3. Model-specific preprocessing when required.
4. Frozen pretrained convolutional base.
5. Dropout and dense layers.
6. Sigmoid output.

Backbones tested:

- MobileNetV3Large
- EfficientNetV2B1
- VGG16
- ResNet50V2

## Results

The notebook concludes:

- EfficientNetB1 achieved the lowest test loss: `0.386096`.
- EfficientNetB1 achieved the highest individual-model ROC-AUC: `0.876673`.
- The custom CNN achieved the highest individual-model accuracy: `0.854656`.
- The stacked ensemble significantly improved test ROC-AUC, though EfficientNetB1 still had the lowest loss.

Model-specific qualitative findings from the notebook:

| Model | Notebook Finding |
| --- | --- |
| Custom CNN | Strong lightweight model with relatively few false positives and false negatives. |
| MobileNetV3 | Many false positives, creating more false alarms. |
| EfficientNetB1 | Best individual ROC-AUC and lowest loss, but false positives remained a concern. |
| VGG16 | Higher false negatives, which is risky for cancer screening. |
| ResNet50V2 | Even more false negatives, making it less suitable for this task. |
| Stacking Ensemble | Improved ROC-AUC over individual models, but not the best loss. |

Confusion matrix notes captured in the notebook:

- Custom CNN: 86 false positives and 81 false negatives.
- MobileNetV3: 190 false positives.
- EfficientNetB1: 120 false positives.
- VGG16: 107 false negatives.
- ResNet50V2: 140 false negatives.

## Model Export

The notebook saves the trained models as Keras `.h5` files:

```text
custom_cnn.h5
mobnetv3sm.h5
efficientnetv2B1.h5
vgg16.h5
resnet50v2.h5
```

These files are not currently committed in the repository, but the notebook includes the save commands for deployment or later experimentation.

## How to Run

1. Clone the repository.

```bash
git clone https://github.com/Johnny001-DS/Breast-cancer-classification.git
cd Breast-cancer-classification
```

2. Install dependencies.

```bash
pip install tensorflow pandas numpy matplotlib seaborn scikit-learn cleanvision pillow
```

3. Open the notebook.

```bash
jupyter notebook detecting-breast-cancer-with-computer-vision.ipynb
```

4. Make the BreaKHis dataset available at the Kaggle paths expected by the notebook, or update the notebook paths to match your local dataset location.

## Key Takeaways

- Accuracy is not enough for this problem because the dataset is imbalanced.
- ROC-AUC and confusion matrices are more informative for evaluating benign vs malignant discrimination.
- Duplicate image detection is important before training medical image models.
- EfficientNetB1 gave the best individual-model discrimination in this notebook.
- False negatives deserve special attention because they represent malignant cases predicted as benign.
- A stacked ensemble can improve ROC-AUC by combining complementary model predictions.

## Future Improvements

- Add a clean Python training script outside the notebook.
- Save model metrics to a structured file such as `metrics.json`.
- Add patient-level cross-validation across all folds rather than training only on fold 2.
- Fine-tune the top layers of the pretrained backbones after initial frozen-base training.
- Tune classification thresholds based on the desired sensitivity/specificity tradeoff.
- Add Grad-CAM or another explainability method for visual model interpretation.
- Build a FastAPI or Streamlit prototype for model inference.
- Add clear medical disclaimers and human-in-the-loop review if used in a demo application.
