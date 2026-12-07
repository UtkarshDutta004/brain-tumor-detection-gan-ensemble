# Brain Tumor Detection with GAN and Ensemble Learning

## Project Overview

A deep learning framework for brain tumor detection from MRI images using CNN + GAN augmentation + Ensemble Learning. The project includes MRI preprocessing, a custom CNN combined with MobileNetV2 transfer learning, class-specific GAN sample generation, model voting, and evaluation helpers.

> **Important:** This is an educational portfolio project, not a medical device. It is not validated for clinical use and must not be used to diagnose or guide treatment.

## Tech Stack

- Python
- TensorFlow/Keras
- OpenCV
- NumPy
- Matplotlib
- scikit-learn

## Results

Accuracy: `[INSERT ACCURACY]%`

Add your measured validation/test metrics and dataset split details here. Do not report placeholder values as real results.

## Screenshots

![Confusion Matrix](reports/figures/confusion_matrix.png)

![GAN Samples](reports/figures/gan_samples.png)

![Prediction Example](reports/figures/prediction_example.png)

## How to Run

1. Install Python 3.10 or 3.11 and create/activate a virtual environment.
2. Install project dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

3. Download the dataset from the [Kaggle Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset).
4. Extract it under `data/raw/`. The loader uses the dataset's `Training/` directory when available; otherwise, it expects class folders directly in `data/raw/`:

   ```text
   data/raw/
   └── Training/
       ├── glioma/
       ├── meningioma/
       ├── notumor/
       └── pituitary/
   ```

   Folder names may differ according to the dataset version. Keep one folder per class. Raw images are excluded from Git by `.gitignore`.
5. (Optional) Generate synthetic images for classes with fewer images than the largest class:

   ```bash
   python -m src.train_gan --epochs 100 --samples-to-generate 100
   ```

   Generated samples are saved under `data/synthetic/<class_name>/`. GAN training can take substantial time and compute.
6. From the project root, train the classifier (ImageNet weights may be downloaded the first time):

   ```bash
   python -m src.train_cnn --epochs 30 --batch-size 32
   ```

   The classifier automatically adds available synthetic images to the training split only; validation remains real images. The best checkpoint is saved to `models/best_cnn.weights.h5`.
7. Use `src.evaluate.evaluate_model` or `src.evaluate.evaluate_predictions` with a held-out dataset to calculate accuracy, macro F1-score, and a confusion matrix. The plot is saved to `reports/figures/confusion_matrix.png`.

The training script makes a stratified train/validation split from the `Training/` images. For final portfolio results, evaluate once on the dataset's separate `Testing/` split and document the procedure and metrics here.

## Dataset

The project is designed for the [Kaggle Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset). Review and follow the dataset's license and terms before redistributing any images.

## Project Structure

```text
brain-tumor-detection-gan-ensemble/
├── data/
│   ├── raw/
│   ├── processed/
│   └── synthetic/
├── models/
├── reports/
│   └── figures/
├── src/
│   ├── cnn_model.py
│   ├── data_loader.py
│   ├── ensemble.py
│   ├── evaluate.py
│   ├── gan_model.py
│   ├── train_cnn.py
│   └── train_gan.py
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```
