# Age, Gender, and Ethnicity Detection (UTKFace)

A multi-task deep learning project built with TensorFlow/Keras and `MobileNetV2` transfer learning to simultaneously predict **age**, **gender**, and **ethnicity** from face images using the [UTKFace](https://susanqq.github.io/UTKFace/) dataset.

---

## Features

- **RGB `(128, 128, 3)` Pipeline:** Preserves skin tone, hair, and facial aging cues while storing features in `uint8` and streaming `float32` batches via `tf.data.Dataset` to keep memory usage low.
- **ImageNet-Pretrained `MobileNetV2` Backbone:** Uses two-stage transfer learning:
  - **Stage 1 (Head Warmup):** 5 epochs with a frozen backbone (`Adam`, `lr=1e-3`).
  - **Stage 2 (Fine-Tuning):** Up to 25 epochs unfreezing `MobileNetV2` layers from index `80` onward (with `BatchNormalization` kept frozen, `Adam`, `lr=1e-4`), plus `ReduceLROnPlateau`, `EarlyStopping`, and `ModelCheckpoint`.
- **Balanced Multi-Task Loss Weighting:**
  - `gender_out`: Binary cross-entropy (`loss_weight=1.5`)
  - `age_out`: Mean Absolute Error (`loss_weight=0.1` so age scale does not dominate classification gradients)
  - `ethnicity_out`: Categorical cross-entropy with `label_smoothing=0.05` (`loss_weight=1.5`)
- **In-Model Data Augmentation:** Horizontal flip, rotation (`0.08`), zoom (`0.1`), contrast (`0.15`), and brightness (`0.15`), followed by `Rescaling(1.0 / 127.5, offset=-1.0)`.
- **Comprehensive Evaluation:** Plots Stage 1 + Stage 2 training curves, validation Gender accuracy, Age MAE, Ethnicity accuracy, per-class classification report, and Ethnicity confusion matrix.
- **Tilt-Aware Custom Image Inference (`predict_on_image`):** Scans across head-tilt angles (`0°`, `±15°`, `±25°`) using OpenCV Haar cascades (`haarcascade_frontalface_default.xml`, `haarcascade_frontalface_alt2.xml`), adds **30% crop padding** (`pad_ratio=0.30`) to match UTKFace framing, and falls back to a center square crop if no face is detected.

---

## Dataset

The model trains on the **UTKFace** dataset (`jangedoo/utkface-new` on Kaggle), where each filename encodes ground-truth labels:

```text
[age]_[gender]_[ethnicity]_[date&time].jpg.chip.jpg
```

| Attribute | Values / Mapping |
| :--- | :--- |
| **Age** | Integer (`0`–`120`) |
| **Gender** | `0`: Male, `1`: Female |
| **Ethnicity** | `0`: White, `1`: Black, `2`: Asian, `3`: Indian, `4`: Others |

The notebook trains on **23,705** valid images (`18,964` train / `4,741` validation, stratified by ethnicity, `random_state=42`).

---

## Results (Validation Set — 4,741 Images)

Evaluated after Stage 1 (5 epochs) + Stage 2 fine-tuning (25 epochs, TensorFlow `2.21.0` on GPU):

| Task | Metric | Score |
| :--- | :--- | :--- |
| **Gender** | Accuracy | **92.62%** |
| **Age** | Mean Absolute Error (MAE) | **5.37 years** |
| **Ethnicity (5 classes)** | Accuracy | **83.44%** |

### Ethnicity Classification Report

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| White | 0.85 | 0.93 | 0.88 | 2,016 |
| Black | 0.86 | 0.90 | 0.88 | 905 |
| Asian | 0.92 | 0.81 | 0.86 | 687 |
| Indian | 0.79 | 0.79 | 0.79 | 795 |
| Others | 0.45 | 0.23 | 0.31 | 338 |
| **Weighted Avg / Accuracy** | **0.82** | **0.83** | **0.82** | **4,741** |

Running **Sections 8–9** in the notebook also renders the Stage 1 + Stage 2 training/validation curves, confusion matrix heatmap, and sample predictions.

---

## Project Structure

```text
.
├── complete_age_gender_ethnicity.ipynb   # End-to-end training, evaluation & inference notebook
├── requirements.txt                      # Python dependencies
├── .gitignore                            # Ignores datasets, model checkpoints, and secrets
├── LICENSE                               # MIT License
└── README.md
```

---

## Getting Started

### Option 1: Run Locally

1. **Clone the repository**
   ```bash
   git clone https://github.com/AmulyaG21/Deep-Learning-project.git
   cd Deep-Learning-project
   ```

2. **Create a virtual environment and install dependencies**
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate

   pip install -r requirements.txt
   ```
   *(Optional)* To render the model architecture diagram via `plot_model`, install [Graphviz](https://graphviz.org/download/) on your system in addition to `pydot`.

3. **Add the UTKFace dataset**
   Download `jangedoo/utkface-new` from Kaggle and extract it so images are located at one of:
   - `./utkface_dataset/UTKFace`
   - `./UTKFace`
   - `./data/UTKFace`

4. **Run the notebook**
   ```bash
   jupyter notebook complete_age_gender_ethnicity.ipynb
   ```
   The best checkpoint is saved automatically to `models/age_gender_ethnicity_best.keras`.

### Option 2: Run in Google Colab

1. Upload `complete_age_gender_ethnicity.ipynb` to Google Colab (or open it directly from your GitHub repository) and select a **GPU runtime** (`Runtime` → `Change runtime type` → `T4 GPU`).
2. In **Section 2**, either:
   - Uncomment **Option A** to download the dataset directly from Kaggle using your `kaggle.json` API token, **or**
   - Keep **Option B** to mount Google Drive with the dataset at `/content/drive/MyDrive/utkface_dataset/UTKFace`.
3. Run all cells sequentially.

---

## Inference on Custom Photos

After training (or loading a saved checkpoint with `tf.keras.models.load_model('models/age_gender_ethnicity_best.keras')`), run predictions on any image:

```python
predict_on_image('path/to/photo.jpg')
```

Or pass an explicitly loaded model:

```python
loaded_model = load_model('models/age_gender_ethnicity_best.keras')
predict_on_image('path/to/photo.jpg', trained_model=loaded_model)
```

---

## Evaluation Outputs

Running **Sections 8–9** of the notebook generates:
- Combined Stage 1 & Stage 2 training/validation curves (Gender accuracy/loss, Age MAE/loss, Ethnicity accuracy/loss)
- Validation **Gender Accuracy**, **Age MAE (years)**, and **Ethnicity Accuracy**
- Per-class **Classification Report** and **Confusion Matrix** for the 5 ethnicity classes
- Visual sample predictions comparing ground truth vs. model output

---

## License

This project is licensed under the [MIT License](LICENSE).
