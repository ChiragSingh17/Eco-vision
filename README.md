# EcoVision AI

**Intelligent Waste Classification and Recycling Recommendation System**

EcoVision AI is a computer-vision and generative-AI portfolio project. A user
uploads a photo or captures a webcam frame, a trained ResNet18 classifier
predicts one of six waste categories, and optional AI assistants explain the
image and retrieve recycling guidance from a curated knowledge base.

> **Project status: Stages 1–9 complete.** The dashboard runs with
> `streamlit run app/app.py`. The held-out test accuracy is **88.89%** and
> macro F1 is **88.29%**. The reusable predictor returns top-3 classes and a
> low-confidence warning. Qwen Vision and the language model are optional; the
> app and RAG assistant remain usable without a token. Cloud deployment files
> and an optional checkpoint downloader are included. All numbers below are
> measured, not estimated.

---

## 1. Why this project exists

Waste sorting is a real environmental problem, but local rules are not
identical everywhere. EcoVision AI demonstrates a complete, honest pipeline:

- traditional machine learning as a baseline;
- deep learning with transfer learning as the main classifier;
- OpenCV for image handling and webcam capture;
- a vision-language model for supplementary image understanding;
- retrieval-augmented generation (RAG) for recycling guidance;
- a professional Streamlit dashboard with analytics.

The trained classifier is the authoritative prediction. The Qwen vision model
is supplementary. The RAG assistant cites the local knowledge base and must not
invent local regulations.

---

## 2. System architecture

```mermaid
flowchart TD
    U[User] --> UI[Streamlit application]
    UI --> UP[Upload image]
    UI --> CAM[Webcam frame]
    UP --> PRE[OpenCV / Pillow preprocessing]
    CAM --> PRE
    PRE --> CLS[PyTorch ResNet18 classifier]
    CLS --> TOP3[Top-3 predictions and confidence]
    PRE --> QWEN[Qwen Vision via Hugging Face]
    QWEN --> EXPL[Supplementary description]
    TOP3 --> UI
    EXPL --> UI
    UI --> RAG[LangChain recycling assistant]
    KB[(Recycling knowledge base)] --> RAG
    RAG --> UI
    TOP3 --> HIST[(Classification history CSV)]
    HIST --> DASH[Analytics dashboard]
    DASH --> UI
    CLS --> METRICS[Evaluation: accuracy, precision, recall, F1, confusion matrix]
    METRICS --> UI
```

### Layer responsibilities

| Layer | Responsibility |
| --- | --- |
| Presentation | Streamlit pages, navigation, theme, charts, warnings |
| Application services | Prediction, Qwen explanation, RAG chat, analytics |
| Machine learning | Feature baseline, ResNet18 training and evaluation |
| Computer vision | Image validation, RGB conversion, resize, normalization |
| Data | Raw images, reproducible train/val/test splits, history storage |
| External services | Hugging Face inference, optional local Qwen model, LLM |

### Classification data flow

1. The user uploads a JPG/JPEG/PNG or captures a webcam frame.
2. The image is opened safely, converted to RGB, resized to 256 x 256,
   centre-cropped to 224 x 224, and converted to a normalized PyTorch tensor.
3. ResNet18 produces six logits. Softmax turns them into probabilities.
4. The UI shows the best class, confidence, top three classes, and a warning
   when confidence is below the configured threshold.
5. Qwen may add a description. Any disagreement with the classifier is shown
   as a warning, not silently accepted.
6. The prediction is appended to local classification history.
7. The analytics page reads that history. The RAG assistant retrieves relevant
   recycling guidance before answering.

### Repository layout

```text
Eco Vision/                         <- project root on this machine
|
+-- data/
|   +-- raw/                        <- downloaded Kaggle dataset (not committed)
|   +-- processed/
|       +-- train/                  <- 70% split, generated in Stage 2
|       +-- val/                    <- 15% split, generated in Stage 2
|       +-- test/                   <- 15% split, generated in Stage 2
|       +-- baseline_features.npz   <- cached Stage 3 features (not committed)
|
+-- models/
|   +-- baseline_waste_classifier.joblib  <- Stage 3 baseline (not committed)
|   +-- baseline_feature_names.json       <- feature order metadata
|   +-- waste_classifier.pth        <- trained in Stage 4 (not committed)
|   +-- class_names.json            <- class order and preprocessing metadata
|
+-- src/
|   +-- __init__.py
|   +-- config.py                   <- shared paths, class order, thresholds
|   +-- preprocessing.py            <- Stage 5
|   +-- prepare_data.py             <- Stage 2
|   +-- dataset.py                  <- Stage 4
|   +-- feature_extraction.py       <- Stage 3
|   +-- train_baseline.py           <- Stage 3
|   +-- train.py                    <- Stage 4
|   +-- evaluate.py                 <- Stage 4
|   +-- predict.py                  <- Stage 5
|   +-- vision_assistant.py         <- Stage 6
|   +-- recycling_assistant.py      <- Stage 7
|   +-- analytics.py                <- Stage 8
|   +-- model_download.py           <- hosted deployment checkpoint helper
|
+-- app/
|   +-- app.py                      <- Stage 8
|   +-- components.py               <- Stage 8
|   +-- pages/
|       +-- home.py
|       +-- detection.py
|       +-- assistant.py
|       +-- analytics.py
|       +-- performance.py
|
+-- knowledge_base/
|   +-- recycling_guide.txt         <- Stage 7
|
+-- notebooks/
|   +-- exploratory_data_analysis.ipynb
|
+-- reports/
|   +-- dataset_distribution.png    <- generated in Stage 2
|   +-- dataset_summary.json        <- measured Stage 2 results
|   +-- split_manifest.csv          <- source/destination/hash for every image
|   +-- sample_images.png           <- one preview per class
|   +-- baseline_evaluation.json    <- measured Stage 3 metrics
|   +-- baseline_classification_report.csv
|   +-- baseline_confusion_matrix.png
|   +-- baseline_feature_importance.png
|   +-- training_history.json       <- measured Stage 4 epoch history
|   +-- training_curves.png         <- loss, accuracy, macro F1 curves
|   +-- confusion_matrix.png        <- Stage 4 validation/test matrices
|   +-- evaluation_report.json      <- measured Stage 4 metrics
|   +-- classification_report.csv   <- Stage 4 per-class metrics
|   +-- model_comparison.json       <- baseline vs ResNet18
|   +-- model_comparison.png        <- comparison bar chart
|   +-- webcam_snapshot_*.jpg       <- local webcam captures (ignored)
|
+-- scripts/
|   +-- check_environment.py        <- Stage 1 verification tool
|
+-- tests/                          <- tests added in Stage 9
+-- .env.example                    <- secret template (safe to commit)
+-- .gitignore
+-- .streamlit/
|   +-- config.toml                 <- safe local Streamlit defaults
+-- requirements.txt                <- cloud-friendly runtime dependencies
+-- requirements-dev.txt            <- notebook, Kaggle CLI, pytest
+-- requirements-optional.txt       <- TensorFlow comparison only
+-- README.md
```

The requested structure is kept, with a few practical additions: `src/config.py`
for shared constants, `scripts/check_environment.py` for environment
verification, and `src/model_download.py` for hosted deployments. They reduce
duplication and beginner mistakes.

---

## 3. Technology stack

| Area | Tools |
| --- | --- |
| Language | Python 3.11 |
| Data science | NumPy, Pandas, Scikit-learn |
| Deep learning | PyTorch, Torchvision |
| Optional comparison | TensorFlow/Keras |
| Computer vision | OpenCV, Pillow |
| Generative AI | Hugging Face Transformers, Qwen2.5-VL / Qwen3-VL |
| RAG | LangChain, Sentence Transformers, FAISS |
| Frontend | Streamlit, Matplotlib, Plotly |
| Development | Git, GitHub, VS Code, virtual environment |

PyTorch is the primary framework. TensorFlow is deliberately optional and is
not duplicated in the main application.

---

## 4. Prerequisites

Install these before creating the environment:

1. **Python 3.11.x** from <https://www.python.org/downloads/>. During setup,
   enable "Add python.exe to PATH".
2. **Git** from <https://git-scm.com/download/win>.
3. **VS Code** from <https://code.visualstudio.com/> with the Python extension.
4. **Kaggle account** for the dataset.
5. Optional: an NVIDIA GPU with a working CUDA driver. CPU training is slower
   but valid for this project.

Check Python launchers in PowerShell:

```powershell
py --list
py -3.11 --version
```

Expected: `Python 3.11.x`. The default `python` command may point to a different
version, so use `py -3.11` when creating the environment.

---

## 5. Windows and VS Code setup

Open PowerShell and run the following from the project root. Do not use `&&`
in Windows PowerShell 5.1; run the commands one at a time.

```powershell
cd "C:\Users\HP\OneDrive\Desktop\Eco Vision"

# Create an isolated Python 3.11 environment inside the project.
py -3.11 -m venv .venv

# Allow activation for this PowerShell session only.
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# Activate the environment. The prompt should start with "(.venv)".
.\.venv\Scripts\Activate.ps1

# Update the packaging tools.
python -m pip install --upgrade pip setuptools wheel

# Install runtime dependencies. This pins CPU-only PyTorch wheels, so hosted
# Linux builds do not pull large CUDA packages.
pip install -r requirements.txt

# Optional: notebook, Kaggle CLI, and pytest for local development.
pip install -r requirements-dev.txt
```

For an NVIDIA GPU, use the official selector at
<https://pytorch.org/get-started/locally/> to get the correct CUDA wheel. Replace
the two pinned `+cpu` torch lines before installing, or install CUDA PyTorch
first and omit those lines from your local environment. Do not guess a CUDA
version.

### VS Code

1. Open the **Eco Vision** folder in VS Code.
2. Press `Ctrl+Shift+P`.
3. Run **Python: Select Interpreter**.
4. Choose `.\\.venv\\Scripts\\python.exe`.
5. Open a new terminal; it should activate `.venv` automatically.
6. Verify:

```powershell
python --version
python scripts\check_environment.py
```

### Local configuration

```powershell
Copy-Item .env.example .env
```

Edit `.env` in VS Code. Add your Hugging Face token later, before Stage 6. The
`.env` file is ignored by Git and must never be committed.

### Initialize Git (when ready)

```powershell
git init
git add .
git commit -m "Stage 1: project setup and environment verification"
```

Only commit when you are ready. Do not commit `.env`, the dataset, or `.pth`
model files.

---

## 6. Dataset download and organization

Dataset:
<https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification>

The dataset is based on Garbage Classification / TrashNet and contains six
folders:

1. cardboard
2. glass
3. metal
4. paper
5. plastic
6. trash

The repository does **not** include the images. They are large and are ignored
by Git.

### Option A: Kaggle CLI (recommended)

1. Sign in to Kaggle.
2. Open **Account -> Settings -> API** and create a new token.
3. Download `kaggle.json`.
4. Place it at:

```text
C:\Users\<your-user>\.kaggle\kaggle.json
```

5. Download and extract the dataset:

```powershell
cd "C:\Users\HP\OneDrive\Desktop\Eco Vision"
kaggle datasets download -d asdasdasasdas/garbage-classification -p data\raw --unzip
```

The archive may extract into a nested folder such as:

```text
data/raw/Garbage classification/Garbage classification/
+-- cardboard/
+-- glass/
+-- metal/
+-- paper/
+-- plastic/
+-- trash/
```

Do not rename folders manually yet. The Stage 2 preparation script will find
the class folders recursively and create the processed splits.

### Option B: Manual download

1. Open the Kaggle dataset page.
2. Download the ZIP.
3. Extract it inside `data\raw\`.
4. Keep the six class folders intact.

### Verify the raw layout

```powershell
python scripts\check_environment.py
```

The dataset section should show all six classes and image counts. A missing
class is a warning. **Do not start Stage 2 or training until all six folders
are present.**

### Split policy for Stage 2

- 70% training, 15% validation, 15% testing.
- Split each class separately so every split contains all six classes.
- Use a fixed random seed (`42` in `src/config.py`).
- Copy files into `data/processed/` so the raw data is never modified.
- Apply augmentation to training data only.
- Detect unreadable/corrupted images before splitting.
- Report class imbalance and consider class weights in the loss.

### Dataset limitations

TrashNet-style images are usually single objects on clean backgrounds. Real
waste is often overlapping, dirty, crushed, or photographed in poor light. The
dataset is relatively small and imbalanced. A good test score here does not
guarantee good performance in a real bin or on a different camera. Local
recycling rules also vary by country and municipality.

---

## 7. Stage 1 verification

Run these commands after installing dependencies:

```powershell
python -m compileall src scripts
python scripts\check_environment.py
```

Expected successful result:

```text
[OK] Python 3.11.x
[OK] Project folders...
[OK] Required packages...
[SUCCESS] The Python environment is ready for Stage 2.
```

If the dataset has not been downloaded, the script still exits successfully
but prints `[NEXT] Download the dataset before training any model.`

### Troubleshooting

| Problem | Solution |
| --- | --- |
| `Activate.ps1 cannot be loaded` | Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in the same terminal, then activate again. |
| `py -3.11` is not found | Install Python 3.11 and enable the Python launcher, or use the full path to `python.exe`. |
| `python` is 3.13 | The environment was created with the wrong interpreter. Delete `.venv`, then run `py -3.11 -m venv .venv` again. |
| PyTorch install is slow | It is a large download. Use a stable connection. CPU wheels are smaller than CUDA wheels. |
| `kaggle` command not found | Activate `.venv` and run `pip install -r requirements-dev.txt` again. |
| Kaggle returns 401/403 | Recreate `kaggle.json`; verify it is in `C:\Users\<you>\.kaggle\`. |
| Dataset folders are nested | This is expected. Stage 2 searches recursively. |
| OneDrive locks or syncs files | Pause OneDrive while copying datasets or training. The project path is inside OneDrive. |
| `&&` fails in PowerShell | Use separate lines or `;` as documented above. |

---

## 8. Stage 2: dataset preparation and EDA

Run the preparation pipeline from the project root:

```powershell
python -m src.prepare_data --overwrite
```

Then open and run the notebook in VS Code or Jupyter:

```powershell
jupyter lab
```

```text
notebooks/exploratory_data_analysis.ipynb
```

To execute the notebook without opening the browser:

```powershell
jupyter nbconvert --to notebook --execute --inplace `
  --ExecutePreprocessor.kernel_name=ecovision `
  notebooks\exploratory_data_analysis.ipynb
```

### What the pipeline does

- Recursively finds all six class folders below `data/raw`.
- Opens every image with Pillow and verifies that pixel data can be decoded.
- Computes a SHA-256 hash for every valid image.
- Detects exact duplicate groups.
- Excludes duplicate groups whose labels conflict across classes.
- Keeps same-class duplicate groups inside one split.
- Creates stratified 70/15/15 splits with seed `42`.
- Copies images into `data/processed/` without modifying `data/raw/`.
- Saves a manifest and measured reports.

### Measured Stage 2 results

| Class | Raw | Used | Train | Val | Test |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cardboard | 403 | 403 | 282 | 60 | 61 |
| Glass | 501 | 498 | 349 | 75 | 74 |
| Metal | 410 | 409 | 286 | 61 | 62 |
| Paper | 594 | 594 | 416 | 89 | 89 |
| Plastic | 482 | 480 | 336 | 72 | 72 |
| Trash | 137 | 137 | 96 | 21 | 20 |
| **Total** | **2527** | **2521** | **1765** | **378** | **378** |

Measured split percentages: **70.01% train, 14.99% validation, 14.99% test**.

Data-quality findings:

- 0 corrupted or unreadable images.
- All images are 512 x 384 RGB JPEG files.
- 3 exact duplicate groups contain 6 images with conflicting labels:
  glass/metal and glass/plastic. They are excluded because the correct label
  is ambiguous.
- Class imbalance is **4.34:1** (paper: 594, trash: 137).
- Training class weights are saved in `reports/dataset_summary.json`.
- No image hash appears in more than one split.
- The test split will remain untouched until final evaluation.

### Stage 2 outputs

```text
data/processed/train/      1765 images
data/processed/val/         378 images
data/processed/test/        378 images
reports/dataset_summary.json
reports/split_manifest.csv
reports/dataset_distribution.png
reports/sample_images.png
notebooks/exploratory_data_analysis.ipynb
```

Re-running `python -m src.prepare_data --overwrite` with the same seed rebuilds
the same split. Stage 2 does not train a model.

---

## 9. Stage 3: Scikit-learn baseline

Train and evaluate the traditional machine-learning baseline:

```powershell
python -m src.train_baseline
```

Optional feature-cache controls:

```powershell
python -m src.train_baseline --reuse-features
python -m src.train_baseline --force-features
```

### Handcrafted feature set

The baseline receives **146 explainable features** per image:

| Feature group | Count | What it measures |
| --- | ---: | --- |
| HSV colour histograms | 96 | Which hues, saturations, and brightness levels are common |
| BGR and HSV colour moments | 12 | Mean and standard deviation per channel |
| Grayscale histogram | 32 | Overall light/dark distribution |
| Sobel edge statistics | 3 | Edge strength, variation, and strong-edge level |
| Laplacian variance | 1 | Fine texture and roughness |
| Canny edge density | 1 | Fraction of pixels that are edges |
| Grayscale entropy | 1 | Histogram complexity |

All images are resized to 256 x 256 for feature extraction. The feature order is
saved in `models/baseline_feature_names.json` so inference cannot silently use a
different layout.

### Baseline model

```text
RandomForestClassifier
n_estimators=400
max_depth=20
min_samples_leaf=2
max_features="sqrt"
class_weight="balanced_subsample"
random_state=42
```

The model is trained on the training split only. Validation is used for sanity
checking. Test metrics are reported once and are not used for hyperparameter
tuning.

### Measured baseline metrics

| Split | Accuracy | Macro F1 | Weighted F1 | Balanced accuracy |
| --- | ---: | ---: | ---: | ---: |
| Train | 0.9994 | 0.9995 | 0.9994 | 0.9996 |
| Validation | 0.7857 | 0.7689 | 0.7842 | 0.7502 |
| Test | 0.8307 | 0.8206 | 0.8296 | 0.8015 |

Test per-class results:

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| Cardboard | 0.89 | 0.77 | 0.82 | 61 |
| Glass | 0.75 | 0.82 | 0.79 | 74 |
| Metal | 0.93 | 0.81 | 0.86 | 62 |
| Paper | 0.81 | 0.97 | 0.88 | 89 |
| Plastic | 0.81 | 0.79 | 0.80 | 72 |
| Trash | 0.93 | 0.65 | 0.76 | 20 |

The very high training score shows that a Random Forest can memorize
handcrafted features. The validation and test scores are the meaningful
generalisation measures.

The most important features are HSV colour statistics, especially hue and
saturation histograms, followed by colour moments and Sobel texture variation.

### Why this baseline is limited

- Colour histograms are sensitive to lighting, white balance, and background.
- Handcrafted features do not learn object parts or shapes the way a CNN does.
- Texture statistics struggle when materials look similar.
- TrashNet uses clean, single-object images, so real photos will be harder.
- The baseline's predicted probabilities are not calibrated.
- The ResNet18 comparison is now measured in Stage 4; see
  `reports/model_comparison.json`.

### Stage 3 outputs

```text
models/baseline_waste_classifier.joblib
models/baseline_feature_names.json
data/processed/baseline_features.npz
reports/baseline_evaluation.json
reports/baseline_classification_report.csv
reports/baseline_confusion_matrix.png
reports/baseline_feature_importance.png
```

The model and feature cache are ignored by Git because they are generated
artifacts. The JSON metrics and PNG reports are small enough to commit.

---

## 10. Stage 4: PyTorch ResNet18

Train and evaluate the main deep-learning classifier:

```powershell
python -m src.train
python -m src.evaluate
```

### Training design

| Setting | Value |
| --- | --- |
| Architecture | ResNet18 with ImageNet-pretrained weights |
| Input | 224 x 224 RGB, ImageNet normalization |
| Batch size | 64 |
| Phase 1 | Backbone frozen, 2 epochs, classifier learning rate 1e-3 |
| Phase 2 | `layer4` and classifier trainable, 5 completed epochs, learning rates 1e-4 / 5e-4 |
| Optimizer | AdamW with weight decay 1e-4 |
| Scheduler | Cosine annealing |
| Loss | Class-weighted cross-entropy with label smoothing 0.05 |
| Augmentation | RandomResizedCrop, horizontal flip, rotation, colour jitter |
| Model selection | Best validation macro F1 |
| Early stopping | Patience 3 configured |
| Test policy | Evaluated once after model selection |

The CPU-only run completed 7 of the 8 configured epochs: 2 frozen epochs and
5 fine-tuning epochs. The best validation checkpoint was **epoch 7** with
validation macro F1 **0.8730**. The CPU time budget was reached before the final
configured epoch, so the best checkpoint was retained. The test split was not
used to choose the checkpoint.

### Measured ResNet18 metrics

| Split | Loss | Accuracy | Macro F1 | Weighted F1 | Balanced accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation | 0.4070 | 0.8836 | 0.8730 | 0.8843 | 0.8801 |
| Test | 0.3665 | 0.8889 | 0.8829 | 0.8893 | 0.8945 |

Test per-class results:

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| Cardboard | 0.93 | 0.87 | 0.90 | 61 |
| Glass | 0.86 | 0.89 | 0.87 | 74 |
| Metal | 0.90 | 0.85 | 0.88 | 62 |
| Paper | 0.93 | 0.90 | 0.91 | 89 |
| Plastic | 0.88 | 0.90 | 0.89 | 72 |
| Trash | 0.76 | 0.95 | 0.84 | 20 |

### Baseline comparison on the same test split

| Model | Accuracy | Macro F1 | Weighted F1 | Balanced accuracy |
| --- | ---: | ---: | ---: | ---: |
| Scikit-learn baseline | 0.8307 | 0.8206 | 0.8296 | 0.8015 |
| ResNet18 | **0.8889** | **0.8829** | **0.8893** | **0.8945** |
| Difference | +0.0582 | +0.0623 | +0.0597 | +0.0930 |

ResNet18 improves every headline metric. The largest gain is balanced accuracy
(+9.30 percentage points), driven mainly by trash recall rising from 0.65 to
0.95. The remaining errors are mostly metal/glass and paper/plastic
confusions, which are visually plausible on a small dataset.

### Stage 4 outputs

```text
models/waste_classifier.pth
models/class_names.json
reports/training_history.json
reports/training_curves.png
reports/evaluation_report.json
reports/classification_report.csv
reports/confusion_matrix.png
reports/model_comparison.json
reports/model_comparison.png
```

`waste_classifier.pth` is a generated 44.8 MB checkpoint and is ignored by Git.
The JSON reports and PNG charts are small enough to commit.

### Limitations

- TrashNet contains clean, centred, single-object images; real photos will be
  harder.
- The test split has only 378 images, so a few mistakes move the score.
- Metal and glass remain the most confused pair.
- The model was selected by validation macro F1, not by test performance.
- CPU training was time-limited, so the final configured epoch was not run.
- Probabilities are not calibrated yet; the UI will show a low-confidence
  warning rather than treating every prediction as certain.
- Grad-CAM explainability is planned but not implemented yet.

---

## 11. Stage 5: Prediction module and webcam

Run a single-image prediction:

```powershell
python -m src.predict --image "data\processed\val\cardboard\cardboard188.jpg"
```

Return machine-readable JSON:

```powershell
python -m src.predict --image "data\processed\val\cardboard\cardboard188.jpg" --json
```

Start the live webcam demo:

```powershell
python -m src.predict --webcam
```

Choose another camera or disable mirroring:

```powershell
python -m src.predict --webcam --camera-index 1 --no-mirror
```

Run a non-interactive one-frame webcam smoke test:

```powershell
python -m src.predict --webcam --max-frames 1
```

### Image pipeline

`src/preprocessing.py` is now the single source of truth for inference
preprocessing:

- checks the file extension, existence, and readability;
- opens with Pillow and forces `image.load()` to catch truncated files;
- applies EXIF orientation;
- converts to RGB, compositing transparency on white;
- rejects images smaller than 32 pixels or larger than 40 million pixels;
- resizes to 256 x 256, centre-crops to 224 x 224, converts to a tensor, and
  applies ImageNet normalization.

The validation/test transform is shared with Stage 4, so training and inference
cannot silently use different normalization.

### Prediction API

`src/predict.py` provides:

```python
from src.predict import get_classifier, predict_image

classifier = get_classifier()
result = predict_image("path/to/image.jpg", top_k=3)
print(result.predicted_class, result.confidence)
print(result.top_predictions)
```

Supported inputs:

- file path;
- PIL image;
- raw bytes;
- Streamlit-style uploaded file object;
- OpenCV BGR frame.

The model is loaded once and cached with `get_classifier()`. The result includes
the predicted class, class index, confidence, top-3 classes, all six
probabilities, the low-confidence flag, the threshold, and model metadata.

Predictions below `LOW_CONFIDENCE_THRESHOLD = 0.60` are flagged for manual
review.

### Webcam behaviour

- Opens the camera with OpenCV, using DirectShow on Windows with a fallback.
- Shows a live overlay with the predicted class, confidence, top-3 classes,
  FPS, and a low-confidence warning.
- Runs inference every 3 frames by default to keep the preview responsive.
- Mirrors the preview by default; use `--no-mirror` to disable.
- Press `q` or `ESC` to quit.
- Press `s` to save an annotated snapshot to
  `reports/webcam_snapshot_*.jpg`; these files are ignored by Git.
- If the camera cannot be opened or no display is available, the CLI exits
  with a clear error instead of crashing.

### Stage 5 verification

Measured smoke tests:

| Test | Result |
| --- | --- |
| `cardboard188.jpg` | Cardboard, 98.58% confidence |
| Top-3 for that image | Cardboard 98.58%, trash 0.66%, paper 0.37% |
| `cardboard185.jpg` with 0.60 threshold | Cardboard 30.45%, low-confidence warning |
| Path, bytes, PIL, file object, and BGR frame | Same prediction |
| Preprocessed tensor | `(3, 224, 224)` |
| Validation set through the new predictor | 88.36% accuracy, matching Stage 4 |
| Invalid camera index 99 | Graceful error, exit code 1 |
| Live webcam one-frame smoke test | Passed, exit code 0 |
| Tiny image and GIF upload | Rejected with clear validation errors |
| Overlay and snapshot save | Both generated and cleaned up after the test |

The webcam loop was smoke-tested for one frame on the local camera. Interactive
key handling (`q`, `ESC`, `s`) remains a manual check.

### Limitations

- Live predictions inherit the classifier's glass/plastic and metal/glass
  confusion.
- The top-3 probabilities are not calibrated.
- Centre cropping can cut off an object near the frame edge; keep the item
  centred.
- Predictions are not temporally smoothed yet, so the label may flicker.
- Qwen explanations and recycling guidance are connected in Stages 6 and 7,
  but both external services are optional and degrade gracefully.
- Webcam snapshots are local-only generated files.

---

## 12. Stage 6: Qwen Vision integration

Stage 6 adds an optional vision-language second opinion in
`src/vision_assistant.py`. It never replaces the classifier.

```powershell
python -m src.vision_assistant --image "data\processed\val\cardboard\cardboard188.jpg"
python -m src.vision_assistant --image "data\processed\val\cardboard\cardboard188.jpg" --json
```

Useful overrides:

```powershell
python -m src.vision_assistant --image "path\to\photo.jpg" --provider "hf-inference"
python -m src.vision_assistant --image "path\to\photo.jpg" --local
python -m src.vision_assistant --image "path\to\photo.jpg" --threshold 0.60
```

### Behaviour

1. `src.predict` classifies the image first; its label and confidence are
   authoritative.
2. The image is downscaled safely before being sent to Qwen, preserving the
   original image on disk.
3. The model is asked for structured JSON: description, visible features,
   material guess, material confidence, and notes.
4. Material guesses are normalized to the six classifier labels. Disagreement
   produces a warning; it does not silently change the prediction.
5. If `HF_TOKEN` is empty, local loading is disabled, or the provider times out,
   the CLI and UI return a classifier-only result with an explicit warning.
6. Qwen output is labelled **supplementary interpretation** in the dashboard.

Configuration is read from `.env`: `HF_TOKEN`, `QWEN_VISION_MODEL_ID`,
`QWEN_LOAD_LOCALLY`, `QWEN_VISION_PROVIDER`, `QWEN_VISION_TIMEOUT_SECONDS`,
`QWEN_VISION_MAX_NEW_TOKENS`, `QWEN_VISION_TEMPERATURE`,
`QWEN_VISION_MAX_IMAGE_SIDE`, and `QWEN_VISION_JPEG_QUALITY`.

### Measured Stage 6 verification

| Check | Result |
| --- | --- |
| `cardboard188.jpg` classifier result | Cardboard, 98.58% confidence |
| Run without `HF_TOKEN` | `available: false`, explicit token error, classifier-only result |
| Structured JSON parsing with stub backend | Parsed all fields and agreed with classifier |
| Stubbed material disagreement | Warning emitted; classifier label unchanged |
| Unstructured model response | Shown as a note with an "unstructured" warning |
| Backend exception | Graceful fallback; no crash |

Qwen does not know your municipality's rules and is not used as an authority on
local disposal.

---

## 13. Stage 7: LangChain RAG recycling assistant

Stage 7 implements `src/recycling_assistant.py` with the curated local source
`knowledge_base/recycling_guide.txt`.

```powershell
python -m src.recycling_assistant --sections
python -m src.recycling_assistant --query "Can I recycle a glass jar?"
python -m src.recycling_assistant --query "Where do I take old batteries?" --json
python -m src.recycling_assistant --query "How do I prepare cardboard?" --class cardboard
python -m src.recycling_assistant --query "Can I recycle a glass jar?" --extractive
```

### Retrieval and answer design

- The guide is split into **12 unique sections** on `## ` headings. Section IDs
  are stable enough to display as citations.
- Primary retrieval uses LangChain FAISS with
  `sentence-transformers/all-MiniLM-L6-v2` embeddings.
- If embeddings cannot be created, the assistant automatically switches to
  deterministic TF-IDF keyword retrieval.
- When `HF_TOKEN` and `RECYCLING_RAG_USE_LLM=true` are available, a Hugging Face
  chat model writes a grounded answer from retrieved sections.
- Otherwise, or after an LLM failure, the assistant extracts bullets directly
  from the retrieved guide sections and says so.
- Every answer includes the question, sources with section titles and scores,
  retrieval mode, backend, `used_llm`, warning, error, and latency.
- A classifier label can be supplied with `--class` so the class-specific
  section is placed first.
- The answer always repeats that local rules differ. It does not invent city or
  country regulations.

Configuration is read from `.env`: `HF_TOKEN`, `LLM_MODEL_ID`,
`EMBEDDING_MODEL_ID`, `RECYCLING_RAG_PROVIDER`, `RECYCLING_RAG_USE_LLM`,
`RECYCLING_RAG_ALLOW_MODEL_DOWNLOAD`, `RECYCLING_RAG_TOP_K`,
`RECYCLING_RAG_TIMEOUT_SECONDS`, `RECYCLING_RAG_MAX_NEW_TOKENS`, and
`RECYCLING_RAG_TEMPERATURE`.

### Measured Stage 7 verification

| Check | Result |
| --- | --- |
| Parsed guide sections | 12 unique sections |
| Query about old batteries | "Items that need special handling" ranked first |
| Sources returned for that query | 3 cited sections with relevance scores |
| Run without `HF_TOKEN` | Extractive answer from the guide, with warning and disclaimer |
| Retrieval backend on this machine | FAISS embeddings; TF-IDF fallback tested without embedding stubs |
| Class guidance coverage | At least three bullets for all six classifier classes |
| LLM failure with a stub | Fell back to guide bullets and reported the failure |

The assistant is guidance, not a legal or municipal disposal record.

---

## 14. Stage 8: Streamlit dashboard and analytics

Start the complete application from the project root:

```powershell
streamlit run app/app.py
```

### Pages

| Page | Purpose |
| --- | --- |
| Home | System overview, honest capability statement, measured headline metrics |
| Detection | Image upload or webcam frame, top-3 chart, confidence warning, Qwen panel, class guidance, history recording |
| Recycling assistant | Chat interface, example questions, cited guide sources, LLM/extractive status |
| Analytics | Local history summaries, class/source/confidence charts, recent table, CSV download and clear action |
| Model performance | Measured test metrics, per-class F1, confusion matrix, training curves, dataset and baseline comparison |

The app uses `st.navigation` with callable pages. A green/white theme is
injected from `app/components.py`. Local prediction history is stored at
`data/classification_history.csv`; change it with `CLASSIFICATION_HISTORY_PATH`
in `.env`. The CSV is ignored by Git.

### Responsible UI behaviour

- Shows the top three classes, not one unquestionable answer.
- Displays a `Low confidence — review manually` badge below the threshold.
- States that predictions are estimates and that local recycling rules differ.
- Labels Qwen output as supplementary and displays its warning when unavailable.
- Shows the RAG source sections and whether the answer came from an LLM or the
  extractive fallback.
- Uses clear empty states when history, reports, or external services are
  missing.

### Measured Stage 8 verification

Automated `AppTest` smoke checks were run for the entrypoint and all five
pages: **0 exceptions**. Seeded tests confirmed that the analytics page renders
history and CSV export, the assistant page returns a grounded glass answer, and
the detection page renders a stored classifier result with recycling guidance.

---

## 15. Stage 9: Tests, documentation, and deployment

Run the complete suite:

```powershell
python -m compileall -q src app scripts tests
python -m pytest -q
```

Measured result on this machine: **62 passed**.

| Test file | Coverage |
| --- | --- |
| `tests/test_config.py` | Class order, paths, directory creation |
| `tests/test_preprocessing.py` | Image validation, alpha handling, transforms |
| `tests/test_predict.py` | Real classifier API, input variants, threshold, overlay |
| `tests/test_vision_assistant.py` | Qwen JSON parsing, disagreement, graceful fallback via stubs |
| `tests/test_recycling_assistant.py` | Guide parsing, TF-IDF retrieval, extractive and stub LLM answers |
| `tests/test_analytics.py` | History round-trip, aggregates, buckets, CSV export, corrupt data |
| `tests/test_app.py` | AppTest smoke checks for entrypoint and every page |
| `tests/test_model_download.py` | URL/HF checkpoint download, atomic write, validation, token use |

The tests need no Hugging Face token or network access. Vision and RAG language
models are injected as stubs. Download tests use fake HTTP/HF backends. Tests
that require the trained checkpoint skip cleanly when
`models/waste_classifier.pth` is absent.

### Git and deployment

A local Git repository is already initialized. To publish it:

```powershell
git remote add origin https://github.com/<your-username>/ecovision-ai.git
git push -u origin main
```

Use `git remote set-url origin ...` instead if the remote already exists.
`.env`, raw data, processed images, generated checkpoints, history CSV, and
cache directories are ignored by Git. Small measured reports and source files
are committed.

`requirements.txt` is cloud-friendly: it pins CPU-only PyTorch wheels, uses full
OpenCV on Windows and `opencv-python-headless` on Linux, and excludes
notebook/Kaggle/test extras, which live in `requirements-dev.txt`.
`src/predict.py` also treats OpenCV as optional at import time, so image upload
inference works even on a minimal host without display libraries; only the CLI
webcam window needs OpenCV. `.streamlit/config.toml` disables the local first-run
email prompt and usage statistics.

### Checkpoint download for hosted apps

The 44.8 MB checkpoint is intentionally not in Git. `src/model_download.py`
downloads it on first classifier use when one of these secrets is present:

```toml
# Streamlit Cloud -> App settings -> Secrets (top-level keys become env vars)

# Option A: direct URL, e.g. a public GitHub Release asset
MODEL_DOWNLOAD_URL = "https://github.com/<user>/<repo>/releases/download/v1/waste_classifier.pth"

# Option B: Hugging Face model repo (MODEL_FILENAME defaults to waste_classifier.pth)
# MODEL_REPO_ID = "<your-username>/ecovision-model"
# MODEL_FILENAME = "waste_classifier.pth"

# Optional for private sources; HF_TOKEN is reused for private HF repos.
# HF_TOKEN = "hf_your_token_here"
# MODEL_DOWNLOAD_TOKEN = "your_private_release_token"
```

Downloads are written to a `.part` file and atomically replaced only after a
minimum-size check, so an HTML error page or Git LFS pointer is rejected. You
can also pre-download locally:

```powershell
python -m src.model_download --url "https://example.com/waste_classifier.pth"
```

If no download source is configured, the app still starts and shows the normal
"run `python -m src.train`" message when detection is attempted.

### Deploy on Streamlit Community Cloud

1. Push the repository to GitHub using the commands above.
2. Go to <https://share.streamlit.io> and click **Create app**.
3. Select the repo, branch `main`, and main file path `app/app.py`.
4. In **Advanced settings**, select **Python 3.11**.
5. Paste the TOML secrets above into the **Secrets** field if you want model
   download or Qwen/LLM features. Never put tokens in source files.
6. Click **Deploy**. The first prediction will download the checkpoint if
   `MODEL_DOWNLOAD_URL` or `MODEL_REPO_ID` is set.

If the cloud log still shows `ImportError: libGL.so.1` at `import cv2`, the old
`opencv-python` wheel is installed. Redeploy after pulling this commit so Linux
uses `opencv-python-headless`.

Without secrets, the app remains usable with extractive RAG guidance and clear
Qwen-unavailable warnings. No public deployment is included in this repository.
Screenshots are not bundled because none were captured from a live browser
session; run the app to see the actual UI.

---

## 16. Development stages

| Stage | Scope | Status |
| --- | --- | --- |
| 1 | Environment, folders, dependencies, dataset guide | Complete |
| 2 | Dataset validation, EDA, reproducible splits | Complete |
| 3 | Scikit-learn feature baseline | Complete |
| 4 | PyTorch ResNet18 training and evaluation | Complete |
| 5 | Prediction module and OpenCV webcam | Complete |
| 6 | Qwen Vision integration | Complete, optional and fallback-tested |
| 7 | LangChain RAG recycling assistant | Complete, cited and fallback-tested |
| 8 | Streamlit UI, analytics, history | Complete, AppTest smoke-checked |
| 9 | Tests, documentation, Git, deployment files | Complete locally; Streamlit Cloud steps documented, not published |

Each stage was implemented and verified before the next stage began.

---

## 17. Model evaluation and responsible AI

The project reports only measured results. Both models were evaluated with:

- accuracy, macro/weighted precision, recall, and F1-score;
- per-class metrics;
- confusion matrices;
- training and validation loss/accuracy/F1 curves;
- a direct comparison on the same test split.

Measured results:

- Scikit-learn baseline: **83.07%** test accuracy, **82.06%** macro F1.
- ResNet18: **88.89%** test accuracy, **88.29%** macro F1.
- ResNet18 improves balanced accuracy from 0.8015 to 0.8945.

The complete reports are in `reports/evaluation_report.json`,
`reports/baseline_evaluation.json`, and `reports/model_comparison.json`.

Stage 5 re-ran the new prediction path over the validation split and reproduced
**88.36%** accuracy, matching the Stage 4 validation result.

The completed UI now:

- warns when confidence is below the threshold;
- shows top-3 predictions rather than a single unquestionable answer;
- states that predictions are estimates, not guaranteed facts;
- states that local waste-management rules differ;
- avoids claiming that every item is recyclable;
- labels Qwen output as supplementary interpretation;
- uses a fallback answer if an LLM or API is unavailable.

---

## 18. Secrets and model artifacts

- `.env` stores local secrets and is ignored by Git.
- `.env.example` documents required variables without containing real values.
- Streamlit Cloud secrets must be configured in the deployment dashboard.
- `.pth` model files and the dataset are ignored by Git.
- Stage 9 implements a startup downloader for Hugging Face model repos or
  GitHub Release/cloud-storage URLs; configure it through deployment secrets.
- Never place a Hugging Face token, Kaggle key, or API key in source code.

---

## 19. Screenshots

No screenshots are bundled. Run `streamlit run app/app.py` to see the live UI;
no placeholder image is presented as a real result.

---

## 20. Future improvements

- More waste classes and a larger, more diverse dataset.
- Object detection for multiple items in one image.
- Segmentation for material regions.
- Explainability with Grad-CAM.
- Localized recycling rules selected by country/city.
- User feedback loop for correcting predictions.
- Model quantization for faster CPU inference.
- Automated CI tests and model regression checks.

---

## 21. Educational note

This project is intended for learning and portfolio demonstration. It is not a
certified waste-disposal authority. Always follow your local municipality's
current guidance.
