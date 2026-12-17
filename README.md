# AI-Powered Deepfake Detection System

A university major-project starter implementation for image and video deepfake screening using PyTorch, EfficientNet-B0, OpenCV and Streamlit.

## Features

- Image screening with face crop fallback.
- Video screening by sampling frames and aggregating model scores.
- EfficientNet-B0 transfer-learning training pipeline.
- Evaluation with precision, recall, F1, confusion matrix and ROC-AUC.
- Grad-CAM visualization.
- SQLite detection history.
- PDF analysis reports.
- Streamlit dashboard.

## Important scientific limitation

This repository contains the complete application and training pipeline, **not a pre-trained deepfake detector**. You must train it on a suitable, legally obtained dataset before predictions are meaningful. Do not describe untrained or validation-only results as production accuracy. A classifier can learn dataset-specific shortcuts and may fail on new manipulation methods.

## 1. Requirements

Recommended: Windows 11, Python 3.10 or 3.11, 16 GB RAM, NVIDIA GPU if supported by the installed PyTorch build. The project also runs on CPU, more slowly.

Create a virtual environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install PyTorch using the current command from https://pytorch.org/get-started/locally/ so the CUDA build matches your driver. Then install remaining packages:

```powershell
pip install -r requirements.txt
```

Verify GPU:

```powershell
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

If CUDA is False, the system can still run on CPU. Do not assume the GPU is being used until this check passes.

## 2. Dataset layout

The training pipeline expects image files in this exact structure:

```text
data/
  train/
    fake/
    real/
  val/
    fake/
    real/
  test/
    fake/
    real/
```

Place extracted face images or consistently prepared frames in the matching folders. Keep the same source video/person out of both training and test splits where possible. A random frame-level split can cause severe data leakage and inflated scores.

Potential research datasets include FaceForensics++, Celeb-DF and DFDC. Review each dataset's terms, access requirements and permitted use. Do not redistribute dataset files in GitHub.

Suggested initial experiment:
- Start with a small, balanced subset.
- Use separate source videos for train, validation and test.
- Record dataset version, preprocessing, split method and class counts.
- Later test on a second dataset to assess cross-dataset generalization.

## 3. Train

From the project root:

```powershell
python -m models.train --epochs 10 --batch-size 8 --pretrained
```

`--pretrained` initializes EfficientNet with ImageNet weights and may download them on first use. For an offline run, omit `--pretrained`; performance may be substantially worse.

The best validation checkpoint is saved to:

`models/checkpoints/deepfake_efficientnet_b0.pth`

For an RTX 3050 with limited VRAM, start with batch size 4 or 8. Reduce it if you see CUDA out-of-memory errors.

## 4. Evaluate

After training and before using the app:

```powershell
python -m models.evaluate --split test
```

Report precision, recall, F1, confusion matrix and ROC-AUC. Use a genuinely held-out test split. Accuracy alone is insufficient.

## 5. Launch dashboard

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit in your browser.

## 6. Tests

```powershell
pytest -q
```

## 7. Suggested final-year research contribution

To make the project stronger than a standard classifier demo:
1. Compare EfficientNet-B0 against a second architecture such as Xception.
2. Evaluate on a cross-dataset test set.
3. Compare image-only predictions with video frame aggregation.
4. Include Grad-CAM examples and discuss failure cases.
5. Measure inference time, memory use, precision, recall, F1 and ROC-AUC.
6. Document limitations and ethical use.

## 8. Current scope and limitations

- Video analysis samples a limited number of frames; it does not model temporal consistency.
- Audio is not analyzed.
- Haar cascade face detection is a baseline and may miss faces.
- Grad-CAM highlights influential regions, not definitive manipulated pixels.
- Prediction probabilities are not calibrated forensic confidence.
- The output is a screening aid, not legal evidence or proof of authenticity.

## 9. GitHub hygiene

Do not upload private data, raw datasets, large checkpoints, uploaded media, database files or personal information. The included `.gitignore` excludes these by default. Add only code, documentation, diagrams and permitted small sample assets.
