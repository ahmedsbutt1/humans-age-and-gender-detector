# Multi-Task ResNet50V2: Privacy-First Age & Gender Detector

A real-time Computer Vision and Deep Learning system that predicts human **Age Group** and **Gender** simultaneously from facial images and live webcam streams without storing identifiable biometric data.

## Key Features
- **Multi-Task Architecture:** Shared `ResNet50V2` backbone (`112x112x3` input) with dual specialized output heads—a 9-class `Softmax` head for age estimation and a `Sigmoid` head for binary gender classification.
- **Cross-Dataset Generalization:** Trained on the demographically balanced **FairFace** dataset and evaluated on completely unseen **UTKFace** samples.
- **Model Explainability (Grad-CAM):** Visual attention heatmaps confirming that predictions rely on genuine facial features rather than background noise.
- **Real-Time Interactive Interface:** Uses OpenCV Haar Cascades with facial margin padding and a **Gradio** web UI supporting both image uploads and live webcam feeds.
- **Privacy-First Design:** Generates anonymous demographic insights for smart retail, digital signage, and age-restricted access without saving personal identities.

## Model Specifications
- **Backbone:** `ResNet50V2` (ImageNet Pretrained)
- **Input Shape:** `(112, 112, 3)` RGB
- **Age Classes (9):** `0-2`, `3-9`, `10-19`, `20-29`, `30-39`, `40-49`, `50-59`, `60-69`, `70+`
- **Gender Classes (2):** `Male`, `Female`

## Tech Stack
- **Deep Learning:** TensorFlow, Keras
- **Computer Vision:** OpenCV, Pillow, NumPy
- **Evaluation & Explainability:** Scikit-Learn, Matplotlib, Seaborn, Grad-CAM
- **Deployment & UI:** Gradio, Git LFS

## Datasets
- **FairFace:** [joojs/fairface](https://github.com/joojs/fairface) (Training & Validation)
- **UTKFace:** [UTKFace Dataset](https://www.kaggle.com/datasets/jangedoo/utkface-new) (Unseen Cross-Dataset Evaluation)

## Author
- **Ahmed SB**