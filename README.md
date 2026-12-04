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

## Results & Visual Analysis

### Training & Validation Curves
![Training and Validation Curves](assets/graph.png)

### Confusion Matrix (FairFace Validation)
![FairFace Validation Confusion Matrix](assets/confusion_matrix.png)

### Cross-Dataset Confusion Matrix (Unseen UTKFace)
![Unseen UTKFace Confusion Matrix](assets/confusion_matrix_unseen.png)

### Model Explainability (Grad-CAM Heatmaps)
![Grad-CAM Heatmaps](assets/heatmap.png)

## Run Locally
```bash
git clone [https://github.com/ahmedsbutt1/humans-age-and-gender-detector.git](https://github.com/ahmedsbutt1/humans-age-and-gender-detector.git)
cd humans-age-and-gender-detector
pip install -r requirements.txt
python app.py