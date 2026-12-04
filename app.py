import os
import cv2
import numpy as np
import gradio as gr
import tensorflow as tf
from tensorflow.keras.applications.resnet_v2 import preprocess_input

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.keras")
model = tf.keras.models.load_model(MODEL_PATH)

AGE_LABELS = ["0-2", "3-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "70+"]

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

def predict_age_gender(image):
    if image is None:
        return None, "No image provided."

    output_img = image.copy()
    img_h, img_w, _ = image.shape
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    if len(faces) == 0:
        return output_img, "No face detected. Please upload a clear front-facing photo."

    results = []
    for idx, (x, y, w, h) in enumerate(faces, start=1):
        pad_w = int(w * 0.20)
        pad_h = int(h * 0.20)
        x1 = max(0, x - pad_w)
        y1 = max(0, y - pad_h)
        x2 = min(img_w, x + w + pad_w)
        y2 = min(img_h, y + h + pad_h)

        face_crop = image[y1:y2, x1:x2]
        face_resized = cv2.resize(face_crop, (112, 112)).astype("float32")
        face_array = preprocess_input(np.expand_dims(face_resized, axis=0))

        preds = model.predict(face_array, verbose=0)
        if isinstance(preds, dict):
            age_probs = preds["age_output"][0]
            gender_prob = float(preds["gender_output"][0][0])
        else:
            age_probs = preds[0][0]
            gender_prob = float(preds[1][0][0])

        if gender_prob >= 0.5:
            gender_pred = "Female"
            gender_conf = gender_prob * 100
        else:
            gender_pred = "Male"
            gender_conf = (1.0 - gender_prob) * 100

        age_pred = AGE_LABELS[int(np.argmax(age_probs))]
        age_conf = float(np.max(age_probs)) * 100

        label = f"{gender_pred} ({gender_conf:.1f}%) | Age: {age_pred} ({age_conf:.1f}%)"
        cv2.rectangle(output_img, (x1, y1), (x2, y2), (0, 229, 255), 3)
        cv2.putText(output_img, label, (x1, max(y1 - 10, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 229, 255), 2)
        results.append(f"Face {idx}: {label} [raw sigmoid={gender_prob:.4f}]")

    return output_img, "\n".join(results)

demo = gr.Interface(
    fn=predict_age_gender,
    inputs=gr.Image(sources=["upload", "webcam"], type="numpy", label="Upload Image or Use Webcam"),
    outputs=[
        gr.Image(type="numpy", label="Detected Result"),
        gr.Textbox(label="Predictions")
    ],
    title="Multi-Task ResNet50V2: Privacy-First Age & Gender Detector",
    description="Real-time facial age group and gender estimation without storing biometric identities."
)

if __name__ == "__main__":
    demo.launch()