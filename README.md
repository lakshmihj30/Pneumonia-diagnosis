# ML-Powered Pneumonia Diagnosis: A CNN Approach for Chest X-Ray Analysis

An AI-powered system that classifies chest X-ray images as **Normal** or **Pneumonia** using transfer learning, served through a Flask web app for real-time predictions.

## Aim

To detect pneumonia from chest X-ray images using CNN-based transfer learning, with a web interface for real-time diagnosis.

## Dataset

- Source: [Kaggle Chest X-Ray Dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) by Paul Mooney
- Images resized to 224×224, normalized, and augmented (rotation, zoom, horizontal flip)

## Models Used

![Models](image.png)

VGG16 was selected for deployment based on the highest validation/testing accuracy.

## Tech Stack

- **Language**: Python
- **Deep Learning:** TensorFlow / Keras
- **Backend:** Flask
- **Data Handling:** NumPy, Pandas
- **Visualization:** Matplotlib
- **Frontend:** HTML, CSS

## Web App Features

- Upload a chest X-ray and get an instant prediction with confidence score
- Model performance dashboard (accuracy, loss, precision/recall comparisons)

## How to Run

1. Run the Flask application:
   ```bash
   python app.py
   ```
2. Visit: `http://127.0.0.1:5000/`
