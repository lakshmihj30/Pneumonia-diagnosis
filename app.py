from flask import Flask, render_template, request
import os
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np

app = Flask(__name__)
model = load_model('best_model.h5')

UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Helper function for prediction
def predict_pneumonia(image_path):
    img = load_img(image_path, target_size=(224, 224))
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    prediction = model.predict(img_array)
    class_names = ['NORMAL', 'PNUEMONIA']  # Adjust based on your dataset
    return class_names[np.argmax(prediction)], prediction[0]

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/check_image', methods=['GET', 'POST'])
def check_image():
    if request.method == 'POST':
        file = request.files['file']
        if file:
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(filepath)
            print(filepath)
            prediction, probabilities = predict_pneumonia(filepath)
            probabilities = f"{max(probabilities) * 100:.2f}%" 
            return render_template('check_image.html', image_path=filepath, prediction=prediction, probabilities=probabilities)
    return render_template('check_image.html')

@app.route('/model_performance')
def model_performance():
    return render_template('model_performance.html')

if __name__ == '__main__':
    app.run(debug=True)
