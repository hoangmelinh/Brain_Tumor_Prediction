from flask import Flask, render_template, request, send_from_directory
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import numpy as np
import os

app = Flask(__name__)
model = keras.models.load_model('D:\\Deep Learning Project\\BrainTumor10Epochs.h5')

UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Tạo thư mục uploads nếu chưa tồn tại
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return 'No file uploaded', 400

    file = request.files['file']
    if file.filename == '':
        return 'No selected file', 400

    file_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(file_path)

    # Xử lý ảnh
    img = Image.open(file_path).convert('RGB')
    img = img.resize((64, 64))  
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    pred = model.predict(img)

    if pred.shape[1] == 1:
        result = "Có khối u" if pred[0][0] > 0.5 else "Không có khối u"
    else:
        result = "Có khối u" if np.argmax(pred) == 1 else "Không có khối u"

    return render_template('result.html', prediction=result, image=file.filename)

if __name__ == '__main__':
    app.run(debug=True)
