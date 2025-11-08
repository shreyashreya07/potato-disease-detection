from flask import Flask, render_template, request, jsonify
import tensorflow as tf
from tensorflow import keras
import numpy as np
from PIL import Image
import io
import base64
import os

app = Flask(__name__)

# Load model
model = keras.models.load_model('saved_models/potato_disease_model.keras')

# Load class names
with open('saved_models/class_names.txt', 'r') as f:
    class_names = [line.strip() for line in f.readlines()]

# Disease information
DISEASE_INFO = {
    "Potato___Early_blight": {
        "name": "Early Blight",
        "description": "Caused by Alternaria solani fungus",
        "severity": "Moderate",
        "treatment": "Apply fungicides, remove infected leaves, practice crop rotation"
    },
    "Potato___Late_blight": {
        "name": "Late Blight",
        "description": "Caused by Phytophthora infestans",
        "severity": "Severe",
        "treatment": "Immediate fungicide application, destroy infected plants, improve drainage"
    },
    "Potato___healthy": {
        "name": "Healthy",
        "description": "No disease detected",
        "severity": "None",
        "treatment": "Continue regular care and monitoring"
    }
}

def preprocess_image(image):
    image = image.resize((224, 224))
    img_array = np.array(image) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    try:
        # Read and process image
        image = Image.open(file.stream).convert('RGB')
        processed_image = preprocess_image(image)
        
        # Make prediction
        predictions = model.predict(processed_image, verbose=0)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class_idx] * 100)
        predicted_class = class_names[predicted_class_idx]
        
        # Get disease info
        disease_info = DISEASE_INFO[predicted_class]
        
        # Convert image to base64 for display
        img_io = io.BytesIO()
        image.save(img_io, 'PNG')
        img_io.seek(0)
        img_base64 = base64.b64encode(img_io.getvalue()).decode('utf-8')
        
        # Format predictions properly
        all_preds = {}
        for i in range(len(class_names)):
            class_name = class_names[i].replace('Potato___', '').replace('_', ' ').title()
            all_preds[class_name] = float(predictions[0][i] * 100)
        
        return jsonify({
            'success': True,
            'prediction': disease_info['name'],
            'confidence': float(confidence),
            'description': disease_info['description'],
            'severity': disease_info['severity'],
            'treatment': disease_info['treatment'],
            'image': img_base64,
            'all_predictions': all_preds
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)