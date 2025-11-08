from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import tensorflow as tf
from tensorflow import keras
import numpy as np
from PIL import Image
import io
import os

app = Flask(__name__, static_folder='.')
CORS(app)

# Load model and class names
MODEL_PATH = "saved_models/potato_disease_model.keras"
CLASS_NAMES_PATH = "saved_models/class_names.txt"

# Load the model
try:
    model = keras.models.load_model(MODEL_PATH)
    print(f"✓ Model loaded successfully from {MODEL_PATH}")
except Exception as e:
    print(f"✗ Error loading model: {e}")
    model = None

# Load class names
try:
    with open(CLASS_NAMES_PATH, 'r') as f:
        CLASS_NAMES = [line.strip() for line in f.readlines()]
    print(f"✓ Class names loaded: {CLASS_NAMES}")
except Exception as e:
    print(f"✗ Error loading class names: {e}")
    CLASS_NAMES = ['Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy']
    print(f"  Using default class names: {CLASS_NAMES}")

# Disease information dictionary
DISEASE_INFO = {
    "early_blight": {
        "name": "Early Blight",
        "description": "Early blight is caused by the fungus Alternaria solani. It affects leaves, stems, and tubers. The disease appears as dark brown spots with concentric rings (target-like pattern) on older leaves, which can cause significant yield loss if left untreated.",
        "treatment": "Remove and destroy infected plants. Apply fungicides containing Mancozeb or Chlorothalonil. Practice crop rotation and ensure proper spacing for air circulation. Avoid overhead irrigation to reduce leaf wetness."
    },
    "late_blight": {
        "name": "Late Blight",
        "description": "Late blight is caused by Phytophthora infestans, the same pathogen that caused the Irish potato famine. It causes water-soaked spots on leaves that quickly turn brown and black. The disease can destroy entire crops within days under humid conditions.",
        "treatment": "Apply copper-based fungicides immediately. Remove and destroy infected plants. Avoid working with wet plants. Improve field drainage. Use systemic fungicides like metalaxyl or mefenoxam for severe cases. Plant resistant varieties and monitor weather conditions closely."
    },
    "healthy": {
        "name": "Healthy Plant",
        "description": "Your potato plant appears healthy with no signs of disease! The leaves are vibrant green with no spots or discoloration, showing strong stem structure and normal growth pattern. Continue monitoring to ensure the plant stays healthy.",
        "treatment": "Continue regular care and monitoring. Maintain consistent watering schedule and keep fertilizing as needed. Practice regular inspection for early disease detection, ensure proper spacing between plants, and maintain good drainage and air circulation."
    }
}

def preprocess_image(image_file):
    """Prepare image for model prediction"""
    try:
        # Open and convert image
        img = Image.open(io.BytesIO(image_file.read()))
        
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Resize to model input size
        img = img.resize((224, 224))
        
        # Convert to array and normalize
        img_array = np.array(img)
        img_array = img_array / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array
    except Exception as e:
        raise Exception(f"Error preprocessing image: {str(e)}")

@app.route('/')
def index():
    """Serve the HTML interface"""
    return send_from_directory('.', 'index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests"""
    try:
        # Check if model is loaded
        if model is None:
            return jsonify({
                'error': 'Model not loaded. Please ensure the model file exists at saved_models/potato_disease_model.keras'
            }), 500
        
        # Check if file is provided
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Prepare image
        img_array = preprocess_image(file)
        
        # Make prediction
        predictions = model.predict(img_array, verbose=0)[0]
        
        # Get predicted class
        predicted_index = np.argmax(predictions)
        predicted_class = CLASS_NAMES[predicted_index]
        confidence = float(predictions[predicted_index] * 100)
        
        # Get all predictions as percentages
        all_predictions = {
            class_name: float(prob * 100) 
            for class_name, prob in zip(CLASS_NAMES, predictions)
        }
        
        # Get disease info
        info = DISEASE_INFO.get(predicted_class, {
            'name': predicted_class.replace('Potato___', '').replace('_', ' '),
            'description': 'Information not available for this classification.',
            'treatment': 'Please consult with an agricultural expert for proper diagnosis and treatment.'
        })
        
        # Prepare response
        response = {
            'prediction': info['name'],
            'confidence': confidence,
            'description': info['description'],
            'treatment': info['treatment'],
            'all_predictions': all_predictions,
            'raw_class': predicted_class
        }
        
        print(f"Prediction: {info['name']} ({confidence:.2f}%)")
        
        return jsonify(response)
    
    except Exception as e:
        print(f"Error in prediction: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'classes': CLASS_NAMES,
        'num_classes': len(CLASS_NAMES)
    })

@app.route('/info', methods=['GET'])
def info():
    """Get system information"""
    return jsonify({
        'system_name': 'Potato Disease Detection AI System',
        'version': 'v4.5',
        'model_architecture': 'MobileNetV2 with Transfer Learning',
        'input_size': '224x224x3',
        'classes': CLASS_NAMES,
        'diseases': {
            key: {
                'name': value['name'],
                'description': value['description']
            } 
            for key, value in DISEASE_INFO.items()
        }
    })

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🥔 POTATO DISEASE DETECTION AI SYSTEM v4.5")
    print("="*60)
    print(f"\n📦 Model Status:")
    print(f"   Path: {MODEL_PATH}")
    print(f"   Loaded: {'✓ Yes' if model else '✗ No'}")
    print(f"\n🏷️  Classes ({len(CLASS_NAMES)}):")
    for i, class_name in enumerate(CLASS_NAMES, 1):
        print(f"   {i}. {DISEASE_INFO.get(class_name, {}).get('name', class_name)}")
    print(f"\n🌐 Server Information:")
    print(f"   URL: http://localhost:5000")
    print(f"   Status: Starting...")
    print("\n" + "="*60)
    print("📱 Open your browser and navigate to: http://localhost:5000")
    print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)