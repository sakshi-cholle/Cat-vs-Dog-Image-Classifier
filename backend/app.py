# backend to run use 'python app.py'
import io
import os
import threading
import cv2
import joblib
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image, ImageOps

app = Flask(__name__)
CORS(app)  # Allow React to talk to Flask

# 1. Load model (prefer MobileNetV2 ONNX transfer-learning classifier, fallback to model.h5)
CLASSIFIER_PATH = 'classifier.joblib'
MODEL_PATH = 'model.h5'

backend_engine = None
model = None
onnx_net = None
onnx_lock = threading.Lock()
classifier_meta = None

if os.path.exists(CLASSIFIER_PATH):
    artifact = joblib.load(CLASSIFIER_PATH)
    onnx_path = artifact.get('backbone', 'mobilenetv2-12.onnx')
    if os.path.exists(onnx_path):
        onnx_net = cv2.dnn.readNetFromONNX(onnx_path)
        classifier_meta = artifact
        backend_engine = 'mobilenetv2-onnx-logreg'
        print(
            f"Loaded MobileNetV2 transfer model ({onnx_path} + {CLASSIFIER_PATH}, "
            f"test accuracy: {artifact.get('test_accuracy', 0):.2%})"
        )

if backend_engine is None and os.path.exists(MODEL_PATH):
    try:
        import tensorflow as tf
        model = tf.keras.models.load_model(MODEL_PATH)
        backend_engine = 'tensorflow'
        print("Model loaded successfully with TensorFlow!")
    except (ImportError, OSError) as tf_err:
        print(f"TensorFlow unavailable ({tf_err}). Falling back to NumPy/h5py loader.")
        from model_loader import H5SequentialModel
        model = H5SequentialModel(MODEL_PATH)
        backend_engine = 'numpy-h5py'
        print("Model loaded successfully with NumPy/h5py fallback!")

if backend_engine is None:
    print("Warning: No model found. Run training/train_transfer.py or training/train_model.py first.")


# 2. Image preprocessing & prediction helpers
def predict_bytes(img_bytes):
    img = Image.open(io.BytesIO(img_bytes))
    img = ImageOps.exif_transpose(img).convert('RGB')

    if backend_engine == 'mobilenetv2-onnx-logreg':
        input_size = tuple(classifier_meta['input_size'])
        mean = np.array(classifier_meta['mean'], dtype=np.float32)
        std = np.array(classifier_meta['std'], dtype=np.float32)
        feature_layer = classifier_meta['feature_layer']
        classes = classifier_meta['classes']

        rgb = np.asarray(img, dtype=np.uint8)
        rgb = cv2.resize(rgb, input_size)
        blob = cv2.dnn.blobFromImage(
            rgb, 1.0 / 255.0, input_size, (0, 0, 0), swapRB=False, crop=False
        )
        blob = (blob - mean) / std
        with onnx_lock:
            onnx_net.setInput(blob)
            features = onnx_net.forward(feature_layer).reshape(1, -1).astype(np.float32)
        prob_dog = float(classifier_meta['pipeline'].predict_proba(features)[0][1])
        label = classes[1] if prob_dog > 0.5 else classes[0]
        confidence = prob_dog if prob_dog > 0.5 else (1.0 - prob_dog)
        return label, round(confidence * 100, 2)

    img = img.resize((256, 256))
    img_array = np.asarray(img, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    prob_dog = float(model.predict(img_array)[0][0])
    label = 'Dog' if prob_dog > 0.5 else 'Cat'
    confidence = prob_dog if prob_dog > 0.5 else (1.0 - prob_dog)
    return label, round(confidence * 100, 2)


# 3. Routes
@app.route('/health', methods=['GET'])
def health():
    payload = {
        'status': 'Backend is running!',
        'model_loaded': backend_engine is not None,
        'engine': backend_engine,
    }
    if classifier_meta is not None:
        payload['test_accuracy'] = round(float(classifier_meta.get('test_accuracy', 0)) * 100, 2)
    return jsonify(payload)


@app.route('/predict', methods=['POST'])
def predict():
    if backend_engine is None:
        return jsonify({
            'error': 'Model not loaded. Please run training/train_transfer.py first.'
        }), 503

    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    try:
        img_bytes = file.read()
        result, confidence = predict_bytes(img_bytes)
        return jsonify({
            'prediction': result,
            'confidence': confidence,
        })
    except Exception as e:
        print(f"Error during prediction: {str(e)}")
        return jsonify({'error': f'Internal Server Error: {str(e)}'}), 500


if __name__ == '__main__':
    app.run(debug=True, use_reloader=False, port=5000)
