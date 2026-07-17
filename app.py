import io
import os
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
import numpy as np

# Matikan log peringatan TensorFlow yang tidak penting agar menghemat pemrosesan CPU
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Import library utama di atas secara legal dan aman
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing import image

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})

# Variabel global untuk mengunci model di memori server
model = None
CLASS_NAMES = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']

def get_my_model():
    global model
    # Model hanya akan dibangun dan di-load SATU KALI SEUMUR HIDUP kontainer berjalan
    if model is None:
        print("⏳ [HYBRID LOAD] Membangun arsitektur MobileNetV2 secara aman...")
        base_model = MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights=None)
        
        model = tf.keras.Sequential([
            base_model,
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(256, activation='relu'),
            tf.keras.layers.Dropout(0.4),
            tf.keras.layers.Dense(6, activation='softmax')
        ])
        
        print("⏳ [HYBRID LOAD] Memasukan bobot model.weights.h5 ke RAM...")
        model.load_weights('model.weights.h5')
        print("✅ [HYBRID LOAD] MODEL SUDAH SIAP DI MEMORI GLOBAL SERVER!")
    return model

@app.route('/')
def index():
    return jsonify({
        'status': 'online',
        'message': 'API Klasifikasi Sampah MobileNetV2 (Hybrid Stable) Siap!'
    })

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'Tidak ada file gambar yang dikirim'}), 400
        
    try:
        # Panggil model dari fungsi aman
        my_model = get_my_model()
        
        file = request.files['image']
        img_bytes = file.read()
        
        # Konversi gambar secara aman dan presisi
        img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        img = img.resize((224, 224))
        
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0
        
        # Prediksi objek
        predictions = my_model.predict(img_array)
        score = predictions[0]
        max_idx = np.argmax(score)
        confidence = float(score[max_idx])
        
        # Validasi ambang batas (Threshold 50%)
        if confidence < 0.50:
            return jsonify({
                'status': 'rejected',
                'label': CLASS_NAMES[max_idx],
                'confidence': confidence
            })
            
        return jsonify({
            'status': 'success',
            'label': CLASS_NAMES[max_idx],
            'confidence': confidence
        })
        
    except Exception as e:
        return jsonify({
            'status': 'rejected',
            'label': 'Gagal Memproses Gambar',
            'error': str(e)
        }), 500
