import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify
from flask_cors import CORS # <--- Pengaman koneksi HP
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing import image
import io
from PIL import Image

app = Flask(__name__)
CORS(app) # <--- Mengizinkan Laravel & HP menembak Flask

# ========================================================
# 1. ARSITEKTUR YANG SUDAH TERBUKTI SUKSES TADI SORE
# ========================================================
print("⏳ Membangun struktur arsitektur MobileNetV2...")
base_model = MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights=None)

model = tf.keras.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(256, activation='relu'),
    tf.keras.layers.Dropout(0.4),
    tf.keras.layers.Dense(6, activation='softmax') # 6 Kelas sesuai outputmu
])

# ========================================================
# 2. SUNTIKKAN BOBOT (.h5) YANG SUDAH BERHASIL NYEKAN 4/5 DATA
# ========================================================
print("⏳ Memasukan bobot model.weights.h5...")
model.load_weights('model.weights.h5') # <--- Pastikan file model.weights.h5 ada di folder!
print("✅ MODEL STRUKTUR WEIGHTS BERHASIL AKTIF & SIAP")

# Sesuaikan nama 6 kelas di sini
CLASS_NAMES = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'Tidak ada file gambar yang dikirim'}), 400
        
    file = request.files['image']
    img_bytes = file.read()
    img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
    img = img.resize((224, 224))
    
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0
    
    predictions = model.predict(img_array)
    score = predictions[0]
    
    max_idx = np.argmax(score)
    confidence = float(score[max_idx])
    
    if confidence < 0.50:
        return jsonify({
            'label': 'Objek Tidak Dikenali',
            'confidence': confidence,
            'status': 'rejected'
        })
        
    return jsonify({
        'label': CLASS_NAMES[max_idx],
        'confidence': confidence,
        'status': 'success'
    })

if __name__ == '__main__':
    # Membuka gerbang port 5000 untuk IP Wi-Fi local laptop dan HP
    app.run(host='0.0.0.0', port=5000, debug=True)