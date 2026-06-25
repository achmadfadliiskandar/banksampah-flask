import requests

# 1. Alamat API kamu
url = 'http://127.0.0.1:5000/api/predict'

# 2. Ganti ini dengan nama/lokasi file gambar Indomie kamu
# Pastikan gambarnya dicopy ke dalam folder api-sampah ya!
nama_file_gambar = 'kertas.png' 

try:
    print(f"Mengirim gambar {nama_file_gambar} ke API...")
    
    # Buka gambar dan kirim via POST request
    with open(nama_file_gambar, 'rb') as img:
        files = {'file': img}
        response = requests.post(url, files=files)
    
    # Tampilkan balasan dari API
    print("\n=== BALASAN DARI SERVER ===")
    print(response.json())

except FileNotFoundError:
    print(f"❌ ERROR: Gambar '{nama_file_gambar}' tidak ditemukan di folder ini.")
except Exception as e:
    print(f"❌ ERROR: {e}")