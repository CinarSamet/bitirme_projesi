import torch
import faiss
import numpy as np
import os
import math
import gc  # Garbage Collector
from PIL import Image
from geoclip import GeoCLIP
from tqdm import tqdm

gc.collect()
torch.cuda.empty_cache()

MODEL_WEIGHTS_PATH = "calisanbest18.pth" 
DATABASE_KLASORU   = "/home/blitzkrieg/Desktop/aerialvl/images/vpr/map_database"
QUERY_ROOT         = "/home/blitzkrieg/Desktop/aerialvl/images/vpr/query_images"
TEST_FOLDERS       = ["query_images_4"]
KABUL_EDILEN_LEVELLER = ["level_1", "level_2", "level_3"]

FAISS_DOSYASI    = "calisaneniyi.faiss"
GPS_DOSYASI      = "calisaneniyi.npy"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Çalışma Ortamı: {DEVICE}")

def parse_filename(filename, is_map_file=False):
    try:
        base_name = os.path.splitext(filename)[0]
        parts = base_name.split('@')
        parts = [p for p in parts if p]
        
        if is_map_file:
            if parts[0] == 'map': parts = parts[1:]
            if len(parts) >= 4:
                lon = (float(parts[0]) + float(parts[2])) / 2
                lat = (float(parts[1]) + float(parts[3])) / 2
                return lat, lon
        else:
            if len(parts) >= 2:
                lon = float(parts[0])
                lat = float(parts[1])
                return lat, lon
    except:
        return None
    return None

def haversine(lat1, lon1, lat2, lon2):
    R = 6371000 
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2-lat1)
    dl = math.radians(lon2-lon1)
    a = math.sin(dp/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
    c = 2*math.atan2(math.sqrt(a), math.sqrt(1-a))
    return R*c

print(f"Fine-Tuned Model Yükleniyor: {MODEL_WEIGHTS_PATH}")

try:
    model = GeoCLIP()
    state_dict = torch.load(MODEL_WEIGHTS_PATH, map_location="cpu") 
    model.load_state_dict(state_dict)
    model.to(DEVICE) 
    model.eval()
    print("Model GPU'ya yüklendi!")
except RuntimeError as e:
    if "out of memory" in str(e):
        print("GPU Dolu! Mecburen CPU moduna geçiliyor...")
        DEVICE = torch.device("cpu")
        model = GeoCLIP()
        model.load_state_dict(torch.load(MODEL_WEIGHTS_PATH, map_location="cpu"))
        model.to(DEVICE)
        model.eval()
    else:
        raise e

if os.path.exists(FAISS_DOSYASI): os.remove(FAISS_DOSYASI)
if os.path.exists(GPS_DOSYASI): os.remove(GPS_DOSYASI)

print(f"Harita Veritabanı Taranıyor...")
db_dosyalar = []
for root, dirs, files in os.walk(DATABASE_KLASORU):
    if not any(lvl in root for lvl in KABUL_EDILEN_LEVELLER): continue
    for f in files:
        if f.lower().endswith(('.jpg', '.jpeg', '.png', '.tif', '.tiff')):
            db_dosyalar.append(os.path.join(root, f))

print(f"Toplam Harita Parçası: {len(db_dosyalar)}")

vektorler = []
gps_listesi = []

with torch.no_grad():
    for dosya_yolu in tqdm(db_dosyalar, desc="DB Embedding", mininterval=1.0):
        dosya_adi = os.path.basename(dosya_yolu)
        coords = parse_filename(dosya_adi, is_map_file=True)
        if coords is None: continue
        lat, lon = coords

        try:
            img = Image.open(dosya_yolu).convert("RGB")
            inputs = model.image_encoder.preprocess_image(img).to(DEVICE)
            if len(inputs.shape) == 3: inputs = inputs.unsqueeze(0)

            emb = model.image_encoder(inputs)
            vektorler.append(emb.cpu().numpy().flatten())
            gps_listesi.append([lat, lon])
            
            if len(vektorler) % 1000 == 0 and DEVICE.type == 'cuda':
                torch.cuda.empty_cache()
                
        except Exception as e:
            continue

if len(vektorler) > 0:
    vec_np = np.array(vektorler).astype('float32')
    faiss.normalize_L2(vec_np)
    
    index = faiss.IndexFlatIP(512)
    index.add(vec_np)
    
    faiss.write_index(index, FAISS_DOSYASI)
    np.save(GPS_DOSYASI, np.array(gps_listesi))
    print(f"Yeni Veritabanı Hazır (CPU Index).")
else:
    print("Veritabanı oluşturulamadı.")
    exit()

print(f"\nTEST BAŞLIYOR (Sadece Query 4)...")

gps_db = np.load(GPS_DOSYASI)

tum_query_dosyalari = []
for folder in TEST_FOLDERS:
    full_path = os.path.join(QUERY_ROOT, folder)
    if not os.path.exists(full_path): continue
    for root, dirs, files in os.walk(full_path):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                tum_query_dosyalari.append(os.path.join(root, file))

print(f"Test Sorgu Sayısı: {len(tum_query_dosyalari)}")

dogru_50m = 0
dogru_100m = 0
toplam_sorgu = 0
hatalar_metre = []

with torch.no_grad():
    for dosya_yolu in tqdm(tum_query_dosyalari, desc="Testing", mininterval=1.0):
        dosya_adi = os.path.basename(dosya_yolu)
        coords = parse_filename(dosya_adi, is_map_file=False)
        if coords is None: continue
        q_lat, q_lon = coords

        try:
            img = Image.open(dosya_yolu).convert("RGB")
            inputs = model.image_encoder.preprocess_image(img).to(DEVICE)
            if len(inputs.shape) == 3: inputs = inputs.unsqueeze(0)

            emb = model.image_encoder(inputs)
            q_vec = emb.cpu().numpy()
            faiss.normalize_L2(q_vec)

            # Top-1 Arama
            D, I = index.search(q_vec, 1)
            
            pred_idx = I[0][0]
            pred_lat, pred_lon = gps_db[pred_idx]

            dist = haversine(q_lat, q_lon, pred_lat, pred_lon)
            hatalar_metre.append(dist)

            if dist < 100: dogru_50m += 1
            if dist < 300: dogru_100m += 1
            toplam_sorgu += 1
        except:
            continue

if toplam_sorgu > 0:
    print(f"FINE-TUNED MODEL SONUÇLARI (QUERY 4)")
    print(f"Toplam Sorgu        : {toplam_sorgu}")
    print(f"Recall@1 (< 100m) : %{(dogru_50m/toplam_sorgu)*100:.2f}")
    print(f"Recall@1 (< 300m): %{(dogru_100m/toplam_sorgu)*100:.2f}")
    print(f"Ortalama Hata       : {np.mean(hatalar_metre):.2f} m")
    print(f"Medyan Hata         : {np.median(hatalar_metre):.2f} m")
else:
    print("Sorgu görseli bulunamadı.")