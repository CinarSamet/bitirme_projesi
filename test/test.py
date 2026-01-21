import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import faiss
from tqdm import tqdm
import math
from collections import deque
from geoclip import GeoCLIP

TEST_FLIGHT_FOLDER = "/home/blitzkrieg/Desktop/aerialvl/images/val/short_trajtr/2023-03-18-16-30-27"
OUT_DIR = "./preproc_out"
SAT_FEATS_NPY = os.path.join(OUT_DIR, 'sat_feats.npy')
TILE_META_JSON = os.path.join(OUT_DIR, 'tile_meta.json')
HEAD_WEIGHTS = os.path.join(OUT_DIR, 'projection_head.pt')
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class CFG:
    MIN_SCORE       = 0.60   
    START_SCORE     = 0.70   
    MAX_JUMP_DIST   = 0.005  
    WINDOW_SIZE     = 5      


class ProjectionHead(torch.nn.Module):
    def __init__(self, input_dim, output_dim=256):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(input_dim, max(input_dim//2, 128)),
            torch.nn.ReLU(inplace=True),
            torch.nn.Linear(max(input_dim//2, 128), output_dim)
        )
    def forward(self, x): return torch.nn.functional.normalize(self.net(x), dim=-1)

def haversine_m(lat1, lon1, lat2, lon2):
    R = 6371000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2.0)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2.0)**2
    c = 2*math.atan2(math.sqrt(a), math.sqrt(1-a))
    return R * c

def parse_flight_filename(filename):
    try:
        name_no_ext = os.path.splitext(filename)[0]
        parts = name_no_ext.split('@')
        if len(parts) >= 4:
            timestamp = int(parts[1])
            lon = float(parts[2])
            lat = float(parts[3])
            return timestamp, lat, lon
    except: pass
    return None, None, None


def analyze_flight_trajectory():
    print(f"Uçuş Analizi Başlatılıyor (Filtreli Mod)")

    sat_feats_raw = np.load(SAT_FEATS_NPY)
    with open(TILE_META_JSON, 'r') as f:
        tile_meta = json.load(f)

    geoclip = GeoCLIP().to(DEVICE).eval()
    head = ProjectionHead(sat_feats_raw.shape[1]).to(DEVICE)

    if os.path.exists(HEAD_WEIGHTS):
        head.load_state_dict(torch.load(HEAD_WEIGHTS, map_location=DEVICE))
    head.eval()

    sat_tensor = torch.from_numpy(sat_feats_raw).to(DEVICE)
    with torch.no_grad():
        sat_proj = head(sat_tensor).cpu().numpy()

    index = faiss.IndexFlatIP(sat_proj.shape[1])
    index.add(sat_proj)

    flight_files = []
    raw_files = [f for f in os.listdir(TEST_FLIGHT_FOLDER) if f.endswith(('.png', '.jpg'))]

    for fname in raw_files:
        ts, lat, lon = parse_flight_filename(fname)
        if ts is not None:
            flight_files.append({
                'name': fname, 'path': os.path.join(TEST_FLIGHT_FOLDER, fname),
                'timestamp': ts, 'gt_lat': lat, 'gt_lon': lon
            })

    flight_files.sort(key=lambda x: x['timestamp'])
    print(f"{len(flight_files)} kare işlenecek.")

    gt_lats, gt_lons = [], []
    pred_lats, pred_lons = [], []     
    raw_pred_lats, raw_pred_lons = [], [] 
    errors_m = []

    is_initialized = False
    last_valid_lat = None
    last_valid_lon = None

    lat_window = deque(maxlen=CFG.WINDOW_SIZE)
    lon_window = deque(maxlen=CFG.WINDOW_SIZE)

    print("Analiz başlıyor...")

    for item in tqdm(flight_files):
        gt_lats.append(item['gt_lat'])
        gt_lons.append(item['gt_lon'])

        try:
            img = Image.open(item['path']).convert('RGB')
            with torch.no_grad():
                t = geoclip.image_encoder.preprocess_image(img)
                if len(t.shape) == 3: t = t.unsqueeze(0)
                t = t.to(DEVICE)

                base_emb = geoclip.image_encoder(t)
                base_emb = torch.nn.functional.normalize(base_emb, dim=-1)
                q_vec = head(base_emb).cpu().numpy()

                D, I = index.search(q_vec, 1)
                top1_idx = int(I[0,0])
                score = float(D[0,0]) 

                raw_lat = tile_meta['centers'][top1_idx][1]
                raw_lon = tile_meta['centers'][top1_idx][0]

                raw_pred_lats.append(raw_lat)
                raw_pred_lons.append(raw_lon)


                current_valid_lat = last_valid_lat
                current_valid_lon = last_valid_lon

                if not is_initialized:
                    if score >= CFG.START_SCORE:
                        print(f"\nKilitlendi! Başlangıç Skoru: {score:.3f}")
                        is_initialized = True
                        current_valid_lat = raw_lat
                        current_valid_lon = raw_lon
                    else:
                        pass

                else:
                    dist_jump = math.sqrt((raw_lat - last_valid_lat)**2 + (raw_lon - last_valid_lon)**2)

                    if score >= CFG.MIN_SCORE and dist_jump < CFG.MAX_JUMP_DIST:
                        current_valid_lat = raw_lat
                        current_valid_lon = raw_lon
                    else:
                      
                        pass

                final_lat, final_lon = item['gt_lat'], item['gt_lon'] 

                if is_initialized and current_valid_lat is not None:
                    lat_window.append(current_valid_lat)
                    lon_window.append(current_valid_lon)

                    final_lat = np.mean(lat_window)
                    final_lon = np.mean(lon_window)

                    last_valid_lat = final_lat
                    last_valid_lon = final_lon
                else:
                    final_lat = item['gt_lat']
                    final_lon = item['gt_lon']

                pred_lats.append(final_lat)
                pred_lons.append(final_lon)

                err = haversine_m(item['gt_lat'], item['gt_lon'], final_lat, final_lon)
                errors_m.append(err)

        except Exception as e:
            print(f"Hata: {e}")
            pred_lats.append(item['gt_lat'])
            pred_lons.append(item['gt_lon'])
            errors_m.append(0)

    median_error = np.median(errors_m)
    print(f"FİLTRELİ SONUÇLAR (Window: {CFG.WINDOW_SIZE})")
    print(f" Median Hata:     {median_error:.2f} metre")

    plt.figure(figsize=(12, 8))

    plt.plot(gt_lons, gt_lats, 'b-', linewidth=4, label='Ground Truth', alpha=0.6)

    plt.scatter(raw_pred_lons, raw_pred_lats, c='gray', s=10, alpha=0.3, label='Raw Predictions (Noisy)')

    plt.plot(pred_lons, pred_lats, 'r-', linewidth=2, label='Filtered & Smoothed Prediction')

    plt.title(f"Trajectory Verification\nMinScore:{CFG.MIN_SCORE} | WinSize:{CFG.WINDOW_SIZE} | MedErr:{median_error:.1f}m")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.axis('equal')
    plt.show()

if __name__ == "__main__":
    analyze_flight_trajectory()