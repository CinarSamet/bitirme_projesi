import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import faiss
import random
from geoclip import GeoCLIP

OUT_DIR = "./preproc_out"
SAT_FEATS_NPY = os.path.join(OUT_DIR, 'sat_feats.npy')
TILE_META_JSON = os.path.join(OUT_DIR, 'tile_meta.json')
UAV_QUERY_JSON = os.path.join(OUT_DIR, 'uav_queries.json')
HEAD_WEIGHTS = os.path.join(OUT_DIR, 'projection_head.pt')
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
IMG_SIZE = 224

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
    import math
    R = 6371000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2.0)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2.0)**2
    c = 2*math.atan2(math.sqrt(a), math.sqrt(1-a))
    return R * c


def visualize_matches(num_samples=5):
    print("Veriler ve Model Yükleniyor...")


    with open(TILE_META_JSON, 'r') as f:
        tile_meta = json.load(f)
    with open(UAV_QUERY_JSON, 'r') as f:
        qsplit = json.load(f)
    test_queries = qsplit['test']

    if len(test_queries) == 0:
        print("Test sorgusu bulunamadı!")
        return

    sat_feats_raw = np.load(SAT_FEATS_NPY)

    # GeoCLIP
    geoclip = GeoCLIP().to(DEVICE)
    geoclip.eval()

    input_dim = sat_feats_raw.shape[1]
    head = ProjectionHead(input_dim).to(DEVICE)

    if os.path.exists(HEAD_WEIGHTS):
        head.load_state_dict(torch.load(HEAD_WEIGHTS, map_location=DEVICE))
        print("Eğitilmiş Projection Head yüklendi.")
    else:
        print("DİKKAT: Eğitilmiş ağırlık bulunamadı! Rastgele ağırlıklar kullanılıyor.")

    head.eval()

    print("Uydu veritabanı Projection Head ile işleniyor...")
    sat_tensor = torch.from_numpy(sat_feats_raw).to(DEVICE)
    with torch.no_grad():
        sat_proj = head(sat_tensor).cpu().numpy()

    # FAISS Index Oluştur
    d = sat_proj.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(sat_proj)
    print("Index hazır.")

    samples = random.sample(test_queries, min(num_samples, len(test_queries)))

    print(f"\n{len(samples)} adet rastgele test sonucu gösteriliyor...\n")

    for i, query in enumerate(samples):
        q_path = query['path']
        try:
            q_img_pil = Image.open(q_path).convert('RGB')
        except:
            continue

        with torch.no_grad():
            t = geoclip.image_encoder.preprocess_image(q_img_pil)

            if len(t.shape) == 3:
                t = t.unsqueeze(0)

            t = t.to(DEVICE)
            base_emb = geoclip.image_encoder(t)
            base_emb = torch.nn.functional.normalize(base_emb, dim=-1) 
            q_vec = head(base_emb).cpu().numpy()

        D, I = index.search(q_vec, 3)
        top1_idx = I[0, 0]

        pred_center = tile_meta['centers'][top1_idx]
        gt_latlon = query['latlon']

        dist_error = -1
        if gt_latlon and pred_center:
            qlon, qlat = gt_latlon
            plon, plat = pred_center
            dist_error = haversine_m(qlat, qlon, plat, plon)

        fig, axes = plt.subplots(1, 4, figsize=(20, 5))

        axes[0].imshow(q_img_pil)
        axes[0].set_title(f"Sorgu (Drone)\nLat: {qlat:.4f}, Lon: {qlon:.4f}")
        axes[0].axis('off')

        for rank in range(3):
            idx = I[0, rank]
            score = D[0, rank]

            match_path = tile_meta['paths'][idx]
            match_center = tile_meta['centers'][idx]

            try:
                m_img = Image.open(match_path).convert('RGB')
            except:
                m_img = Image.new('RGB', (224, 224), (128, 128, 128))

            axes[rank+1].imshow(m_img)

            dist_to_gt = -1
            if gt_latlon and match_center:
                mlon, mlat = match_center
                dist_to_gt = haversine_m(qlat, qlon, mlat, mlon)

            color = 'green' if dist_to_gt < 50 else 'red' 
            title_text = f"Tahmin #{rank+1}\nSkor: {score:.3f}\nHata: {dist_to_gt:.1f}m"

            axes[rank+1].set_title(title_text, color=color, fontweight='bold')
            axes[rank+1].axis('off')

            for spine in axes[rank+1].spines.values():
                spine.set_edgecolor(color)
                spine.set_linewidth(3)

        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    visualize_matches(num_samples=5)