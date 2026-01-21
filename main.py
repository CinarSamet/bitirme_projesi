import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from tqdm import tqdm
import faiss
import math
import warnings

try:
    from lightglue import LightGlue, SuperPoint
    from lightglue.utils import rbd
    print("LightGlue kütüphanesi bulundu.")
except ImportError:
    print("LightGlue bulunamadı! Lütfen şu komutu çalıştırın: pip install lightglue kornia")

warnings.filterwarnings("ignore")

OUT_DIR = "./v2/preproc_out"

SAT_FEATS_NPY = os.path.join(OUT_DIR, 'sat_feats.npy')
TILE_META_JSON = os.path.join(OUT_DIR, 'tile_meta.json')
UAV_QUERY_JSON = os.path.join(OUT_DIR, 'uav_queries.json')
HEAD_WEIGHTS    = os.path.join(OUT_DIR, 'projection_head.pt')

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
IMG_SIZE = 224

TEST_LIMIT = 100

class ProjectionHead(nn.Module):
    def __init__(self, input_dim, output_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, max(input_dim//2, 128)),
            nn.ReLU(inplace=True),
            nn.Linear(max(input_dim//2, 128), output_dim)
        )
    def forward(self, x): return F.normalize(self.net(x), dim=-1)

from geoclip import GeoCLIP

class GeoCLIPWrapper:
    def __init__(self, device=DEVICE):
        self.device = device
        print("🧠 GeoCLIP yükleniyor...")
        self.model = GeoCLIP().to(self.device).eval()

    @torch.no_grad()
    def encode_batch(self, pil_images):
        tensors = []
        for im in pil_images:
            # GeoCLIP preprocess
            t = self.model.image_encoder.preprocess_image(im)
            if len(t.shape) == 3: t = t.unsqueeze(0)
            tensors.append(t.to(self.device))

        batch = torch.cat(tensors, dim=0)
        emb = self.model.image_encoder(batch)
        emb = F.normalize(emb, dim=-1)
        return emb.cpu().numpy()

class LightGlueReranker:
    def __init__(self, device):
        self.device = device
        print("🔦 LightGlue (SuperPoint + LightGlue) yükleniyor...")
        try:
            # SuperPoint ve LightGlue modellerini yükle
            self.extractor = SuperPoint(max_num_keypoints=2048).eval().to(device)
            self.matcher = LightGlue(features='superpoint').eval().to(device)
            print("Reranker modelleri başarıyla yüklendi.")
        except Exception as e:
            print(f"Model yükleme hatası: {e}")

    def preprocess(self, img_pil):
        # 1. Boyutlandırma (Çok büyük resimler GPU'yu şişirir, çok küçükler detay kaybeder)
        # Uzun kenarı 640 piksel olacak şekilde oranla
        w, h = img_pil.size
        scale = 640 / max(w, h)
        new_w, new_h = int(w * scale), int(h * scale)

        # 2. Resize ve Grayscale Dönüşümü
        # LightGlue SuperPoint genelde Grayscale çalışır.
        img = img_pil.resize((new_w, new_h), Image.BILINEAR).convert('L')

        img_np = np.array(img)
        img_tensor = torch.from_numpy(img_np).float() / 255.0

        # Şekil: (H, W) -> (1, 1, H, W)
        # (Batch, Channel, Height, Width) formatı zorunludur.
        img_tensor = img_tensor.unsqueeze(0).unsqueeze(0)

        return img_tensor.to(self.device)

    @torch.no_grad()
    def rerank(self, query_pil, candidate_paths, top_k):
        # Hata ayıklama için ilk adayda boyutları yazdıralım
        debug_printed = False

        try:
            q_tensor = self.preprocess(query_pil)
            feats_q = self.extractor.extract(q_tensor)
        except Exception as e:
            print(f"Sorgu resmi işleme hatası: {e}")
            return list(range(len(candidate_paths))), [-1]*len(candidate_paths)

        scores = []

        for i, path in enumerate(candidate_paths):
            try:
                cand_pil = Image.open(path) # Convert 'L' preprocess içinde yapılıyor
                c_tensor = self.preprocess(cand_pil)

                # Özellik çıkar
                feats_c = self.extractor.extract(c_tensor)

                # Eşleştir
                matches = self.matcher({'image0': feats_q, 'image1': feats_c})

                # Skor: Yüksek güvenilirlikli eşleşme sayısı
                feats_q_kpts = feats_q['keypoints']
                feats_c_kpts = feats_c['keypoints']

                matches0 = matches['matches0'] # (B, N)

                # -1 olmayanlar geçerli eşleşmedir
                valid_matches = (matches0 > -1).sum().item()
                scores.append(valid_matches)

                # Debug: İlk resim için tensor boyutlarını görelim
                if not debug_printed:
                    # print(f"DEBUG: Q_shape={q_tensor.shape}, C_shape={c_tensor.shape}, Matches={valid_matches}")
                    debug_printed = True

            except Exception as e:
                # Hata neymiş görelim!
                print(f"Rerank Hatası (Dosya: {os.path.basename(path)}): {e}")
                scores.append(-1)

        # Debug: Puanları görelim
        # print(f"DEBUG Scores: {scores}")

        # Sıralama
        sorted_indices = np.argsort(scores)[::-1]
        return sorted_indices, scores


def haversine_m(lat1, lon1, lat2, lon2):
    R = 6371000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2.0)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2.0)**2
    c = 2*math.atan2(math.sqrt(a), math.sqrt(1-a))
    return R * c

def load_data():
    print("Veriler yükleniyor...")
    sat_feats = np.load(SAT_FEATS_NPY)
    with open(TILE_META_JSON, 'r') as f:
        meta = json.load(f)
    with open(UAV_QUERY_JSON, 'r') as f:
        qsplit = json.load(f)
    return sat_feats, meta, qsplit['test']


def run_eval_v3():
    print(f"V3 EVALUATION BAŞLIYOR (LightGlue Reranking: AKTİF)")
    print(f"Cihaz: {DEVICE}")

    sat_feats, meta, test_queries = load_data()

    if TEST_LIMIT is not None:
        print(f"DİKKAT: Test hızı için sadece ilk {TEST_LIMIT} sorgu kullanılacak.")
        test_queries = test_queries[:TEST_LIMIT]

    wrapper = GeoCLIPWrapper(device=DEVICE)

    input_dim = sat_feats.shape[1]
    head_model = ProjectionHead(input_dim).to(DEVICE)
    if os.path.exists(HEAD_WEIGHTS):
        head_model.load_state_dict(torch.load(HEAD_WEIGHTS, map_location=DEVICE))
        print("Eğitilmiş Projection Head ağırlıkları yüklendi.")
    else:
        print("HATA: Eğitilmiş ağırlıklar bulunamadı! Lütfen önce train yapın.")
        return

    head_model.eval()

    reranker = LightGlueReranker(DEVICE)

    print("Uydu veritabanı Projection Head'den geçiriliyor...")
    sat_tensor = torch.from_numpy(sat_feats).to(DEVICE)
    with torch.no_grad():
        sat_proj = head_model(sat_tensor).cpu().numpy()

    d = sat_proj.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(sat_proj)
    print(f"FAISS Index hazır. ({d} dim, {sat_proj.shape[0]} items)")

    centers = meta['centers']
    paths = meta['paths']

    recalls = {1:0, 5:0, 10:0}
    dists = []

    print("Sorgulama başlıyor...")
    pbar = tqdm(test_queries)

    for q in pbar:
        if q['latlon'] is None: continue

        try:
            im = Image.open(q['path']).convert('RGB')
            q_emb = wrapper.encode_batch([im]) 

            q_tensor = torch.from_numpy(q_emb).to(DEVICE)
            with torch.no_grad():
                q_proj = head_model(q_tensor).cpu().numpy()

            TOP_K_POOL = 50
            D, I = index.search(q_proj, TOP_K_POOL)
            candidate_indices = I[0] 


            cand_paths = [paths[int(idx)] for idx in candidate_indices]

            sorted_local_idx, scores = reranker.rerank(im, cand_paths, top_k=TOP_K_POOL)
            print(f"Scores: {scores}")

            final_indices = [candidate_indices[i] for i in sorted_local_idx]

            qlon, qlat = q['latlon']

            for k in [1, 5, 10]:
                current_ids = final_indices[:k]

                is_hit = False
                for idx in current_ids:
                    c = centers[int(idx)]
                    if c:
                        dist = haversine_m(qlat, qlon, c[1], c[0])
                        if dist <= 100.0: 
                            is_hit = True; break

                if is_hit: recalls[k] += 1

            top1_id = final_indices[0]
            c = centers[int(top1_id)]
            if c:
                dist = haversine_m(qlat, qlon, c[1], c[0])
                dists.append(dist)

        except Exception as e:
            pass

    N = max(1, len(dists))
    print(f"V3 DEĞERLENDİRME SONUÇLARI (Test Count: {N})")
    print(f"Recall@1:  %{recalls[1]/N*100:.2f}")
    print(f"Recall@5:  %{recalls[5]/N*100:.2f}")
    print(f"Recall@10: %{recalls[10]/N*100:.2f}")
    print(f"Median Hata: {np.median(dists):.2f} metre")

if __name__ == "__main__":
    run_eval_v3()