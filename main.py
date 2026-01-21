import os, sys, json, argparse, math
from pathlib import Path
from PIL import Image
import numpy as np
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import faiss
import re
from scipy.spatial import KDTree
import gc

gc.collect()

torch.cuda.empty_cache()

QUERY_ROOT_PATH = "/home/blitzkrieg/Desktop/aerialvl/images/vpr/query_images"
TRAIN_MAP_PATH = "/home/blitzkrieg/Desktop/aerialvl/images/vpr/map_database"
TRAIN_FOLDERS = ["query_images_1", "query_images_2", "query_images_3"]
KABUL_EDILEN_LEVELLER = ["level_1", "level_2", "level_3"]
OUT_DIR = "./preproc_out"
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

DEFAULT_IMG_SIZE = 224
DEFAULT_BATCH_SIZE = 32

FAISS_INDEX_PATH = os.path.join(OUT_DIR, 'faiss.index')
SAT_FEATS_NPY = os.path.join(OUT_DIR, 'sat_feats.npy')
TILE_META_JSON = os.path.join(OUT_DIR, 'tile_meta.json')
UAV_QUERY_JSON = os.path.join(OUT_DIR, 'uav_queries.json')
UAV_TRAIN_FEATS_NPY = os.path.join(OUT_DIR, 'uav_train_feats.npy')

HEAD_DIM = 256
EPOCHS = 12
LR_HEAD = 1e-4
TEMP = 0.07
POS_RADIUS_M = 50.0

def parse_tile_bbox_from_name(name: str):
    nums = re.findall(r"-?\d+\.\d+", name)
    if len(nums) >= 4:
        lon1, lat1, lon2, lat2 = map(float, nums[:4])
        return (lon1, lat1, lon2, lat2)
    return None

def bbox_center(bbox):
    lon1, lat1, lon2, lat2 = bbox
    return ((lon1 + lon2) / 2.0, (lat1 + lat2) / 2.0)

def parse_frame_lonlat_from_name(name: str):
    nums = re.findall(r"-?\d+\.\d+", name)
    if len(nums) >= 2:
        lon, lat = map(float, nums[-2:])
        return (lon, lat)
    return None

def haversine_m(lat1, lon1, lat2, lon2):
    R = 6371000.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2.0)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2.0)**2
    c = 2*math.atan2(math.sqrt(a), math.sqrt(1-a))
    return R * c

from geoclip import GeoCLIP

class GeoCLIPWrapper:
    def __init__(self, model_weights_path=None, device=DEVICE):
        self.device = device
        print(f"Loading GeoCLIP on {self.device}...")
        self.model = GeoCLIP()
        if model_weights_path is not None and os.path.exists(model_weights_path):
            state = torch.load(model_weights_path, map_location='cpu')
            self.model.load_state_dict(state)
        self.model.to(self.device)
        self.model.eval()

        if not hasattr(self.model, 'image_encoder'):
            raise RuntimeError('GeoCLIP model lacks image_encoder attribute')

    def preprocess_image(self, pil_img):
        if pil_img.mode != 'RGB':
            pil_img = pil_img.convert('RGB')
        t = self.model.image_encoder.preprocess_image(pil_img)
        if len(t.shape) == 3:
            t = t.unsqueeze(0)
        return t.to(self.device)

    @torch.no_grad()
    def encode_batch(self, pil_images, img_size):
        tensors = []
        for im in pil_images:
            if im.size != (img_size, img_size):
                im = im.resize((img_size, img_size), Image.BILINEAR)
            t = self.preprocess_image(im)
            tensors.append(t)

        if len(tensors) == 0:
            return np.array([])

        batch = torch.cat(tensors, dim=0)
        emb = self.model.image_encoder(batch)
        emb = emb.cpu().numpy()
        norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-10
        emb = emb / norms
        return emb

def gather_satellite_tiles(map_root):
    tiles = []
    map_root = Path(map_root)
    if not map_root.exists():
        print(f"Warning: Map root {map_root} does not exist.")
        return []

    for level in os.listdir(map_root):
        if level not in KABUL_EDILEN_LEVELLER:
            continue
        level_dir = map_root / level
        for root, _, files in os.walk(level_dir):
            for f in files:
                if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff')):
                    full = Path(root) / f
                    bbox = parse_tile_bbox_from_name(f)
                    center = bbox_center(bbox) if bbox is not None else None
                    if center: # Center bilgisi olmayanları atla
                        tiles.append({'path': str(full), 'name': f, 'bbox': bbox, 'center': center, 'level': level})
    return tiles

def build_satellite_index(tiles, wrapper: GeoCLIPWrapper, out_dir, batch_size, img_size):
    os.makedirs(out_dir, exist_ok=True)
    feats_list = []
    meta = {'names': [], 'centers': [], 'paths': [], 'levels': []}

    print(f"Encoding {len(tiles)} satellite tiles...")
    for i in tqdm(range(0, len(tiles), batch_size)):
        batch = tiles[i:i+batch_size]
        imgs = []
        valid_batch_indices = []

        for idx, t in enumerate(batch):
            try:
                im = Image.open(t['path']).convert('RGB')
                imgs.append(im)
                valid_batch_indices.append(idx)
            except Exception as e:
                print(f"Error reading {t['path']}: {e}")

        if not imgs: continue

        feats = wrapper.encode_batch(imgs, img_size=img_size)
        feats_list.append(feats)

        for idx in valid_batch_indices:
            t = batch[idx]
            meta['names'].append(t['name'])
            meta['centers'].append(t['center'])
            meta['paths'].append(t['path'])
            meta['levels'].append(t['level'])

    if not feats_list:
        raise RuntimeError("No satellite features extracted.")

    feats = np.vstack(feats_list).astype('float32')
    d = feats.shape[1]

    index = faiss.IndexFlatIP(d)
    index.add(feats)
    faiss.write_index(index, FAISS_INDEX_PATH)
    np.save(SAT_FEATS_NPY, feats)
    with open(TILE_META_JSON, 'w') as f:
        json.dump(meta, f)

    print(f"Saved {feats.shape[0]} satellite embeddings (dim={d}) and index to {out_dir}")
    return feats, meta

def gather_queries(query_root):
    qroot = Path(query_root)
    queries = []
    if not qroot.exists():
        print(f"Warning: Query root {qroot} does not exist.")
        return []

    for root, dirs, files in os.walk(qroot):
        for f in files:
            if f.lower().endswith(('.png','.jpg','.jpeg')):
                p = Path(root)/f
                latlon = parse_frame_lonlat_from_name(f)
                folder = Path(root).name
                if latlon: 
                    queries.append({'path': str(p), 'name': f, 'latlon': latlon, 'folder': folder})
    return queries

def split_queries(queries):
    train_q = [q for q in queries if q['folder'] in TRAIN_FOLDERS]
    test_q = [q for q in queries if q['folder'] not in TRAIN_FOLDERS]
    print(f"Train queries: {len(train_q)}, Test queries: {len(test_q)}")
    return train_q, test_q

def precompute_train_queries(train_queries, wrapper, batch_size, img_size):
    print("Pre-computing training query embeddings...")

    valid_feats_list = []
    valid_train_queries = [] 
    temp_imgs = []
    temp_meta = []

    for q in tqdm(train_queries, desc="Encoding Queries"):
        try:
            im = Image.open(q['path']).convert('RGB')
            temp_imgs.append(im)
            temp_meta.append(q)

            if len(temp_imgs) >= batch_size:
                feats = wrapper.encode_batch(temp_imgs, img_size=img_size)
                valid_feats_list.append(feats)
                valid_train_queries.extend(temp_meta)

                temp_imgs = []
                temp_meta = []

        except Exception as e:
            print(f"SKIPPED Corrupt Image: {q['path']} - Error: {e}")
            continue

    if len(temp_imgs) > 0:
        feats = wrapper.encode_batch(temp_imgs, img_size=img_size)
        valid_feats_list.append(feats)
        valid_train_queries.extend(temp_meta)

    if len(valid_feats_list) > 0:
        all_feats = np.vstack(valid_feats_list).astype('float32')

        np.save(UAV_TRAIN_FEATS_NPY, all_feats)
        print(f"Saved {all_feats.shape[0]} valid training features.")
        return all_feats, valid_train_queries

    return None, []

class AerialVLEmbeddingDataset(Dataset):
    def __init__(self, train_queries, train_feats, tile_meta, sat_feats, pos_radius_m=POS_RADIUS_M):
        self.queries = train_queries
        self.q_feats = train_feats
        self.sat_feats = sat_feats
        self.tile_meta = tile_meta
        self.pos_radius_m = pos_radius_m

        coords = np.array(tile_meta['centers'])
        self.tree = KDTree(coords)
        self.coords = coords

    def __len__(self):
        return len(self.queries)

    def __getitem__(self, idx):
        q = self.queries[idx]
        q_vec = self.q_feats[idx]

        qlon, qlat = q['latlon']

        indices = self.tree.query_ball_point([qlon, qlat], r=0.01)

        best_d = 1e12
        pos_idx = -1

        if indices:
            for i in indices:
                lon_c, lat_c = self.coords[i]
                d = haversine_m(qlat, qlon, lat_c, lon_c)
                if d < best_d:
                    best_d = d
                    pos_idx = i

            if best_d > self.pos_radius_m:
                pos_idx = -1

        return {'q_emb': q_vec.astype('float32'), 'pos_idx': int(pos_idx)}

class ProjectionHead(nn.Module):
    def __init__(self, input_dim, output_dim=HEAD_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, max(input_dim//2, 128)),
            nn.ReLU(inplace=True),
            nn.Linear(max(input_dim//2, 128), output_dim)
        )
    def forward(self, x): return F.normalize(self.net(x), dim=-1)

def train_head(train_q, tile_meta, sat_feats, epochs=EPOCHS, batch_size=DEFAULT_BATCH_SIZE):
    if not os.path.exists(UAV_TRAIN_FEATS_NPY):
        print("Training features not found. Run preprocess phase.")
        return None
    train_feats = np.load(UAV_TRAIN_FEATS_NPY)

    ds = AerialVLEmbeddingDataset(train_q, train_feats, tile_meta, sat_feats)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=False)

    input_dim = sat_feats.shape[1]
    head = ProjectionHead(input_dim).to(DEVICE)
    opt = torch.optim.AdamW(head.parameters(), lr=LR_HEAD, weight_decay=1e-4)

    print("Training Projection Head...")
    for ep in range(epochs):
        head.train()
        pbar = tqdm(dl, desc=f"Epoch {ep+1}/{epochs}")
        total_loss = 0.0
        n_steps = 0

        for batch in pbar:
            q_embs = batch['q_emb'].to(DEVICE)
            pos_idxs = batch['pos_idx']

            valid_mask = (pos_idxs != -1)
            if not valid_mask.any():
                continue

            q_embs = q_embs[valid_mask]
            valid_pos_idxs = pos_idxs[valid_mask].long()
            pos_embs = torch.from_numpy(sat_feats).to(DEVICE)[valid_pos_idxs] 

            q_proj = head(q_embs)
            pos_proj = head(pos_embs)

            logits = torch.matmul(q_proj, pos_proj.T) / TEMP
            labels = torch.arange(len(q_proj), device=DEVICE)

            loss = F.cross_entropy(logits, labels)

            opt.zero_grad()
            loss.backward()
            opt.step()

            total_loss += loss.item()
            n_steps += 1
            pbar.set_postfix({'loss': total_loss / n_steps})

    os.makedirs(OUT_DIR, exist_ok=True)
    save_path = os.path.join(OUT_DIR, 'projection_head.pt')
    torch.save(head.state_dict(), save_path)
    print('Saved head weights to', save_path)
    return head

def load_index_and_meta():
    if not os.path.exists(FAISS_INDEX_PATH):
        raise RuntimeError('FAISS index not found, run build_index first')
    index = faiss.read_index(FAISS_INDEX_PATH)
    sat_feats = np.load(SAT_FEATS_NPY)
    with open(TILE_META_JSON,'r') as f:
        meta = json.load(f)
    return index, sat_feats, meta

@torch.no_grad()
def evaluate_retrieval(test_queries, wrapper: GeoCLIPWrapper, head_model, topk=(1,5,10), img_size=DEFAULT_IMG_SIZE):
    index, sat_feats, meta = load_index_and_meta()

    print("Projecting satellite database with trained head...")
    sat_tensor = torch.from_numpy(sat_feats).to(DEVICE)
    head_model.eval()
    proj_sat = head_model(sat_tensor).cpu().numpy()

    d = proj_sat.shape[1]
    res_index = faiss.IndexFlatIP(d)
    res_index.add(proj_sat)

    centers = meta['centers']
    recalls = {k:0 for k in topk}
    dists = []
    Nq = 0

    for q in tqdm(test_queries, desc='Eval queries'):
        if q['latlon'] is None: continue
        Nq += 1

        im = Image.open(q['path']).convert('RGB')

        q_base_emb = wrapper.encode_batch([im], img_size=img_size) 

        q_tensor = torch.from_numpy(q_base_emb).to(DEVICE)
        q_proj = head_model(q_tensor).cpu().numpy()

        D, I = res_index.search(q_proj, max(topk))

        qlon, qlat = q['latlon']
        for k in topk:
            ids = I[0,:k]
            ok = False
            for idx in ids:
                center = centers[int(idx)]
                if center is None: continue
                lon_c, lat_c = center
                dist = haversine_m(qlat, qlon, lat_c, lon_c)
                if dist <= 100.0: 
                    ok = True; break
            if ok: recalls[k] += 1

        top1 = int(I[0,0])
        center = centers[top1]
        if center:
            lon_c, lat_c = center
            d = haversine_m(qlat, qlon, lat_c, lon_c)
            dists.append(d)

    results = {}
    for k in topk:
        results[f'Recall@{k}'] = recalls[k] / max(1, Nq)
    results['median_dist'] = float(np.median(dists)) if len(dists)>0 else -1.0
    results['num_queries'] = Nq
    return results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', type=str, choices=['preprocess','train','eval','all'], default='all')
    parser.add_argument('--model_weights', type=str, default=None)
    parser.add_argument('--img_size', type=int, default=DEFAULT_IMG_SIZE)
    parser.add_argument('--batch_size', type=int, default=DEFAULT_BATCH_SIZE)
    args = parser.parse_args(args=[])

    wrapper = None
    if args.phase in ('preprocess', 'eval', 'all'):
        wrapper = GeoCLIPWrapper(model_weights_path=args.model_weights, device=DEVICE)

    if args.phase in ('preprocess','all'):
        print('\n--- Phase: Preprocess ---')
        tiles = gather_satellite_tiles(TRAIN_MAP_PATH)
        if tiles:
            feats, meta = build_satellite_index(tiles, wrapper, OUT_DIR, args.batch_size, args.img_size)

        print("Gathering queries...")
        queries = gather_queries(QUERY_ROOT_PATH)

        if queries:
            train_q_raw, test_q = split_queries(queries)

            train_feats, train_q_clean = precompute_train_queries(train_q_raw, wrapper, args.batch_size, args.img_size)

            if train_q_clean:
                print(f"Saving query metadata. Original: {len(train_q_raw)} -> Cleaned: {len(train_q_clean)}")
                with open(UAV_QUERY_JSON, 'w') as f:
                    json.dump({'train': train_q_clean, 'test': test_q}, f)
            else:
                print("No valid training queries found!")

    head_model = None
    if args.phase in ('train','all'):
        print('--- Phase: Train ---')
        if not os.path.exists(SAT_FEATS_NPY) or not os.path.exists(TILE_META_JSON):
            print("Missing satellite data. Run preprocess.")
            return

        with open(TILE_META_JSON,'r') as f: tile_meta = json.load(f)
        with open(UAV_QUERY_JSON,'r') as f: qsplit = json.load(f)

        sat_feats = np.load(SAT_FEATS_NPY)
        train_q = qsplit['train']

        head_model = train_head(train_q, tile_meta, sat_feats, epochs=EPOCHS, batch_size=args.batch_size)

    if args.phase in ('eval','all'):
        print('Phase: Eval')
        if head_model is None:
            sat_feats = np.load(SAT_FEATS_NPY) 
            head_model = ProjectionHead(sat_feats.shape[1]).to(DEVICE)
            path = os.path.join(OUT_DIR, 'projection_head.pt')
            if os.path.exists(path):
                head_model.load_state_dict(torch.load(path, map_location=DEVICE))
                print("Loaded trained head weights.")
            else:
                print("Warning: No trained head weights found. Evaluating with random init (or change code to skip head).")

        with open(UAV_QUERY_JSON,'r') as f: qsplit = json.load(f)
        test_q = qsplit['test']

        if wrapper is None:
             wrapper = GeoCLIPWrapper(model_weights_path=args.model_weights, device=DEVICE)

        results = evaluate_retrieval(test_q, wrapper, head_model, img_size=args.img_size)
        print('Evaluation results:', json.dumps(results, indent=2))

if __name__ == '__main__':
    main()