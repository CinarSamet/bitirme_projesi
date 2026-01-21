import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from geoclip import GeoCLIP
from PIL import Image
import os
import numpy as np
from tqdm import tqdm
import random
import math

QUERY_ROOT_PATH = "/home/blitzkrieg/Desktop/aerialvl/images/vpr/query_images"
TRAIN_FOLDERS = ["query_images_1", "query_images_2", "query_images_3"]
TRAIN_MAP_PATH = "/home/blitzkrieg/Desktop/aerialvl/images/vpr/map_database"
KABUL_EDILEN_LEVELLER = ["level_1", "level_2", "level_3"]

BATCH_SIZE = 16
EPOCHS = 20
LEARNING_RATE = 1e-5 
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

class AerialTripletDataset(Dataset):
    def __init__(self, query_root, train_folders, map_path):
        self.map_files = []
        self.map_coords = []
        self.triplets = [] 
        
        print(f"Harita Veritabanı Taranıyor...")
        for root, dirs, files in os.walk(map_path):
            if not any(lvl in root for lvl in KABUL_EDILEN_LEVELLER): continue
            for f in files:
                if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                    path = os.path.join(root, f)
                    coords = parse_filename(f, is_map_file=True)
                    if coords:
                        self.map_files.append(path)
                        self.map_coords.append(coords)
        print(f"{len(self.map_files)} harita parçası yüklendi.")

        temp_queries = []
        for folder_name in train_folders:
            full_path = os.path.join(query_root, folder_name)
            if not os.path.exists(full_path): continue
            for root, dirs, files in os.walk(full_path):
                for f in files:
                    if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                        temp_queries.append(os.path.join(root, f))
        print(f"{len(temp_queries)} eğitim sorgusu bulundu.")

        print("Tripletler oluşturuluyor (Mining)...")
        for q_path in tqdm(temp_queries):
            q_coords = parse_filename(os.path.basename(q_path), is_map_file=False)
            if not q_coords: continue
            
            best_dist = float('inf')
            best_idx = -1
            
            for i, m_coords in enumerate(self.map_coords):
                if abs(q_coords[0] - m_coords[0]) > 0.02 or abs(q_coords[1] - m_coords[1]) > 0.02:
                    continue
                dist = haversine(q_coords[0], q_coords[1], m_coords[0], m_coords[1])
                if dist < best_dist:
                    best_dist = dist
                    best_idx = i
            
            if best_dist < 100 and best_idx != -1:
                self.triplets.append((q_path, self.map_files[best_idx]))

        print(f"EĞİTİM SETİ HAZIR: {len(self.triplets)} triplet.")

    def __len__(self):
        return len(self.triplets)

    def __getitem__(self, idx):
        anchor_path, positive_path = self.triplets[idx]
        
        negative_idx = random.randint(0, len(self.map_files) - 1)
        while self.map_files[negative_idx] == positive_path:
             negative_idx = random.randint(0, len(self.map_files) - 1)
        negative_path = self.map_files[negative_idx]
        
        try:
            anchor_img = Image.open(anchor_path).convert("RGB")
            pos_img = Image.open(positive_path).convert("RGB")
            neg_img = Image.open(negative_path).convert("RGB")
            return anchor_img, pos_img, neg_img
        except:
            return self.__getitem__(random.randint(0, len(self.triplets)-1))

def custom_collate_fn(batch):
    try:
        anchors = [item[0] for item in batch]
        positives = [item[1] for item in batch]
        negatives = [item[2] for item in batch]
        return anchors, positives, negatives
    except Exception as e:
        print(f"Collate Hatası: {e}")
        return [], [], []

def train():
    print("EĞİTİM BAŞLIYOR...")
    
    model = GeoCLIP().to(DEVICE)
    for param in model.location_encoder.parameters():
        param.requires_grad = False
    model.image_encoder.train()
    
    dataset = AerialTripletDataset(QUERY_ROOT_PATH, TRAIN_FOLDERS, TRAIN_MAP_PATH)
    if len(dataset) == 0:
        print("HATA: Veri seti boş!")
        return

    dataloader = DataLoader(
        dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=True, 
        num_workers=4, 
        collate_fn=custom_collate_fn
    )
    
    criterion = nn.TripletMarginLoss(margin=1.0, p=2)
    optimizer = optim.Adam(model.image_encoder.parameters(), lr=LEARNING_RATE)
    
    for epoch in range(EPOCHS):
        total_loss = 0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        
        for batch_idx, batch_data in enumerate(pbar):
            try:
                if len(batch_data) != 3: continue
                anchor_raw, pos_raw, neg_raw = batch_data
                
                anchors = torch.stack([
                    model.image_encoder.preprocess_image(img).squeeze(0) 
                    for img in anchor_raw
                ]).to(DEVICE)
                
                positives = torch.stack([
                    model.image_encoder.preprocess_image(img).squeeze(0) 
                    for img in pos_raw
                ]).to(DEVICE)
                
                negatives = torch.stack([
                    model.image_encoder.preprocess_image(img).squeeze(0) 
                    for img in neg_raw
                ]).to(DEVICE)
                
                optimizer.zero_grad()
                
                a_emb = model.image_encoder(anchors)
                p_emb = model.image_encoder(positives)
                n_emb = model.image_encoder(negatives)
                
                loss = criterion(a_emb, p_emb, n_emb)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                pbar.set_postfix({'loss': loss.item()})
                
            except Exception as e:
                print(f"Batch Error: {e}")
                continue

        if len(dataloader) > 0:
            avg_loss = total_loss / len(dataloader)
            print(f"Epoch {epoch+1} Bitti. Ort. Loss: {avg_loss:.4f}")
            torch.save(model.state_dict(), f"calisanbest{epoch+1}.pth")

if __name__ == "__main__":
    train()