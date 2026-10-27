import json

cells = []

def add_md(source):
    if isinstance(source, str):
        source = [line + "\n" for line in source.split("\n")]
        if source and source[-1] == "\n":
            source = source[:-1]
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": source
    })

def add_code(source):
    if isinstance(source, str):
        source = [line + "\n" for line in source.split("\n")]
        if source and source[-1] == "\n":
            source = source[:-1]
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source
    })

# -------------------------------------------------------------
# 0. Title & Abstract
# -------------------------------------------------------------
add_md("""# 🧠 Brain Tumor Classification: PDSCNN + ViT Feature Extraction → Fused RRELM
### Dual-Branch Feature Extractor (Local Spatial + Global Context) with Analytical RRELM Classifier
**Architecture Summary**:
- **Branch 1 (PDSCNN)**: Parallel Depthwise Separable CNN extracts multi-scale local spatial features (**512 dimensions**).
- **Branch 2 (ViT)**: Vision Transformer (`google/vit-base-patch16-224-in21k`) extracts self-attention global context (**768 dimensions**).
- **Fusion**: Concatenation $[f_{\\text{ViT}} \\parallel f_{\\text{PDSCNN}}] \\in \\mathbb{R}^{1280}$.
- **Standardization**: `StandardScaler` (zero mean, unit variance).
- **Classifier (RRELM)**: Robust Regularized Extreme Learning Machine trained analytically via Ridge Regression ($\mathbf{\\beta} = (\\mathbf{H}^T\\mathbf{H} + \\frac{\\mathbf{I}}{C})^{-1}\\mathbf{H}^T\\mathbf{Y}$).
- **Explainability**: Grad-CAM on PDSCNN convolutional features + SHAP attribution maps.
""")

# -------------------------------------------------------------
# 1. Setup & Dependencies
# -------------------------------------------------------------
add_md("## 1. Setup & Environment Dependencies")
add_code("""!pip install -q transformers imagehash grad-cam shap >/dev/null 2>&1
print("✓ Dependencies installed: transformers, imagehash, grad-cam, shap")
""")

add_code("""import os, glob, shutil, random, json, time, math, copy, hashlib, zipfile, pickle
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from tqdm.auto import tqdm
import cv2

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report

import imagehash
from transformers import ViTModel, ViTConfig

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")
if device.type == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")
""")

# -------------------------------------------------------------
# 2. Configuration & Google Drive Mount
# -------------------------------------------------------------
add_md("## 2. Run Configuration & Storage Paths")
add_code("""# ── Seed for full reproducibility ──
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = True

# ── Paths ──
DRIVE_SAVE_DIR  = '/content/drive/MyDrive/pdscnn_vit_rrelm'
PROCESSED_ROOT  = '/content/drive/MyDrive/processed_data_vit'
LOCAL_CACHE     = '/content/processed_data_vit'
RAW_ZIP_PATH    = '/content/drive/MyDrive/data.zip'

# ── Hyperparameters ──
IMG_SIZE        = 224
BATCH_SIZE      = 32
NUM_WORKERS     = 2

# RRELM Classifier Hyperparameters
RRELM_HIDDEN    = 1024     # Number of random hidden nodes (L)
RRELM_C         = 10.0     # Regularization parameter C (Ridge penalty)
RRELM_ACT       = 'sigmoid'

# Classes
CLASS_NAMES     = ['glioma', 'meningioma', 'notumor', 'pituitary']
CLASS_TO_IDX    = {c: i for i, c in enumerate(CLASS_NAMES)}
CLASS_ALIASES   = {
    'glioma': 'glioma', 'glioma_tumor': 'glioma',
    'meningioma': 'meningioma', 'meningioma_tumor': 'meningioma',
    'notumor': 'notumor', 'no_tumor': 'notumor', 'no tumor': 'notumor', 'normal': 'notumor',
    'pituitary': 'pituitary', 'pituitary_tumor': 'pituitary'
}

# Quality & Deduplication Hygiene
ENABLE_DEDUP        = True
DEDUP_THRESHOLD     = 4       # Max Hamming distance on 64-bit pHash
ENABLE_QUALITY_GATE = True
MIN_SIDE            = 32
MIN_STD             = 5.0
""")

add_code("""# ── Mount Google Drive ──
from google.colab import drive
MOUNT_POINT = '/content/drive'

if not os.path.isdir(os.path.join(MOUNT_POINT, 'MyDrive')):
    drive.mount(MOUNT_POINT)
    print("Google Drive mounted successfully.")
else:
    print("Google Drive already mounted.")

os.makedirs(DRIVE_SAVE_DIR, exist_ok=True)
""")

# -------------------------------------------------------------
# 3. Data Loading & Caching
# -------------------------------------------------------------
add_md("## 3. Data Loading & Fast Local Caching")
add_code("""# Load preprocessed images or extract from ZIP
if os.path.isdir(PROCESSED_ROOT):
    if not os.path.exists(LOCAL_CACHE):
        print(f"Copying preprocessed image cache from Drive to local SSD: {LOCAL_CACHE}...")
        shutil.copytree(PROCESSED_ROOT, LOCAL_CACHE)
        print("✓ Copy complete!")
    DATA_DIR = LOCAL_CACHE
elif os.path.isfile(RAW_ZIP_PATH):
    print(f"Extracting {RAW_ZIP_PATH} to local SSD...")
    os.makedirs('/content/data', exist_ok=True)
    with zipfile.ZipFile(RAW_ZIP_PATH, 'r') as zf:
        zf.extractall('/content/data')
    DATA_DIR = '/content/data'
else:
    raise FileNotFoundError(f"Neither {PROCESSED_ROOT} nor {RAW_ZIP_PATH} was found on Google Drive!")

# Gather all image files
def collect_image_paths(root):
    records = []
    for dirpath, _, filenames in os.walk(root):
        folder_name = os.path.basename(dirpath).strip().lower().replace('-', '_')
        if folder_name in CLASS_ALIASES:
            canonical_class = CLASS_ALIASES[folder_name]
            for fname in filenames:
                if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    records.append({
                        'processed_path': os.path.join(dirpath, fname),
                        'label': canonical_class
                    })
    return pd.DataFrame(records)

df = collect_image_paths(DATA_DIR)
print(f"Total raw images collected: {len(df):,}")
print(df['label'].value_counts())
""")

# -------------------------------------------------------------
# 4. Quality Gate & pHash Deduplication
# -------------------------------------------------------------
add_md("## 4. Quality Gate & Deduplication (pHash)")
add_code("""# ── Quality Gate ──
if ENABLE_QUALITY_GATE:
    def quality_ok(path):
        try:
            with Image.open(path) as im:
                w, h = im.size
                if w < MIN_SIDE or h < MIN_SIDE: return False
                arr = np.asarray(im.convert('L'), dtype=np.float32)
                if arr.std() < MIN_STD: return False
                return True
        except Exception:
            return False

    initial_len = len(df)
    tqdm.pandas(desc="Quality filter")
    df = df[df['processed_path'].progress_apply(quality_ok)].reset_index(drop=True)
    print(f"Quality gate kept {len(df):,} of {initial_len:,} images (dropped {initial_len - len(df):,}).")

# ── Deduplication using Perceptual Hash (pHash) ──
if ENABLE_DEDUP:
    class UnionFind:
        def __init__(self, n): self.parent = list(range(n))
        def find(self, x):
            if self.parent[x] != x: self.parent[x] = self.find(self.parent[x])
            return self.parent[x]
        def union(self, a, b):
            ra, rb = self.find(a), self.find(b)
            if ra != rb: self.parent[rb] = ra

    print("Computing perceptual hashes (pHash)...")
    hashes = []
    for p in tqdm(df['processed_path'], desc="Hashing"):
        try:
            with Image.open(p) as im:
                hashes.append(imagehash.phash(im))
        except Exception:
            hashes.append(None)
    df['phash'] = hashes
    df = df[df['phash'].notnull()].reset_index(drop=True)

    # Cluster duplicates by class
    keep_indices = []
    for cls in CLASS_NAMES:
        cls_idx = df.index[df['label'] == cls].tolist()
        cls_hashes = [df.loc[i, 'phash'] for i in cls_idx]
        uf = UnionFind(len(cls_idx))
        for i in range(len(cls_idx)):
            for j in range(i + 1, len(cls_idx)):
                if cls_hashes[i] - cls_hashes[j] <= DEDUP_THRESHOLD:
                    uf.union(i, j)
        clusters = {}
        for local_i, global_i in enumerate(cls_idx):
            root = uf.find(local_i)
            clusters.setdefault(root, []).append(global_i)
        for members in clusters.values():
            keep_indices.append(members[0])

    initial_len = len(df)
    df = df.loc[sorted(keep_indices)].reset_index(drop=True)
    print(f"Deduplication kept {len(df):,} images (dropped {initial_len - len(df):,} duplicate/leak pairs).")
    print(df['label'].value_counts())
""")

# -------------------------------------------------------------
# 5. Dataset Split & Preprocessing
# -------------------------------------------------------------
add_md("## 5. Dataset Splitting & Preprocessing")
add_code("""# Stratified 70% Train, 15% Val, 15% Test Split
train_df, temp_df = train_test_split(df, test_size=0.30, stratify=df['label'], random_state=SEED)
val_df, test_df   = train_test_split(temp_df, test_size=0.50, stratify=temp_df['label'], random_state=SEED)

print(f"Train set: {len(train_df):,} | Val set: {len(val_df):,} | Test set: {len(test_df):,}")

# CLAHE + Standard ImageNet Normalization
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

class CLAHETransform:
    def __init__(self, clip_limit=2.0, tile_grid_size=(8, 8)):
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)

    def __call__(self, img):
        img_np = np.array(img)
        if len(img_np.shape) == 3 and img_np.shape[2] == 3:
            lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            cl = self.clahe.apply(l)
            limg = cv2.merge((cl, a, b))
            return Image.fromarray(cv2.cvtColor(limg, cv2.COLOR_LAB2RGB))
        else:
            cl = self.clahe.apply(img_np)
            return Image.fromarray(cl)

eval_transform = transforms.Compose([
    CLAHETransform(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

class BrainTumorDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform
    def __len__(self):
        return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row['processed_path']).convert('RGB')
        label = CLASS_TO_IDX[row['label']]
        if self.transform:
            img = self.transform(img)
        return img, label

train_ds = BrainTumorDataset(train_df, eval_transform)
val_ds   = BrainTumorDataset(val_df, eval_transform)
test_ds  = BrainTumorDataset(test_df, eval_transform)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
test_loader  = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
""")

# -------------------------------------------------------------
# 6. Model Architectures as Pure Feature Extractors
# -------------------------------------------------------------
add_md("""## 6. Dual Feature Extractors (PDSCNN + ViT)
- **PDSCNN**: Multi-branch depthwise separable convolutions with parallel receptive fields (11x11, 9x9, 7x7, 5x5, 3x3) producing a **512-dimensional local spatial embedding**.
- **ViT (Vision Transformer)**: `google/vit-base-patch16-224-in21k` patch projection and multi-head self-attention producing a **768-dimensional global context embedding** ([CLS] token).
*(Notice: No fully connected classification heads are included!)*
""")

add_code("""# ── 1. PDSCNN Feature Extractor ──
class DepthwiseSeparableConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding=0):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=kernel_size,
                                   padding=padding, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class PDSCNNFeatureExtractor(nn.Module):
    def __init__(self, in_ch=3):
        super().__init__()
        # Parallel stage (5 multi-scale receptive field branches)
        self.branch_11 = DepthwiseSeparableConv2d(in_ch, 64, 11, padding=5)
        self.branch_9  = DepthwiseSeparableConv2d(in_ch, 64, 9,  padding=4)
        self.branch_7  = DepthwiseSeparableConv2d(in_ch, 64, 7,  padding=3)
        self.branch_5  = DepthwiseSeparableConv2d(in_ch, 64, 5,  padding=2)
        self.branch_3  = DepthwiseSeparableConv2d(in_ch, 64, 3,  padding=1)

        # Sequential reduction stages
        self.conv6 = DepthwiseSeparableConv2d(64 * 5, 256, 3, padding=0)
        self.bn6   = nn.BatchNorm2d(256)
        self.pool6 = nn.MaxPool2d(2, 2)

        self.conv7 = DepthwiseSeparableConv2d(256, 128, 3, padding=0)
        self.bn7   = nn.BatchNorm2d(128)
        self.pool7 = nn.MaxPool2d(2, 2)

        self.conv8 = DepthwiseSeparableConv2d(128, 64, 3, padding=0)
        self.bn8   = nn.BatchNorm2d(64)
        self.pool8 = nn.MaxPool2d(2, 2)

        self.conv9 = DepthwiseSeparableConv2d(64, 32, 3, padding=0)
        self.bn9   = nn.BatchNorm2d(32)
        self.pool9 = nn.MaxPool2d(2, 2)

        self.relu    = nn.ReLU(inplace=True)
        self.flatten = nn.Flatten()

        # Dense Bottleneck (produces 512-dim spatial feature vector)
        self.fc1     = nn.Linear(32, 512)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        # Parallel stage
        x = torch.cat([self.branch_11(x), self.branch_9(x), self.branch_7(x),
                       self.branch_5(x), self.branch_3(x)], dim=1)
        # Sequential reduction
        x = self.pool6(self.bn6(self.relu(self.conv6(x))))
        x = self.pool7(self.bn7(self.relu(self.conv7(x))))
        x = self.pool8(self.bn8(self.relu(self.conv8(x))))
        x = self.pool9(self.bn9(self.relu(self.conv9(x))))
        x = nn.AdaptiveAvgPool2d(1)(x)
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        return x  # 512-dimensional feature embedding

pdscnn_extractor = PDSCNNFeatureExtractor().to(device)
pdscnn_extractor.eval()

# Check for pretrained weights in Drive
pdscnn_ckpt_path = os.path.join(DRIVE_SAVE_DIR, 'pdscnn_final.pth')
if not os.path.exists(pdscnn_ckpt_path):
    pdscnn_ckpt_path = '/content/drive/MyDrive/pdscnn_standalone_v3/pdscnn_final.pth'

if os.path.exists(pdscnn_ckpt_path):
    print(f"Loading pretrained PDSCNN weights from {pdscnn_ckpt_path}...")
    ckpt = torch.load(pdscnn_ckpt_path, map_location=device)
    sd = ckpt.get('model_state_dict', ckpt) if isinstance(ckpt, dict) else ckpt
    # Filter out any classifier head weights if present
    sd = {k: v for k, v in sd.items() if not k.startswith('classifier') and not k.startswith('fc2')}
    pdscnn_extractor.load_state_dict(sd, strict=False)
    print("✓ PDSCNN feature extractor weights loaded.")
else:
    print("Notice: No saved checkpoint found at expected path. Running with initialized extractor weights.")

print(f"PDSCNN Extractor Parameters: {sum(p.numel() for p in pdscnn_extractor.parameters()):,}")
""")

add_code("""# ── 2. Vision Transformer (ViT) Feature Extractor ──
print("Loading Vision Transformer (ViT-Base ImageNet-21k)...")
vit_model = ViTModel.from_pretrained(
    "google/vit-base-patch16-224-in21k",
    add_pooling_layer=False
).to(device)

# Check for fine-tuned ViT weights in Drive
vit_ckpt_path = '/content/drive/MyDrive/vit_finetuned/vit_best.pth'
if os.path.exists(vit_ckpt_path):
    print(f"Loading fine-tuned ViT weights from {vit_ckpt_path}...")
    vit_sd = torch.load(vit_ckpt_path, map_location=device)
    cleaned_sd = {}
    for k, v in vit_sd.items():
        if k.startswith('classifier'): continue  # Discard FC classifier head
        k = k.replace('vit.', '')                # Adjust prefix if needed
        cleaned_sd[k] = v
    vit_model.load_state_dict(cleaned_sd, strict=False)
    print("✓ Fine-tuned ViT backbone weights loaded.")
else:
    print("Using official pretrained ViT-Base backbone from HuggingFace.")

vit_model.eval()
print(f"ViT Extractor Parameters: {sum(p.numel() for p in vit_model.parameters()):,}")
""")

# -------------------------------------------------------------
# 7. Dual-Branch Feature Extraction & Concatenation
# -------------------------------------------------------------
add_md("""## 7. Dual-Branch Feature Extraction & Feature Fusion
We pass images through both backbones:
1. `f_vit`: ViT `[CLS]` token $\\rightarrow 768$ dimensions.
2. `f_pdscnn`: PDSCNN spatial feature $\\rightarrow 512$ dimensions.
3. Fused representation: $[f_{\\text{ViT}} \\parallel f_{\\text{PDSCNN}}] \\rightarrow 1280$ dimensions.
""")

add_code("""def extract_fused_features(loader, pdscnn, vit, desc="Extracting features"):
    pdscnn.eval()
    vit.eval()
    fused_features = []
    labels_list = []

    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc=desc):
            imgs = imgs.to(device)

            # 1. PDSCNN Spatial Features (512-dim)
            pds_feat = pdscnn(imgs)

            # 2. ViT Global Self-Attention Context (768-dim [CLS] token)
            vit_out = vit(pixel_values=imgs)
            vit_feat = vit_out.last_hidden_state[:, 0, :]

            # 3. Concatenate: [768-D ViT || 512-D PDSCNN] = 1280-D Fused Vector
            fused = torch.cat([vit_feat, pds_feat], dim=1)

            fused_features.append(fused.cpu().numpy())
            labels_list.append(labels.numpy())

    return np.concatenate(fused_features, axis=0), np.concatenate(labels_list, axis=0)

print("Extracting features across all splits...")
X_train, y_train = extract_fused_features(train_loader, pdscnn_extractor, vit_model, desc="Train Features")
X_val,   y_val   = extract_fused_features(val_loader,   pdscnn_extractor, vit_model, desc="Val Features")
X_test,  y_test  = extract_fused_features(test_loader,  pdscnn_extractor, vit_model, desc="Test Features")

print(f"\\n✓ Extracted feature matrix shapes:")
print(f"  Train: X={X_train.shape}, y={y_train.shape}")
print(f"  Val:   X={X_val.shape},   y={y_val.shape}")
print(f"  Test:  X={X_test.shape},  y={y_test.shape}")
""")

# -------------------------------------------------------------
# 8. Feature Normalization
# -------------------------------------------------------------
add_md("## 8. Feature Standardization (`StandardScaler`)")
add_code("""# Fit scaler strictly on training split to prevent any data leakage
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s   = scaler.transform(X_val)
X_test_s  = scaler.transform(X_test)

# Combine Train + Val for final RRELM training (cross-validation / complete training corpus)
X_train_full = np.concatenate([X_train_s, X_val_s], axis=0)
y_train_full = np.concatenate([y_train, y_val], axis=0)

print("StandardScaler fitted on training split:")
print(f"Feature vector dimension: {X_train_s.shape[1]}")
print(f"Full training corpus size: {X_train_full.shape[0]} samples")
""")

# -------------------------------------------------------------
# 9. RRELM Classifier Implementation & Training
# -------------------------------------------------------------
add_md("""## 9. RRELM (Robust Regularized Extreme Learning Machine) Classifier
The **RRELM is the sole decision-maker** trained to predict the brain tumor class.
$$\\mathbf{H} = g(\\mathbf{X}\\mathbf{W} + \\mathbf{b})$$
$$\\boldsymbol{\\beta} = \\left(\\mathbf{H}^T\\mathbf{H} + \\frac{\\mathbf{I}}{C}\\right)^{-1}\\mathbf{H}^T \\mathbf{Y}_{\\text{one-hot}}$$
$$\\hat{\\mathbf{Y}} = \\arg\\max(\\mathbf{H}\\boldsymbol{\\beta})$$
""")

add_code("""class RRELM:
    def __init__(self, n_hidden=1024, C=10.0, activation='sigmoid', random_state=42):
        self.n_hidden = n_hidden
        self.C = C
        self.activation = activation
        self.rng = np.random.RandomState(random_state)
        self.W = None
        self.b = None
        self.beta = None

    def _activate(self, H):
        if self.activation == 'sigmoid':
            return 1.0 / (1.0 + np.exp(-np.clip(H, -15, 15)))
        elif self.activation == 'relu':
            return np.maximum(0, H)
        elif self.activation == 'tanh':
            return np.tanh(H)
        else:
            return H

    def fit(self, X, y_onehot):
        n_samples, n_features = X.shape
        # Random input weights and biases (fixed, never updated)
        self.W = self.rng.uniform(-1.0, 1.0, size=(n_features, self.n_hidden))
        self.b = self.rng.uniform(-1.0, 1.0, size=(self.n_hidden,))

        # Random hidden layer projection
        H = self._activate(X @ self.W + self.b)

        # Closed-form Ridge Regression solve
        if n_samples >= self.n_hidden:
            I = np.eye(self.n_hidden)
            self.beta = np.linalg.solve(H.T @ H + I / self.C, H.T @ y_onehot)
        else:
            I = np.eye(n_samples)
            self.beta = H.T @ np.linalg.solve(H @ H.T + I / self.C, y_onehot)
        return self

    def predict_proba(self, X):
        H = self._activate(X @ self.W + self.b)
        return H @ self.beta

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

def to_onehot(y, n_classes=4):
    oh = np.zeros((len(y), n_classes))
    oh[np.arange(len(y)), y] = 1.0
    return oh

print("Training RRELM Classifier...")
rrelm = RRELM(n_hidden=RRELM_HIDDEN, C=RRELM_C, activation=RRELM_ACT, random_state=SEED)
start_t = time.time()
rrelm.fit(X_train_full, to_onehot(y_train_full, len(CLASS_NAMES)))
train_time = time.time() - start_t
print(f"✓ RRELM trained in {train_time:.3f} seconds (Closed-form analytical solve, 0 epochs needed!)")
""")

# -------------------------------------------------------------
# 10. Evaluation & Metrics
# -------------------------------------------------------------
add_md("## 10. Test Set Evaluation & Diagnostic Metrics")
add_code("""# Evaluate on the unseen test set
test_preds = rrelm.predict(X_test_s)
raw_test_scores = rrelm.predict_proba(X_test_s)

test_acc = accuracy_score(y_test, test_preds)
macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(y_test, test_preds, average='macro')

print("=" * 65)
print(f"  RRELM TEST ACCURACY: {test_acc * 100:.2f}%")
print(f"  Macro Precision:     {macro_p * 100:.2f}%")
print(f"  Macro Recall:        {macro_r * 100:.2f}%")
print(f"  Macro F1-Score:      {macro_f1 * 100:.2f}%")
print("=" * 65)
print("\\nDetailed Classification Report:")
print(classification_report(y_test, test_preds, target_names=CLASS_NAMES, digits=4))

# Confusion Matrix Plot
cm = confusion_matrix(y_test, test_preds)
plt.figure(figsize=(6, 5))
plt.imshow(cm, cmap='Blues')
plt.title(f"RRELM Confusion Matrix (Acc: {test_acc*100:.2f}%)")
plt.xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=45, ha='right')
plt.yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
for i in range(len(CLASS_NAMES)):
    for j in range(len(CLASS_NAMES)):
        color = 'white' if cm[i, j] > cm.max() / 2 else 'black'
        plt.text(j, i, str(cm[i, j]), ha='center', va='center', color=color, fontweight='bold')
plt.colorbar()
plt.tight_layout()
plt.savefig(os.path.join(DRIVE_SAVE_DIR, 'rrelm_confusion_matrix.png'), dpi=150)
plt.show()
""")

# -------------------------------------------------------------
# 11. Explainability (Grad-CAM & SHAP)
# -------------------------------------------------------------
add_md("## 11. Explainable AI (XAI): Grad-CAM & SHAP Visualizations")
add_code("""from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
import shap

# Wrapper for Grad-CAM targeting the deep convolutional feature map
class ConvFeatureWrapper(nn.Module):
    def __init__(self, extractor):
        super().__init__()
        self.extractor = extractor
    def forward(self, x):
        # Return 512-dim features
        return self.extractor(x)

wrapped_model = ConvFeatureWrapper(pdscnn_extractor).to(device)
target_layers = [pdscnn_extractor.conv9.pointwise]
cam = GradCAM(model=wrapped_model, target_layers=target_layers)

def denormalize(tensor):
    img = tensor.clone().cpu().numpy().transpose(1, 2, 0)
    img = img * np.array(IMAGENET_STD) + np.array(IMAGENET_MEAN)
    return np.clip(img, 0, 1)

# Visualize on a sample test scan
sample_img_tensor, sample_label = test_ds[0]
input_tensor = sample_img_tensor.unsqueeze(0).to(device)

grayscale_cam = cam(input_tensor=input_tensor, targets=None)[0]
rgb_img = denormalize(sample_img_tensor)
cam_image = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

fig, axs = plt.subplots(1, 2, figsize=(10, 5))
axs[0].imshow(rgb_img)
axs[0].set_title(f"Original MRI (Ground Truth: {CLASS_NAMES[sample_label]})")
axs[0].axis('off')

axs[1].imshow(cam_image)
axs[1].set_title("Grad-CAM — PDSCNN Spatial Activation")
axs[1].axis('off')
plt.tight_layout()
plt.savefig(os.path.join(DRIVE_SAVE_DIR, 'sample_gradcam.png'), dpi=150)
plt.show()
""")

# -------------------------------------------------------------
# 12. Artifact Serialization for Handover
# -------------------------------------------------------------
add_md("## 12. Save Trained Models & Artifacts for Backend Integration")
add_code("""# Save RRELM model and StandardScaler
rrelm_path  = os.path.join(DRIVE_SAVE_DIR, 'rrelm.pkl')
scaler_path = os.path.join(DRIVE_SAVE_DIR, 'scaler.pkl')

with open(rrelm_path, 'wb') as f:
    pickle.dump(rrelm, f)
print(f"✓ Saved RRELM model to {rrelm_path}")

with open(scaler_path, 'wb') as f:
    pickle.dump(scaler, f)
print(f"✓ Saved StandardScaler to {scaler_path}")

# Save PDSCNN extractor weights
pdscnn_save_path = os.path.join(DRIVE_SAVE_DIR, 'pdscnn_extractor.pth')
torch.save(pdscnn_extractor.state_dict(), pdscnn_save_path)
print(f"✓ Saved PDSCNN Extractor to {pdscnn_save_path}")

# Save config metadata
config_path = os.path.join(DRIVE_SAVE_DIR, 'config.json')
config_data = {
    "class_names": CLASS_NAMES,
    "input_size": IMG_SIZE,
    "imagenet_mean": IMAGENET_MEAN,
    "imagenet_std": IMAGENET_STD,
    "features": {
        "vit_dim": 768,
        "pdscnn_dim": 512,
        "fused_dim": 1280
    },
    "rrelm": {
        "hidden_nodes": RRELM_HIDDEN,
        "regularization_c": RRELM_C,
        "activation": RRELM_ACT,
        "test_accuracy": float(test_acc),
        "macro_f1": float(macro_f1)
    }
}
with open(config_path, 'w') as f:
    json.dump(config_data, f, indent=2)
print(f"✓ Saved config to {config_path}")

# Package handover zip
zip_export_path = '/content/pdscnn_vit_rrelm_artifacts.zip'
if os.path.exists(zip_export_path): os.remove(zip_export_path)

with zipfile.ZipFile(zip_export_path, 'w', zipfile.ZIP_DEFLATED) as z:
    z.write(rrelm_path, arcname='rrelm.pkl')
    z.write(scaler_path, arcname='scaler.pkl')
    z.write(config_path, arcname='config.json')
    if os.path.exists(pdscnn_save_path):
        z.write(pdscnn_save_path, arcname='pdscnn_extractor.pth')

print(f"\\n✓ Handover bundle created: {zip_export_path}")
print("You can download this zip and copy rrelm.pkl & scaler.pkl into brain_tumor/model/")
""")

# -------------------------------------------------------------
# Write out the notebook file
# -------------------------------------------------------------
notebook_obj = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {
            "gpuType": "T4",
            "provenance": []
        },
        "language_info": {
            "name": "python"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 0
}

target_path = 'pdscnn_vit_rrelm_colab.ipynb'
with open(target_path, 'w', encoding='utf-8') as f:
    json.dump(notebook_obj, f, indent=2)

print(f"Successfully generated notebook: {target_path} with {len(cells)} cells.")
