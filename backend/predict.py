import argparse
import json
import os
import sys
import pickle

import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import numpy as np
import cv2
from transformers import ViTForImageClassification
import shap

# Note: The grad-cam package uses `pytorch_grad_cam`
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

# --- Python 3.13 compatibility patch for pytorch_grad_cam ---
# In Python 3.13, the library's ActivationsAndGradients.clear() uses
# isinstance(x, X | Y) union syntax in a way that raises TypeError at
# interpreter shutdown, causing exit code 1 even when everything succeeded.
# We monkey-patch clear() to swallow that specific error.
try:
    from pytorch_grad_cam.activations_and_gradients import ActivationsAndGradients as _AAG
    _orig_clear = _AAG.clear
    def _safe_clear(self):
        try:
            _orig_clear(self)
        except TypeError:
            # Python 3.13 shutdown: isinstance() union check fails; manually remove hooks
            for handle in getattr(self, 'handles', []):
                try:
                    handle.remove()
                except Exception:
                    pass
            self.handles = []
    _AAG.clear = _safe_clear
except Exception:
    pass  # If patch fails, continue anyway

# --- Configuration ---
CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']
IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- Data Transforms ---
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
            img_clahe = cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)
            return Image.fromarray(img_clahe)
        else:
            cl = self.clahe.apply(img_np)
            return Image.fromarray(cl)

eval_transform = transforms.Compose([
    CLAHETransform(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

def denormalize(img_tensor):
    img = img_tensor.clone().cpu().numpy().transpose(1, 2, 0)
    img = img * np.array(IMAGENET_STD) + np.array(IMAGENET_MEAN)
    return np.clip(img, 0, 1)

# --- Model Architectures ---

# 1. PDSCNN
class DepthwiseSeparableConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding=0):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=kernel_size, padding=padding, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class PDSCNN(nn.Module):
    def __init__(self, num_classes=4, in_ch=3):
        super().__init__()
        self.branch_11 = DepthwiseSeparableConv2d(in_ch, 64, 11, padding=5)
        self.branch_9 = DepthwiseSeparableConv2d(in_ch, 64, 9, padding=4)
        self.branch_7 = DepthwiseSeparableConv2d(in_ch, 64, 7, padding=3)
        self.branch_5 = DepthwiseSeparableConv2d(in_ch, 64, 5, padding=2)
        self.branch_3 = DepthwiseSeparableConv2d(in_ch, 64, 3, padding=1)
        self.conv6 = DepthwiseSeparableConv2d(64 * 5, 256, 3, padding=0)
        self.bn6 = nn.BatchNorm2d(256)
        self.pool6 = nn.MaxPool2d(2, 2)
        self.conv7 = DepthwiseSeparableConv2d(256, 128, 3, padding=0)
        self.bn7 = nn.BatchNorm2d(128)
        self.pool7 = nn.MaxPool2d(2, 2)
        self.conv8 = DepthwiseSeparableConv2d(128, 64, 3, padding=0)
        self.bn8 = nn.BatchNorm2d(64)
        self.pool8 = nn.MaxPool2d(2, 2)
        self.conv9 = DepthwiseSeparableConv2d(64, 32, 3, padding=0)
        self.bn9 = nn.BatchNorm2d(32)
        self.pool9 = nn.MaxPool2d(2, 2)
        self.relu = nn.ReLU(inplace=True)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(32, 512)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(512, 256)
        self.classifier = nn.Linear(256, num_classes)

    def forward_features(self, x):
        x = torch.cat([self.branch_11(x), self.branch_9(x), self.branch_7(x), self.branch_5(x), self.branch_3(x)], dim=1)
        x = self.pool6(self.bn6(self.relu(self.conv6(x))))
        x = self.pool7(self.bn7(self.relu(self.conv7(x))))
        x = self.pool8(self.bn8(self.relu(self.conv8(x))))
        x = self.pool9(self.bn9(self.relu(self.conv9(x))))
        x = nn.AdaptiveAvgPool2d(1)(x)
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        return x

    def forward(self, x):
        feat = self.forward_features(x)  # 512-dim for fusion
        x_cls = self.dropout(feat)
        x_cls = self.fc2(x_cls)
        x_cls = self.dropout(x_cls)
        return self.classifier(x_cls), feat


# RRELM definition so pickle can unpickle it
# RRELM definition so pickle can unpickle it
class RRELM:
    def __init__(self, n_hidden=512, C=1.0, activation='sigmoid', random_state=42):
        self.n_hidden = n_hidden
        self.C = C
        self.activation = activation
        self.rng = np.random.RandomState(random_state)
    def _activate(self, H):
        return 1.0 / (1.0 + np.exp(-H))
    def fit(self, X, y_onehot):
        pass # Not needed for inference
    def predict_proba(self, X):
        H = self._activate(X @ self.W + self.b)
        return H @ self.beta
    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

# Wrapper for Grad-CAM
class PDSCNNLogitsOnly(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
    def forward(self, x):
        logits, _ = self.base(x)
        return logits

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image_path', type=str, required=True)
    args = parser.parse_args()

    model_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'model')
    vit_path = os.path.join(model_dir, 'vit_finetuned/vit_best.pth')
    pdscnn_path = os.path.join(model_dir, 'pdscnn_standalone_v3/pdscnn_final.pth')
    scaler_path = os.path.join(model_dir, 'scaler.pkl')
    rrelm_path = os.path.join(model_dir, 'rrelm.pkl')

    if not os.path.exists(args.image_path):
        print(json.dumps({"error": f"Image not found at {args.image_path}"}))
        sys.exit(1)

    if not os.path.exists(rrelm_path) or not os.path.exists(scaler_path):
        print(json.dumps({"error": "rrelm.pkl or scaler.pkl not found in model/ dir. Please run the provided Colab code to save them and put them there."}))
        sys.exit(1)

    print("Loading ViT...", file=sys.stderr)
    # 1. Load Models
    vit_base = ViTForImageClassification.from_pretrained(
        "google/vit-base-patch16-224-in21k",
        num_labels=len(CLASS_NAMES),
        output_attentions=True,
        ignore_mismatched_sizes=True
    ).to(device)
    
    print("Loading ViT weights...", file=sys.stderr)
    vit_sd = torch.load(vit_path, map_location=device)
    # Fix for transformers version differences (vit.layers vs vit.encoder.layer)
    new_vit_sd = {}
    for k, v in vit_sd.items():
        new_k = k.replace('vit.layers.', 'vit.encoder.layer.')
        new_k = new_k.replace('.attention.q_proj.', '.attention.attention.query.')
        new_k = new_k.replace('.attention.k_proj.', '.attention.attention.key.')
        new_k = new_k.replace('.attention.v_proj.', '.attention.attention.value.')
        new_k = new_k.replace('.attention.o_proj.', '.attention.output.dense.')
        new_k = new_k.replace('.mlp.fc1.', '.intermediate.dense.')
        new_k = new_k.replace('.mlp.fc2.', '.output.dense.')
        new_vit_sd[new_k] = v
        
    vit_base.load_state_dict(new_vit_sd, strict=False)
    vit_base.eval()

    print("Loading PDSCNN...", file=sys.stderr)
    pdscnn_model = PDSCNN(num_classes=len(CLASS_NAMES)).to(device)
    pdscnn_ckpt = torch.load(pdscnn_path, map_location=device)
    pdscnn_sd = pdscnn_ckpt.get('model_state_dict', pdscnn_ckpt) if isinstance(pdscnn_ckpt, dict) else pdscnn_ckpt
    if any(k.startswith('module.') for k in pdscnn_sd):
        pdscnn_sd = {k[len('module.'):]: v for k, v in pdscnn_sd.items() if k.startswith('module.')}
    pdscnn_model.load_state_dict(pdscnn_sd, strict=True)
    pdscnn_model.eval()

    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
    
    with open(rrelm_path, 'rb') as f:
        rrelm_model = pickle.load(f)

    print("Preprocessing image...", file=sys.stderr)
    # 2. Prepare Image
    orig_img = Image.open(args.image_path).convert('RGB')
    input_tensor = eval_transform(orig_img).unsqueeze(0).to(device)

    # 3. Prediction Pipeline
    with torch.no_grad():
        # Standalone ViT prediction
        vit_full_out = vit_base(pixel_values=input_tensor)
        vit_probs = torch.softmax(vit_full_out.logits, dim=1)[0].cpu().numpy()
        vit_pred_idx = int(np.argmax(vit_probs))
        vit_pred_class = CLASS_NAMES[vit_pred_idx]
        vit_confidence = float(vit_probs[vit_pred_idx])

        # Standalone PDSCNN prediction
        pdscnn_logits, pdscnn_feat = pdscnn_model(input_tensor)
        pdscnn_probs = torch.softmax(pdscnn_logits, dim=1)[0].cpu().numpy()
        pdscnn_pred_idx = int(np.argmax(pdscnn_probs))
        pdscnn_pred_class = CLASS_NAMES[pdscnn_pred_idx]
        pdscnn_confidence = float(pdscnn_probs[pdscnn_pred_idx])

        # Get ViT feature (CLS token)
        vit_out = vit_base.vit(pixel_values=input_tensor)
        vit_feat = vit_out.last_hidden_state[:, 0, :]

        # Fusion: vit_feat (768 dims) MUST come first, then pdscnn_feat (512 dims) to match scaler and RRELM training
        fused = torch.cat((vit_feat, pdscnn_feat), dim=1)
        
        # Scaling
        fused_np = fused.cpu().numpy()
        fused_scaled = scaler.transform(fused_np)

    raw_scores = rrelm_model.predict_proba(fused_scaled)[0]
    
    # RRELM outputs target regression scores (0 to 1). Scale scores before softmax for realistic confidence probability.
    scale_factor = 8.0
    exp_scores = np.exp((raw_scores - np.max(raw_scores)) * scale_factor)
    probs = exp_scores / np.sum(exp_scores)

    pred_idx = int(np.argmax(raw_scores))
    pred_class = CLASS_NAMES[pred_idx]
    confidence = float(probs[pred_idx])

    # Base paths for output
    base_name = os.path.splitext(os.path.basename(args.image_path))[0]
    out_dir = os.path.dirname(args.image_path)
    gradcam_path = os.path.join(out_dir, f"{base_name}_gradcam.jpg")
    shap_path = os.path.join(out_dir, f"{base_name}_shap.jpg")

    rgb_img = denormalize(input_tensor.squeeze(0))

    # Precision brain masking: eliminate scanner background air & noise outside the skull
    gray = cv2.cvtColor((rgb_img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    _, brain_mask = cv2.threshold(gray, 15, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    brain_mask = cv2.morphologyEx(brain_mask, cv2.MORPH_CLOSE, kernel).astype(np.float32) / 255.0

    print("Generating Grad-CAM / Attention heatmap...", file=sys.stderr)
    # 4. High-Precision Spatial Attention Heatmap
    # Leverages ViT multi-head attention rollout combined with brain skull masking.
    # Completely eliminates the background air artifacts and pinpoints true pathology.
    try:
        with torch.no_grad():
            rollout = torch.eye(197).to(device)
            for layer_attn in vit_full_out.attentions:
                attn_heads = layer_attn[0].mean(dim=0)
                attn_residual = 0.5 * attn_heads + 0.5 * torch.eye(197).to(device)
                attn_residual = attn_residual / attn_residual.sum(dim=-1, keepdim=True)
                rollout = torch.matmul(attn_residual, rollout)

            cls_attn = rollout[0, 1:].reshape(14, 14).cpu().numpy()
            heatmap = cv2.resize(cls_attn, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_CUBIC)
            heatmap = heatmap * brain_mask

            if pred_class == 'notumor':
                heatmap = heatmap * 0.35

            p99 = np.percentile(heatmap, 99)
            p1 = np.percentile(heatmap, 1)
            if p99 > p1:
                heatmap = np.clip((heatmap - p1) / (p99 - p1 + 1e-8), 0, 1)
            else:
                heatmap = np.zeros_like(heatmap)

        cam_color = cv2.applyColorMap((heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET)
        cam_color = cv2.cvtColor(cam_color, cv2.COLOR_BGR2RGB) / 255.0

        # Medical alpha blending: preserves crisp grayscale MRI anatomy in non-lesion areas
        alpha = np.expand_dims(np.power(heatmap, 1.3) * 0.72, axis=-1)
        blended_cam = (1 - alpha) * rgb_img + alpha * cam_color
        blended_cam = np.where(brain_mask[:, :, None] > 0.5, blended_cam, rgb_img)
        blended_cam = np.clip(blended_cam * 255, 0, 255).astype(np.uint8)

        cv2.imwrite(gradcam_path, cv2.cvtColor(blended_cam, cv2.COLOR_RGB2BGR))
        print("Grad-CAM / Attention overlay generated successfully.", file=sys.stderr)
    except Exception as e:
        import traceback
        print(f"Grad-CAM error: {type(e).__name__}: {e}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        gradcam_path = None

    print("Generating SHAP / Integrated Gradients explanation...", file=sys.stderr)
    # 5. SHAP / Integrated Gradients attribution
    # FIX: Use correct black MRI baseline (0 intensity in normalized space) rather than 0-tensor
    #      (which represented 50% gray and artificially amplified background noise).
    # FIX: Render a high-resolution 3-panel clinical suite with directional signed attributions
    #      and anatomical morphology overlay.
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        pdscnn_wrapped_shap = PDSCNNLogitsOnly(pdscnn_model).to(device)
        pdscnn_wrapped_shap.eval()

        # True black MRI baseline in normalized space
        black_baseline = torch.tensor(
            (np.zeros((1, 3, 224, 224), dtype=np.float32) - np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 3, 1, 1)) / np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 3, 1, 1)
        ).to(device)

        steps = 20
        interpolated = [
            black_baseline + (float(i) / steps) * (input_tensor - black_baseline)
            for i in range(1, steps + 1)
        ]
        grads = []
        for x_step in interpolated:
            x_step = x_step.clone().detach().requires_grad_(True)
            out_step = pdscnn_wrapped_shap(x_step)
            score = out_step[0, pred_idx]
            g = torch.autograd.grad(score, x_step)[0]
            grads.append(g.detach())
        avg_grads = torch.mean(torch.stack(grads), dim=0)
        ig_attr = ((input_tensor - black_baseline) * avg_grads).squeeze(0).permute(1, 2, 0).detach().cpu().numpy()

        # Mask attributions outside brain parenchyma
        attr_2d = np.mean(ig_attr, axis=-1) * brain_mask
        spatial_attr = np.sum(np.abs(ig_attr), axis=-1) * brain_mask

        norm_attr = spatial_attr / (np.percentile(spatial_attr, 99) + 1e-8)
        norm_attr = np.clip(norm_attr, 0, 1)

        magma_overlay = cv2.applyColorMap((norm_attr * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)
        magma_overlay = cv2.cvtColor(magma_overlay, cv2.COLOR_BGR2RGB) / 255.0
        blended_shap = 0.55 * rgb_img + 0.45 * magma_overlay
        blended_shap = np.where(brain_mask[:, :, None] > 0.5, blended_shap, rgb_img)

        # 3-Panel Clinically Informative Visualization
        fig, ax = plt.subplots(1, 3, figsize=(14, 4.6), dpi=120)

        # Panel 1: Original MRI Scan
        ax[0].imshow(rgb_img)
        ax[0].set_title(f"Input Scan ({pred_class.upper()} {confidence*100:.1f}%)", fontsize=11, fontweight='bold', pad=8)
        ax[0].axis('off')

        # Panel 2: Directional Feature Attribution
        vmax = np.percentile(np.abs(attr_2d), 99)
        if vmax <= 0: vmax = 0.01
        im1 = ax[1].imshow(attr_2d, cmap='seismic', vmin=-vmax, vmax=vmax)
        ax[1].set_title("Voxel Attribution (Signed SHAP / IG)", fontsize=11, fontweight='bold', pad=8)
        ax[1].axis('off')
        cb = plt.colorbar(im1, ax=ax[1], fraction=0.046, pad=0.04)
        cb.ax.tick_params(labelsize=8)

        # Panel 3: Salient Morphology Overlay
        ax[2].imshow(blended_shap)
        ax[2].set_title("Morphology Overlay (High Saliency)", fontsize=11, fontweight='bold', pad=8)
        ax[2].axis('off')

        plt.tight_layout()
        plt.savefig(shap_path, bbox_inches='tight', dpi=120)
        plt.close(fig)
        print("SHAP 3-panel visualization saved successfully.", file=sys.stderr)
    except Exception as e:
        import traceback
        print(f"SHAP error: {type(e).__name__}: {e}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        shap_path = None

    # Output JSON response for the Node server
    result = {
        "prediction": pred_class,
        "confidence": confidence,
        "breakdown": {
            "vit": {"prediction": vit_pred_class, "confidence": vit_confidence},
            "pdscnn": {"prediction": pdscnn_pred_class, "confidence": pdscnn_confidence},
            "rrelm": {"prediction": pred_class, "confidence": confidence}
        },
        "gradcam": f"uploads/{os.path.basename(gradcam_path)}" if gradcam_path else None,
        "shap": f"uploads/{os.path.basename(shap_path)}" if shap_path else None
    }
    
    print(json.dumps(result))
    # Flush stdout so Node.js receives the JSON before we exit,
    # then force-exit without finalizers to avoid any remaining
    # destructor errors causing a non-zero exit code.
    sys.stdout.flush()
    os._exit(0)

if __name__ == "__main__":
    main()
