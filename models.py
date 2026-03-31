"""
models.py
---------
Loads both models and exposes a single run() function.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, List, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from torchvision import models as tv_models
from PIL import Image
from ultralytics import YOLO


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")


# ─────────────────────────────────────────────────────────────
#  MODEL 1 ARCHITECTURE  (must match your training notebook)
# ─────────────────────────────────────────────────────────────

class CBR(nn.Sequential):
    def __init__(self, i, o, k=3, s=1, p=1):
        super().__init__(
            nn.Conv2d(i, o, k, s, p, bias=False),
            nn.BatchNorm2d(o),
            nn.ReLU(inplace=True),
        )

class DConv(nn.Module):
    def __init__(self, i, o, drop=0.0):
        super().__init__()
        layers = [
            nn.Conv2d(i, o, 3, padding=1, bias=False),
            nn.BatchNorm2d(o), nn.ReLU(inplace=True),
            nn.Conv2d(o, o, 3, padding=1, bias=False),
            nn.BatchNorm2d(o), nn.ReLU(inplace=True),
        ]
        if drop > 0:
            layers.append(nn.Dropout2d(drop))
        self.b = nn.Sequential(*layers)
    def forward(self, x): return self.b(x)

class UNetResNet(nn.Module):
    def __init__(self):
        super().__init__()
        base  = tv_models.resnet50(weights=None)
        self.e0 = nn.Sequential(base.conv1, base.bn1, base.relu)
        self.mp = base.maxpool
        self.e1 = base.layer1
        self.e2 = base.layer2
        self.e3 = base.layer3
        self.e4 = base.layer4

        def db(i, s, o):
            return nn.Sequential(CBR(i + s, o), CBR(o, o))

        self.u4 = nn.ConvTranspose2d(2048, 1024, 2, 2); self.d4 = db(1024, 1024, 512)
        self.u3 = nn.ConvTranspose2d(512,  512,  2, 2); self.d3 = db(512,  512,  256)
        self.u2 = nn.ConvTranspose2d(256,  256,  2, 2); self.d2 = db(256,  256,  128)
        self.u1 = nn.ConvTranspose2d(128,  64,   2, 2); self.d1 = db(64,   64,   64)
        self.u0 = nn.ConvTranspose2d(64,   32,   2, 2); self.d0 = DConv(32, 32)
        self.head = nn.Conv2d(32, 1, 1)

    def _up(self, x, sk, up, dc):
        x = up(x)
        if x.shape[2:] != sk.shape[2:]:
            x = F.interpolate(x, size=sk.shape[2:], mode="bilinear", align_corners=False)
        return dc(torch.cat([x, sk], 1))

    def forward(self, x):
        e0 = self.e0(x)
        e1 = self.e1(self.mp(e0))
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        e4 = self.e4(e3)
        d  = self._up(e4, e3, self.u4, self.d4)
        d  = self._up(d,  e2, self.u3, self.d3)
        d  = self._up(d,  e1, self.u2, self.d2)
        d  = self._up(d,  e0, self.u1, self.d1)
        d  = self.d0(self.u0(d))
        return torch.sigmoid(self.head(d))


# ─────────────────────────────────────────────────────────────
#  LOAD MODELS
# ─────────────────────────────────────────────────────────────

_IMG_TF = T.Compose([
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std =[0.229, 0.224, 0.225]),
])

# Model 1 — U-Net
_unet: Optional[UNetResNet] = None

def load_unet(ckpt_path: str) -> bool:
    global _unet
    p = Path(ckpt_path)
    if not p.exists():
        print(f"⚠️  Model 1 checkpoint not found: {p}")
        return False
    _unet = UNetResNet().to(DEVICE)
    ckpt  = torch.load(str(p), map_location=DEVICE)
    state = ckpt.get("state", ckpt.get("model_state_dict", ckpt))
    _unet.load_state_dict(state)
    _unet.eval()
    print(f"✅ Model 1 (U-Net) loaded")
    return True


# Model 2 — MiDaS
_midas    = None
_midas_tf = None

def load_midas(model_type: str = "DPT_Large") -> bool:
    global _midas, _midas_tf
    try:
        print(f"📥 Loading MiDaS ({model_type})...")
        _midas    = torch.hub.load("intel-isl/MiDaS", model_type, pretrained=True).to(DEVICE).eval()
        transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
        _midas_tf  = transforms.dpt_transform if "DPT" in model_type else transforms.small_transform
        print(f"✅ Model 2 (MiDaS) loaded")
        return True
    except Exception as e:
        print(f"⚠️  MiDaS load error: {e}")
        return False


# YOLO
_yolo: Optional[YOLO] = None

def load_yolo(weights: str = "yolov8m.pt") -> bool:
    global _yolo
    try:
        print(f"📥 Loading YOLO ({weights})...")
        _yolo = YOLO(weights)
        print(f"✅ YOLO loaded")
        return True
    except Exception as e:
        print(f"⚠️  YOLO load error: {e}")
        return False


# ─────────────────────────────────────────────────────────────
#  INFERENCE HELPERS
# ─────────────────────────────────────────────────────────────

def _norm(d: np.ndarray) -> np.ndarray:
    mn, mx = d.min(), d.max()
    return (d - mn) / (mx - mn + 1e-8)

def _smooth(d: np.ndarray) -> np.ndarray:
    d8  = (np.clip(d, 0, 1) * 255).astype(np.uint8)
    out = cv2.bilateralFilter(d8, d=9, sigmaColor=75, sigmaSpace=75)
    return out.astype(np.float32) / 255.0

def _colormap(d: np.ndarray, cmap: str = "plasma") -> np.ndarray:
    import matplotlib.cm as cm
    n = _norm(d)
    return (cm.get_cmap(cmap)(n)[:, :, :3] * 255).astype(np.uint8)

def _robust_bbox_depth(depth_m: np.ndarray,
                        x1: int, y1: int, x2: int, y2: int) -> float:
    """Centre-crop + IQR median for a robust bbox depth."""
    px = int((x2 - x1) * 0.25)
    py = int((y2 - y1) * 0.25)
    roi = depth_m[y1+py : y2-py, x1+px : x2-px].flatten()
    if roi.size == 0:
        return 0.0
    q25, q75 = np.percentile(roi, 25), np.percentile(roi, 75)
    iqr   = q75 - q25
    clean = roi[(roi >= q25 - 1.5*iqr) & (roi <= q75 + 1.5*iqr)]
    return float(np.median(clean)) if clean.size > 0 else float(np.median(roi))


# ─────────────────────────────────────────────────────────────
#  PREDICT DEPTH — MODEL 1
# ─────────────────────────────────────────────────────────────

@torch.no_grad()
def predict_unet(img_rgb: np.ndarray) -> np.ndarray:
    """Returns float32 [0,1] depth at original image size."""
    if _unet is None:
        return np.zeros(img_rgb.shape[:2], dtype=np.float32)
    H, W   = img_rgb.shape[:2]
    pil    = Image.fromarray(img_rgb).resize((256, 256), Image.BILINEAR)
    tensor = _IMG_TF(pil).unsqueeze(0).to(DEVICE)
    pred   = _unet(tensor)[0, 0].cpu().numpy()
    return cv2.resize(pred, (W, H), interpolation=cv2.INTER_LINEAR)


# ─────────────────────────────────────────────────────────────
#  PREDICT DEPTH — MODEL 2 (MiDaS)
# ─────────────────────────────────────────────────────────────

@torch.no_grad()
def predict_midas(img_rgb: np.ndarray) -> np.ndarray:
    """Returns float32 [0,1] depth — smoothed."""
    if _midas is None:
        return np.zeros(img_rgb.shape[:2], dtype=np.float32)
    inp = _midas_tf(img_rgb).to(DEVICE)
    if inp.ndim == 3:
        inp = inp.unsqueeze(0)
    raw = _midas(inp)
    raw = F.interpolate(raw.unsqueeze(1), size=img_rgb.shape[:2],
                        mode="bicubic", align_corners=False).squeeze().cpu().numpy()
    raw = 1.0 / (raw + 1e-6)
    return _smooth(_norm(raw))


# ─────────────────────────────────────────────────────────────
#  DETECT OBJECTS (YOLO)
# ─────────────────────────────────────────────────────────────

def detect_objects(img_path: str,
                   depth_map: np.ndarray,
                   max_depth_m: float,
                   conf: float = 0.30) -> List[Dict]:
    """Run YOLO and attach distance to each detection."""
    if _yolo is None:
        return []

    H, W     = depth_map.shape[:2]
    depth_m  = depth_map * max_depth_m
    results  = _yolo.predict(img_path, conf=conf, verbose=False)[0]
    dets: List[Dict] = []

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W-1, x2), min(H-1, y2)
        cls_id  = int(box.cls[0])
        conf_v  = float(box.conf[0])
        name    = results.names[cls_id]
        dist_m  = _robust_bbox_depth(depth_m, x1, y1, x2, y2)
        dets.append({"class": name, "conf": conf_v,
                     "bbox": (x1, y1, x2, y2), "dist_m": dist_m})

    # Remove duplicates of same class within 0.4m
    seen: Dict[str, list] = {}
    filtered = []
    for d in sorted(dets, key=lambda x: x["conf"], reverse=True):
        cls, dist = d["class"], d["dist_m"]
        if cls not in seen or all(abs(dist - s) > 0.4 for s in seen[cls]):
            seen.setdefault(cls, []).append(dist)
            filtered.append(d)
    return filtered


# ─────────────────────────────────────────────────────────────
#  ANNOTATE IMAGE WITH BOXES
# ─────────────────────────────────────────────────────────────

_RISK_COLORS = {
    "CRITICAL": (220,  38,  38),
    "WARNING":  (234, 179,   8),
    "CAUTION":  (249, 115,  22),
    "SAFE":     ( 34, 197,  94),
}

def _risk(dist_m: float) -> str:
    if dist_m <= 1.0:  return "CRITICAL"
    if dist_m <= 2.5:  return "WARNING"
    if dist_m <= 5.0:  return "CAUTION"
    return "SAFE"

def annotate(img_rgb: np.ndarray,
             dets: List[Dict],
             depth_map: np.ndarray) -> np.ndarray:
    """Draw depth overlay + coloured bounding boxes."""
    depth_col = _colormap(depth_map, "plasma")
    canvas    = cv2.addWeighted(img_rgb, 0.50, depth_col, 0.50, 0)

    for det in dets:
        x1, y1, x2, y2 = det["bbox"]
        level  = _risk(det["dist_m"])
        color  = _RISK_COLORS[level]
        label  = f"{det['class']}  {det['dist_m']:.2f} m"

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        ly = max(y1 - 4, th + 6)
        cv2.rectangle(canvas, (x1, ly-th-4), (x1+tw+8, ly+2), color, -1)
        cv2.putText(canvas, label, (x1+4, ly-2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2, cv2.LINE_AA)
        cx, cy = (x1+x2)//2, (y1+y2)//2
        cv2.circle(canvas, (cx, cy), 5, (255,255,255), -1)
        cv2.circle(canvas, (cx, cy), 3, color, -1)

    return canvas


# ─────────────────────────────────────────────────────────────
#  MAIN RUN  (called by app.py)
# ─────────────────────────────────────────────────────────────

def run(img_rgb: np.ndarray,
        img_path: str,
        max_depth_m: float = 10.0,
        conf: float        = 0.30,
        cmap: str          = "plasma"):
    """
    Full pipeline.
    Returns:
      depth1_img  : uint8 RGB colourmap — Model 1
      depth2_img  : uint8 RGB colourmap — Model 2
      annotated   : uint8 RGB — depth overlay + boxes
      dets        : list of detection dicts
    """
    depth1 = predict_unet(img_rgb)
    depth2 = predict_midas(img_rgb)

    # Ensemble (40% U-Net + 60% MiDaS)
    d2r    = cv2.resize(depth2, (depth1.shape[1], depth1.shape[0]))
    ens    = _norm(0.4 * depth1 + 0.6 * d2r)

    dets        = detect_objects(img_path, ens, max_depth_m, conf)
    annotated   = annotate(img_rgb, dets, ens)

    return (
        _colormap(depth1, cmap),
        _colormap(depth2, cmap),
        _colormap(ens,    cmap),
        annotated,
        dets,
        ens,             # raw ensemble for click-to-measure
    )


def pixel_depth(depth_map: np.ndarray,
                x: int, y: int,
                max_depth_m: float) -> float:
    """Return depth in metres at pixel (x, y) using a 5px patch."""
    H, W = depth_map.shape[:2]
    x = int(np.clip(x, 0, W-1))
    y = int(np.clip(y, 0, H-1))
    r = 5
    patch = depth_map[max(0,y-r):min(H,y+r), max(0,x-r):min(W,x+r)]
    return float(np.median(patch)) * max_depth_m
