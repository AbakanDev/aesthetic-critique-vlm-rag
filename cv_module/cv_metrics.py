import os, json, cv2, numpy as np
from pathlib import Path

def load_norm(path, long_side=512):
    img = cv2.imread(path)
    if img is None:
        return None
    h, w = img.shape[:2]
    s = long_side / max(h, w)
    return cv2.resize(img, (round(w*s), round(h*s)), interpolation=cv2.INTER_AREA)

def measure(path):
    img = load_norm(path)
    if img is None:
        return None
    y = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)[..., 0]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    H, W = y.shape
    hist, _ = np.histogram(y, bins=[0, 26, 90, 166, 230, 256])
    tone = hist / y.size * 100
    yf = y.astype(np.float64)
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    noise = np.sqrt(np.pi/2) / (6*(W-2)*(H-2)) * np.abs(cv2.filter2D(yf, -1, k)).sum()
    return {
        "file": os.path.basename(path), "size": f"{W}x{H}",
        "mean_luma": float(y.mean()), "rms_contrast": float(y.std()),
        "highlight_clip_pct": float((y >= 250).mean()*100),
        "shadow_clip_pct": float((y <= 5).mean()*100),
        "tone_blacks": float(tone[0]), "tone_shadows": float(tone[1]),
        "tone_mids": float(tone[2]), "tone_highs": float(tone[3]),
        "tone_whites": float(tone[4]),
        "mean_sat": float(hsv[..., 1].mean()),
        "laplacian_var": float(cv2.Laplacian(y, cv2.CV_64F).var()),
        "noise_sigma": float(noise),
    }

def load_thresholds(path=None):
    """Load thresholds from this module by default, independent of cwd."""
    path = Path(path) if path is not None else Path(__file__).with_name("thresholds.json")
    with path.open(encoding="utf-8") as f:
        return json.load(f)

def describe(m, th, lang="vi"):
    """Trả nhãn mô tả trung tính. KHÔNG phán đoán đúng/sai."""
    out = {"is_gray": m["mean_sat"] < 3}
    for k in ["mean_luma", "rms_contrast", "mean_sat", "noise_sigma", "laplacian_var"]:
        if k == "mean_sat" and out["is_gray"]:
            continue                                   # ảnh đen trắng: bỏ nhãn bão hòa
        i = int(np.searchsorted(th[k]["cuts"], m[k], side="right"))
        out[k] = th[k][lang][i]
    out["highlight_clip_pct"] = round(m["highlight_clip_pct"], 1)
    out["shadow_clip_pct"] = round(m["shadow_clip_pct"], 1)
    return out
