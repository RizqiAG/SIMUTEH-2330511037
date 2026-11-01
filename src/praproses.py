"""praproses.py: rangkaian praproses SIMUTEH (dipakai ulang mulai P5)."""
import json
import cv2
import numpy as np

PARAM_BAWAAN = {
    "lebar": 640,        # sampling: lebar citra kerja (piksel)
    "gamma": 1.0,        # < 1 mencerahkan, > 1 menggelapkan
    "clahe_clip": 2.0,   # 0 berarti CLAHE tidak dipakai
    "clahe_tile": 8,
    "penapis": "median",  # "none", "rerata", "gaussian", "median"
    "kernel": 3,
    "sigma": 1.0,
    "tajam_k": 0.0,      # 0 berarti tanpa penajaman
}


def praproses(img_bgr, p=None):
    """Urutan: ubah ukuran -> gamma -> CLAHE kanal V -> redam derau -> tajamkan."""
    p = {**PARAM_BAWAAN, **(p or {})}

    h, w = img_bgr.shape[:2]
    lebar = int(p["lebar"])
    tinggi = max(1, int(round(h * lebar / w)))
    img = cv2.resize(img_bgr, (lebar, tinggi), interpolation=cv2.INTER_AREA)

    if p["gamma"] != 1:
        lut = np.array([255 * (i / 255) ** p["gamma"] for i in range(256)])
        lut = lut.clip(0, 255).astype(np.uint8)
        img = cv2.LUT(img, lut)

    if p["clahe_clip"] > 0:
        t = int(p["clahe_tile"])
        clahe = cv2.createCLAHE(clipLimit=p["clahe_clip"], tileGridSize=(t, t))
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hsv[:, :, 2] = clahe.apply(hsv[:, :, 2])
        img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    k = int(p["kernel"])
    if p["penapis"] == "rerata":
        img = cv2.blur(img, (k, k))
    elif p["penapis"] == "gaussian":
        img = cv2.GaussianBlur(img, (k, k), p["sigma"])
    elif p["penapis"] == "median":
        img = cv2.medianBlur(img, k)

    if p["tajam_k"] > 0:
        kabur = cv2.GaussianBlur(img, (0, 0), p["sigma"])
        img = cv2.addWeighted(img, 1 + p["tajam_k"], kabur, -p["tajam_k"], 0)

    return img


def simpan_param(p, path="../hasil/param_praproses.json"):
    with open(path, "w") as f:
        json.dump({**PARAM_BAWAAN, **p}, f, indent=2)
