"""Shared UR10e camera layout and RGB letterboxing used by export and inference."""

import numpy as np
from PIL import Image

FPS = 30
CAMERAS = {"image": "opst_cam", "wrist_image": "wrist_cam"}


def rgb224(img):
    if not isinstance(img, Image.Image):
        img = Image.fromarray(img)
    img = img.convert("RGB")
    scale = max(img.width / 224, img.height / 224)
    w, h = int(img.width / scale), int(img.height / scale)
    padded = Image.new("RGB", (224, 224))
    padded.paste(img.resize((w, h), Image.Resampling.BILINEAR), ((224 - w) // 2, (224 - h) // 2))
    return np.asarray(padded)
