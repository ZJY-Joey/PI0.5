"""Vegetable task: shared observation, rotation and sample contracts for training and deployment."""
from pathlib import Path
import io
import json
import numpy as np
from PIL import Image

FPS = 30
HORIZON = 10
CAMERAS = {"image": "opst_cam", "wrist_image": "wrist_cam"}
ROTATION_REFERENCE = np.array([np.pi / np.sqrt(2), np.pi / np.sqrt(2), 0.])
TASK = "Place the vegetable in the basket."

def pose_on_home_branch(values):
    x = np.array(values, dtype=np.float64, copy=True)
    v = x[..., 3:6]
    theta = np.linalg.norm(v, axis=-1, keepdims=True)
    direction = v / np.maximum(theta, 1e-12)
    turns = np.rint(((direction @ ROTATION_REFERENCE)[..., None] - theta) / (2 * np.pi))
    x[..., 3:6] = v + 2 * np.pi * turns * direction
    return x.astype(np.float32)

def rgb224(img):
    if not isinstance(img, Image.Image):
        img = Image.fromarray(img)
    img = img.convert("RGB")
    scale = max(img.width / 224, img.height / 224)
    w, h = int(img.width / scale), int(img.height / scale)
    padded = Image.new("RGB", (224, 224))
    padded.paste(img.resize((w, h), Image.Resampling.BILINEAR), ((224-w)//2,(224-h)//2))
    return np.asarray(padded)

def weak_pair(images, brightness, contrast):
    # Same change for both views. Preserve the zero-valued letterbox of the 640x480 cameras.
    if not (.95 <= brightness <= 1.05 and .95 <= contrast <= 1.05):
        raise ValueError("Photometric gain outside configured range")
    result=[]
    for image in images:
        assert image.shape==(224,224,3)
        out=image.copy()
        roi=image[28:196].astype(np.float32)
        center=roi.mean(axis=(0,1),keepdims=True)
        out[28:196]=np.clip(np.rint((center+(roi-center)*contrast)*brightness),0,255).astype(np.uint8)
        result.append(out)
    return result

def normalize(x, stats):
    x = np.asarray(x, dtype=np.float32)
    lo,hi=(np.asarray(stats[k],np.float32) for k in ("q01","q99"))
    return ((x-lo)/(hi-lo+1e-6)*2-1).astype(np.float32)

def deployment_inputs(root, raw_state, external, wrist):
    stats=json.loads((Path(root)/"norm_stats.json").read_text())["norm_stats"]
    return {"state":normalize(pose_on_home_branch(raw_state),stats["state"]),
            "image":rgb224(external),"wrist_image":rgb224(wrist),"prompt":TASK}

def deployment_actions(root, predicted):
    stats=json.loads((Path(root)/"norm_stats.json").read_text())["norm_stats"]["actions"]
    lo,hi=(np.asarray(stats[k],np.float32) for k in ("q01","q99"))
    return (np.asarray(predicted,np.float32)[...,:7]+1)/2*(hi-lo+1e-6)+lo
