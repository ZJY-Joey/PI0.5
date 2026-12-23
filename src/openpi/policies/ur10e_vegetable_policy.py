"""Map the UR10e vegetable demonstration and deployment fields to OpenPI."""

import dataclasses

import numpy as np
from PIL import Image

from openpi import transforms

PROMPT = "Place the vegetable in the basket."
ACTION_DIM = 7


def _rgb_image(value) -> np.ndarray:
    image = np.asarray(value)
    if image.shape[0] == 3:
        image = np.moveaxis(image, 0, -1)
    if np.issubdtype(image.dtype, np.floating):
        image = np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)
    return image


@dataclasses.dataclass(frozen=True)
class AdvantagePrompt(transforms.DataTransformFn):
    """Training supplies -1, 0 (unconditional) or +1. Default to positive in eval and serving."""

    default_prompt: str

    def __call__(self, data: dict) -> dict:
        label = np.asarray(data.get("advantage", 1)).item()
        if label not in (-1, 0, 1):
            raise ValueError("Invalid advantage condition")
        prompt = str(np.asarray(data.get("prompt", self.default_prompt)).item())
        if "advantage:" in prompt.lower():
            raise ValueError("Supply a plain task prompt. The policy supplies the advantage.")
        if label:
            prompt += " Advantage: positive" if label > 0 else " Advantage: negative"
        return {**data, "prompt": prompt}


@dataclasses.dataclass(frozen=True)
class VegetableInputs(transforms.DataTransformFn):
    letterbox: bool = False

    def __call__(self, data: dict) -> dict:
        external = _rgb_image(data["image"])
        wrist = _rgb_image(data["wrist_image"])
        if self.letterbox:
            external, wrist = (_letterbox_rgb224(image) for image in (external, wrist))
        inputs = {
            "state": np.asarray(data["state"]),
            "image": {
                "base_0_rgb": external,
                "left_wrist_0_rgb": wrist,
                "right_wrist_0_rgb": np.zeros_like(external),
            },
            "image_mask": {"base_0_rgb": np.True_, "left_wrist_0_rgb": np.True_, "right_wrist_0_rgb": np.False_},
        }
        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"])
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]
        return inputs


def _letterbox_rgb224(image: np.ndarray) -> np.ndarray:
    if image.shape == (224, 224, 3):
        return image
    rgb = Image.fromarray(image).convert("RGB")
    scale = max(rgb.width / 224, rgb.height / 224)
    width, height = int(rgb.width / scale), int(rgb.height / scale)
    canvas = Image.new("RGB", (224, 224))
    canvas.paste(rgb.resize((width, height), Image.Resampling.BILINEAR), ((224 - width) // 2, (224 - height) // 2))
    return np.asarray(canvas)


class WeakPairedPhotometric(transforms.DataTransformFn):
    """Match the CBR training augmentation and preserve the 4:3 cameras' letterbox."""

    def __call__(self, data: dict) -> dict:
        brightness = np.random.uniform(0.93, 1.07)
        contrast = np.random.uniform(0.93, 1.07)
        saturation = np.random.uniform(0.95, 1.05)
        images = dict(data["image"])
        for key in ("base_0_rgb", "left_wrist_0_rgb"):
            image = images[key].copy()
            roi = image[28:196].astype(np.float32)
            mean = roi.mean(axis=(0, 1), keepdims=True)
            roi = mean + (roi - mean) * contrast
            gray = roi.mean(axis=-1, keepdims=True)
            roi = gray + (roi - gray) * saturation
            image[28:196] = np.clip(np.rint(roi * brightness), 0, 255).astype(np.uint8)
            images[key] = image
        return {**data, "image": images}


class V4Photometric(transforms.DataTransformFn):
    """Independent per-camera photometric jitter and mild sensor noise preserving the 4:3 letterbox."""

    def __call__(self, data: dict) -> dict:
        images = dict(data["image"])
        for key in ("base_0_rgb", "left_wrist_0_rgb"):
            image = images[key].copy()
            roi = image[28:196].astype(np.float32)
            brightness = np.random.uniform(0.85, 1.15)
            contrast = np.random.uniform(0.85, 1.15)
            saturation = np.random.uniform(0.88, 1.12)
            rgb_gain = np.random.uniform(0.95, 1.05, size=(1, 1, 3)).astype(np.float32)
            mean = roi.mean(axis=(0, 1), keepdims=True)
            roi = mean + (roi - mean) * contrast
            gray = roi.mean(axis=-1, keepdims=True)
            roi = gray + (roi - gray) * saturation
            roi = roi * (brightness * rgb_gain)
            if np.random.random() < 0.5:
                sigma = np.random.uniform(0.5, 3.0)
                roi = roi + np.random.normal(0.0, sigma, size=roi.shape).astype(np.float32)
            image[28:196] = np.clip(np.rint(roi), 0, 255).astype(np.uint8)
            images[key] = image
        return {**data, "image": images}


class VegetableOutputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"])[..., :ACTION_DIM]}
