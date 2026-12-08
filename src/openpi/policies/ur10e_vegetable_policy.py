"""Map the UR10e vegetable demonstration and deployment fields to OpenPI."""

import numpy as np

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


class VegetableInputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        external = _rgb_image(data["image"])
        inputs = {
            "state": np.asarray(data["state"]),
            "image": {
                "base_0_rgb": external,
                "left_wrist_0_rgb": _rgb_image(data["wrist_image"]),
                "right_wrist_0_rgb": np.zeros_like(external),
            },
            "image_mask": {"base_0_rgb": np.True_, "left_wrist_0_rgb": np.True_, "right_wrist_0_rgb": np.False_},
        }
        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"])
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]
        return inputs


class VegetableOutputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"])[..., :ACTION_DIM]}
