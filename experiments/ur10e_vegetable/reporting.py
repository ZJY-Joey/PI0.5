"""TensorBoard diagnostics for a fixed ten-action validation window in each stage."""

import numpy as np
from PIL import Image
from PIL import ImageDraw
import torch
from torch.utils.data import default_collate

from data import model_inputs


@torch.no_grad()
def validation_preview(writer, model, dataset, tokenizer, config, device, step):
    # One window per stage, centered on the first gripper transition when possible.
    seen = set()
    model.eval()
    try:
        for idx, episode in enumerate(dataset.episodes):
            stage = episode["stage"]
            if stage in seen:
                continue
            seen.add(stage)
            _, _, actions = dataset._episode(idx)  # noqa: SLF001 - reuse the Parquet action cache.
            changes = np.flatnonzero(np.diff(actions[:, 6] > 0))
            middle = int(changes[0]) if len(changes) else len(actions) // 2
            start = int(np.clip(middle - 4, 0, episode["valid_starts"] - 1))
            sample = dataset[(dataset.ends[idx - 1] if idx else 0) + start]
            obs, target = model_inputs(default_collate([sample]), tokenizer, config, device)
            generator = torch.Generator().manual_seed(42 + stage)
            noise = torch.randn(target.shape, generator=generator).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                prediction = model.sample_actions(device, obs, noise=noise)
            stats = dataset.norm["actions"]
            lo, hi = np.asarray(stats["q01"]), np.asarray(stats["q99"])
            curves = np.stack([sample["actions"], prediction[0, :, :7].float().cpu().numpy()])
            curves = (curves + 1) * (hi - lo + 1e-6) / 2 + lo
            for dim, label, scale in ((2, "tcp_z_mm", 1000), (6, "gripper", 1)):
                values = curves[:, :, dim] * scale
                canvas = Image.new("RGB", (320, 112), "white")
                draw = ImageDraw.Draw(canvas)
                draw.text((3, 2), f"{label}   blue=demo  orange=prediction", fill="black")
                low, high = values.min(), values.max()
                for series, color in zip(values, ("#2166ac", "#d95f02"), strict=True):
                    points = [(10 + i * 33, 85 - 60 * (v - low) / max(high - low, 1e-6)) for i, v in enumerate(series)]
                    draw.line(points, fill=color, width=2)
                draw.text((3, 93), f"min {low:.3f}  max {high:.3f}", fill="black")
                writer.add_image(f"validation/stage{stage}/{label}", np.asarray(canvas), step, dataformats="HWC")
    finally:
        model.train()
