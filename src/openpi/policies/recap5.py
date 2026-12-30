"""RECAP-5 prompt routing and batched classifier-free guidance for UR10e RTC v2.

The checkpoint marker, never the directory name or the recording flag, enables this path.
Keep torch imports lazy so a hardware-free launcher can check the manifest with system Python.
"""

# ruff: noqa: SLF001 - this adapter wraps Policy internals and pi0 denoising without altering other tasks.
import copy
import hashlib
import json
import math
from pathlib import Path

CONFIG = "pi05_ur10e_yellow_block_slot1_rtc_full76_vlm_lora_from_base"
PROMPT = "Insert the yellow block into the first slot of the tray."
POSITIVE = PROMPT + " Advantage: positive"
MARKER = "ur10e_recap5_positive_cfg_v1"
DEFAULT_SCALE = 1.5
NORM = "assets/ur10e_yellow_block_slot_20261210_rtc_full76/train/norm_stats.json"
TOKENIZER = "8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6"


def scale_value(value):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
        raise ValueError("RECAP CFG scale must be finite and nonnegative")
    return float(value)


def resolve_scale(root, config, rtc, requested=None):
    """Fail closed for a partial/mismatched CFG export or a scale requested on a plain policy."""
    if config == CONFIG:
        root = Path(root)
        with (root / "model.safetensors").open("rb") as stream:
            size = int.from_bytes(stream.read(8), "little")
            if not 0 < size < 16_000_000:
                raise ValueError("Invalid V2 model header")
            marker = json.loads(stream.read(size)).get("__metadata__", {}).get("openpi_policy")
        spec_file = root / "config.json"
        spec = json.loads(spec_file.read_text()) if spec_file.exists() else {}
        if marker == MARKER or spec.get("algorithm") == MARKER or spec.get("name") == "recap5":
            if marker != MARKER or spec.get("algorithm") != MARKER or spec.get("config") != CONFIG:
                raise ValueError("Mismatched RECAP-5 metadata. Keep config.json with its model.")
            if rtc != "v2" or spec.get("positive_prompt") != POSITIVE or spec.get("base_prompt") != PROMPT:
                raise ValueError("RECAP-5 requires RTC v2 and its original task and condition")
            if spec.get("tokenizer") != TOKENIZER or spec.get("norm_path") != NORM:
                raise ValueError("Incompatible RECAP-5 tokenizer or assets")
            if hashlib.sha256((root / NORM).read_bytes()).hexdigest() != spec["parent"]["norm_sha256"]:
                raise ValueError("RECAP-5 normalization mismatch")
            return scale_value(spec["cfg_scale"] if requested is None else requested)
    if requested is not None:
        raise ValueError("--cfg-scale requires an advantage-conditioned RECAP-5 checkpoint")
    return None


def verify_loaded(model, root):
    """Hash the actual CPU parameter bytes in file order before moving the policy to a device.

    This also catches transient media errors where a separate read of the file would
    succeed. Tied tensors occur only once in the safetensors header.
    """
    import torch  # noqa: PLC0415

    root = Path(root)
    receipt = json.loads((root / "receipt.json").read_text())
    with (root / "model.safetensors").open("rb") as stream:
        raw = stream.read(8)
        size = int.from_bytes(raw, "little")
        if not 0 < size < 16_000_000:
            raise ValueError("Invalid RECAP-5 header")
        header = stream.read(size)
    spec = json.loads(header)
    if spec.pop("__metadata__", {}).get("openpi_policy") != MARKER or receipt.get("algorithm") != MARKER:
        raise ValueError("Missing RECAP-5 model or receipt marker")
    digest = hashlib.sha256(raw + header)
    state = model.state_dict()
    offset = 0
    for name, info in sorted(spec.items(), key=lambda item: item[1]["data_offsets"][0]):
        value = state[name]
        if info["data_offsets"] != [offset, offset + value.nbytes] or value.device.type != "cpu":
            raise ValueError(f"Incompatible RECAP-5 parameter layout for {name}")
        digest.update(value.contiguous().reshape(-1).view(torch.uint8).numpy())
        offset += value.nbytes
    if offset + 8 + size != receipt.get("size") or digest.hexdigest() != receipt.get("sha256"):
        raise ValueError("RECAP-5 loaded weights failed SHA-256. Check the drive and use a verified local copy.")


def mix_velocity(plain, positive, scale):
    return plain + scale * (positive - plain)


def conditioned_inputs(transform, raw, scale):
    import numpy as np  # noqa: PLC0415 - system Python also runs the header check

    if str(raw.get("prompt", PROMPT)).strip() != PROMPT or "advantage" in raw:
        raise ValueError("Supply the plain yellow-block instruction. RECAP-5 sets the condition.")
    if scale == 1.0:
        return transform(dict(raw, prompt=POSITIVE))
    plain = transform(dict(raw, prompt=PROMPT))
    if scale == 0.0:
        return plain
    positive = transform(dict(raw, prompt=POSITIVE))
    if np.array_equal(plain["tokenized_prompt"], positive["tokenized_prompt"]):
        raise ValueError("Missing positive condition after tokenization")
    # Pack two token sequences as one long vector for the normal Policy input batching.
    for key in ("tokenized_prompt", "tokenized_prompt_mask"):
        plain[key] = np.concatenate((plain[key], positive[key]))
    return plain


def sample_guided(model, scale, device, observation, *, num_steps, noise=None, prefix_actions=None, prefix_delay=0):
    """One shared noisy trajectory, one paired KV cache, two velocity predictions per Euler step."""
    import torch  # noqa: PLC0415 - system Python also runs the header check

    from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks  # noqa: PLC0415

    with torch.no_grad():
        images, masks, tokens, valid, state = model._preprocess_observation(observation, train=False)
        batch = state.shape[0]
        horizon, width = model.config.action_horizon, model.config.action_dim
        if tokens.shape[-1] != 2 * model.config.max_token_len or num_steps < 1:
            raise ValueError("Expected paired CFG tokens and positive denoise steps")
        if noise is None:
            noise = model.sample_noise((batch, horizon, width), device)
        if tuple(noise.shape) != (batch, horizon, width):
            raise ValueError("Invalid CFG noise dimensions")
        if not 0 <= prefix_delay <= model.config.rtc_training_max_delay:
            raise ValueError("Invalid RTC delay")
        if prefix_delay and prefix_actions is None:
            raise ValueError("Missing RTC prefix")

        def twice(x):
            return torch.cat((x, x), dim=0)

        embs, pad, att = model.embed_prefix(
            [twice(x) for x in images],
            [twice(x) for x in masks],
            torch.cat(tokens.chunk(2, dim=-1)),
            torch.cat(valid.chunk(2, dim=-1)),
        )
        net = model.paligemma_with_expert
        net.paligemma.language_model.config._attn_implementation = "eager"
        _, cache = net.forward(
            attention_mask=model._prepare_attention_masks_4d(make_att_2d_masks(pad, att)),
            position_ids=torch.cumsum(pad, dim=1) - 1,
            past_key_values=None,
            inputs_embeds=[embs, None],
            use_cache=True,
        )
        x = noise
        if prefix_delay:
            fixed = torch.zeros_like(x)
            fixed[:, :prefix_delay, : prefix_actions.shape[-1]] = prefix_actions[:, :prefix_delay]
            mask = (torch.arange(horizon, device=device)[None, :] < prefix_delay).expand(batch, -1)
            x = torch.where(mask[..., None], fixed, x)
        dt = torch.tensor(-1.0 / num_steps, dtype=torch.float32, device=device)
        time = torch.tensor(1.0, dtype=torch.float32, device=device)
        pair_state = twice(state)
        for _ in range(num_steps):
            ts = time.expand(batch)
            if prefix_delay:
                ts = torch.where(mask, 0.0, time)
            velocity = model.denoise_step(pair_state, pad, cache, twice(x), twice(ts))
            plain, pos = velocity.chunk(2, dim=0)
            x = x + dt * mix_velocity(plain, pos, scale)
            if prefix_delay:
                x = torch.where(mask[..., None], fixed, x)
            time += dt
        if not torch.isfinite(x).all():
            raise ValueError("Nonfinite guided actions")
        return x


def guided_policy(policy, scale):
    """Return an independent policy adapter sharing the loaded weights with the base."""
    if scale is None:
        return policy
    scale = scale_value(scale)
    if policy._rtc_mode != "v2" or not policy._is_pytorch_model:
        raise ValueError("RECAP-5 inference requires PyTorch RTC v2")
    if (policy.metadata or {}).get("recap_algorithm") == MARKER:
        raise ValueError("Refusing duplicate RECAP-5 conditioning")
    result = copy.copy(policy)
    result._input_transform = lambda raw: conditioned_inputs(policy._input_transform, raw, scale)
    if scale not in (0.0, 1.0):
        result._sample_actions = lambda *a, **kw: sample_guided(policy._model, scale, *a, **kw)
    result._metadata = {
        **(policy.metadata or {}),
        "recap_algorithm": MARKER,
        "recap_cfg_scale": scale,
        "default_advantage": "positive" if scale else "unconditional",
    }
    return result


if __name__ == "__main__":
    # The deployment drive also carries a system-Python launcher without the ML environment.
    import sys

    _, path, name, mode, setting = sys.argv
    value = resolve_scale(path, name, mode, float(setting) if setting else None)
    print("" if value is None else value)
