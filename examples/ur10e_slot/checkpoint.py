"""Resolve slot models without importing torch or executing checkpoint pickles."""

import argparse
import json
from pathlib import Path
import pickletools
import re
import sys
import zipfile

PREFIX = "pi05_ur10e_yellow_"
FULL76_CONFIG = PREFIX + "block_slot1_rtc_full76_vlm_lora_from_base"
FULL76_ASSET = "ur10e_yellow_block_slot_20261210_rtc_full76/train"
NAME = re.compile(
    PREFIX + r"(?:real_recap|v3_(?:sim|mix)|v4_(?:sim|mix|ft|ft_mix)|v5_(?:base|sim|recap|joint)|"
    r"block_slot1_(?:rtc_(?:52_12_12|full76)_(?:action_expert|vlm_lora(?:_from_base)?)|vlm_lora(?:_from_base)?))"
)


CBR_CONFIG = "pi05_ur10e_yellow_cbr_full76_4000"
CBR_FILE = "best_action_expert.safetensors"
CBR_PROMPT = "Insert the yellow block into the first slot of the tray."


def validate_size(file):
    if not file.is_absolute() or not file.is_file():
        raise ValueError(f"缺少权重 {file}")
    with file.open("rb") as stream:
        header_size = int.from_bytes(stream.read(8), "little")
        if not 0 < header_size <= 16_000_000:
            raise ValueError(f"错误的权重头 {file}")
        header = json.loads(stream.read(header_size))
    end = max(t["data_offsets"][1] for k, t in header.items() if k != "__metadata__")
    if file.stat().st_size != 8 + header_size + end:
        raise ValueError(f"权重尚未拷贝完整 {file}")


def resolve_cbr(path, explicit=""):
    """Validate the legacy delta, its base and the task before any hardware startup."""
    cfg = json.loads((path / "config.json").read_text())
    best = json.loads((path / "best_metrics.json").read_text())
    if (
        explicit not in ("", CBR_CONFIG)
        or best["step"] != 4000
        or cfg["experiment_name"] != "ur10e_yellow_block_slot1_vlm_lora_rtc_h50_full76"
        or cfg["task_prompt"] != CBR_PROMPT
        or cfg["action_horizon"] != 50
        or cfg["rtc_max_delay"] < 5
        or any(s.endswith(".partial") for s in path.parts)
    ):
        raise ValueError("需要黄块 full76 的 CBR 4000 步权重、50 步动作和训练时 RTC")
    for file in (path / CBR_FILE, Path(cfg["base_weights"])):
        validate_size(file)
    validate_norm(path / "norm_stats.json")
    return CBR_CONFIG


def validate_norm(norm):
    stats = json.loads(norm.read_text())["norm_stats"]
    for field in ("state", "actions"):
        if any(len(stats[field][key]) != 7 for key in ("q01", "q99")):
            raise ValueError(f"错误的 7 维归一化 {norm}")


def resolve(path, explicit=""):
    if (path / CBR_FILE).exists() and not (path / "model.safetensors").exists():
        return resolve_cbr(path, explicit)
    if not (path / "model.safetensors").is_file() or (path / "model.safetensors").stat().st_size == 0:
        raise ValueError(f"找不到权重 {path}/model.safetensors")
    if any(s.endswith(".partial") for s in path.parts):
        raise ValueError("权重仍在传输")
    names = {explicit} if explicit else set()
    meta = path / "metadata.pt"
    if meta.exists():
        with zipfile.ZipFile(meta) as archive:
            (entry,) = (p for p in archive.infolist() if p.filename.endswith("/data.pkl"))
            if entry.file_size > 8_000_000:
                raise ValueError("metadata.pt 过大")
            names.update(
                x for _, x, _ in pickletools.genops(archive.read(entry)) if isinstance(x, str) and NAME.fullmatch(x)
            )
    sources = path / "sources.json"
    if sources.exists():
        names.add(json.loads(sources.read_text())["config"])
    if len(names) != 1 or not NAME.fullmatch(next(iter(names))):
        raise ValueError(f"无法确认唯一的黄块配置 {names}。请检查元数据或指定 --config")
    cfg = names.pop()
    if cfg == FULL76_CONFIG:
        validate_size(path.resolve() / "model.safetensors")
        validate_norm(path / "assets" / FULL76_ASSET / "norm_stats.json")
        return cfg
    version, variant = cfg.removeprefix(PREFIX).split("_", 1)
    if version in ("real", "block"):
        # This preflight also runs under system Python before activating the model environment.
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
        from openpi.training.recap import real  # noqa: PLC0415

        if cfg == real.CONFIG:
            from openpi.training.recap.real import checkpoint  # noqa: PLC0415

            checkpoint.check(path)
            return cfg
        asset = real.parent_asset(cfg)
    elif version == "v5":
        if not sources.is_file():
            raise ValueError("缺少 V5 sources.json")
        asset = "yellow_v5/train"
    else:
        asset = f"yellow_{version}_" + ("mix" if variant in ("mix", "ft_mix") else "sim") + "/train"
    validate_norm(path / "assets" / asset / "norm_stats.json")
    return cfg


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("config", nargs="?", default="")
    args = parser.parse_args()
    try:
        print(resolve(args.path, args.config))
    except (ValueError, TypeError, IndexError, KeyError, AttributeError, OSError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))
