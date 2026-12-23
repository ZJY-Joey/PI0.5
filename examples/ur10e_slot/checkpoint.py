"""Resolve slot models without importing torch or executing checkpoint pickles."""

import argparse
import json
from pathlib import Path
import pickletools
import re
import sys
import zipfile

PREFIX = "pi05_ur10e_yellow_"
NAME = re.compile(
    PREFIX + r"(?:real_recap|v3_(?:sim|mix)|v4_(?:sim|mix|ft|ft_mix)|v5_(?:base|sim|recap|joint)|"
    r"block_slot1_(?:rtc_(?:52_12_12|full76)_(?:action_expert|vlm_lora(?:_from_base)?)|vlm_lora(?:_from_base)?))"
)


def resolve(path, explicit=""):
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
    norm = path / "assets" / asset / "norm_stats.json"
    stats = json.loads(norm.read_text())["norm_stats"]
    for field in ("state", "actions"):
        if any(len(stats[field][key]) != 7 for key in ("q01", "q99")):
            raise ValueError(f"错误的 7 维归一化 {norm}")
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
