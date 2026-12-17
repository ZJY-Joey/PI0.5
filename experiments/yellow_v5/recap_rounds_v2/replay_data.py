"""Build versioned training inputs and validate every new value/advantage release."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import shutil

from cadence import STEPS
from export_sim_recap import convert
import numpy as np
from openpi.training.recap import HORIZON
from openpi.training.recap import new_directory
from openpi.training.recap.prepare import check_split
from openpi.training.recap.replay import Mix
from rollouts import protected_json
from shared import N_V
from shared import ROOT
from shared import RUN
from shared import digest
from shared import model_hash
from shared import read
from shared import require
from shared import write


def historical(step, group):
    root = ROOT / str(step)
    require(read(root / "DV.done")["ready"] and group in ("D", "V"), "round incomplete")
    index = read(root / "recap" / f"{group}.json")
    rows = index["episodes"]
    bound = N_V if group == "V" else read(root / "DV.done")["attempted"]
    require(index["step"] == step and index["group"] == group and len(rows) == bound, "wrong index")
    digest_ = model_hash(step)
    for r in rows:
        require(
            r["case"].startswith(group)
            and r["model_sha256"] == digest_
            and r["path"] == f"rounds/{step}/recap/{group}/{r['case']}"
            and r["split"] == {"V": "val", "D": "train"}[group],
            "invalid DAgger episode",
        )
    return rows


def metric(rows):
    require(len(rows) == N_V and all(r["split"] == "val" for r in rows), "only use fixed V scenes")
    return {k: sum(bool(r[k]) for r in rows) for k in ("success", "lifted", "grasped")} | {
        "aborts": sum(r["terminal"] == "control_abort" for r in rows)
    }


def select(candidates, reference):
    def scenes(rows):
        return sorted((r["case"], r["scene_sha256"], r["seed"]) for r in rows)

    common = scenes(reference)
    require(len(set(common)) == N_V and all(scenes(rs) == common for rs in candidates.values()), "different V seeds")
    metrics = {str(step): metric(rows) for step, rows in candidates.items()}

    def score(step):
        v = metrics[str(step)]
        return v["success"], v["lifted"], v["grasped"], -v["aborts"], -int(step)

    best = max(candidates, key=score)
    return {"selected": best, "metrics": metrics, "validation": [list(x) for x in common]}


def assemble(best, extra, recap=None, validation=None, steps=STEPS):
    require(len(extra) == 500 and (recap is None or len(recap) == 300), "bad training quota")
    require(all(row["model_sha256"] == best for row in extra), "wrong policy for first collection")
    rows = []
    for step in steps:
        for group in ("D", "V"):
            rows.extend(historical(step, group))
    rows.extend(extra)
    updated = None
    if recap is not None:
        require(validation is not None and len(validation) == N_V, "missing R1 paired validation")
        updated = recap[0]["model_sha256"]
        require(updated != best and all(r["model_sha256"] == updated for r in [*recap, *validation]), "wrong R1 policy")
        rows.extend(recap)
        rows.extend(validation)
    result = tag(rows, best, updated)
    fresh = extra if recap is None else recap
    paths = {r["path"] for r in fresh}
    for r in result:
        r["advantage_reference"] = r["split"] == "train" and r["path"] in paths
    require(sum(r["advantage_reference"] for r in result) == len(fresh), "wrong calibration population")
    require(
        sum(r.get("replay_group") == "recap" for r in result) == (300 if updated else 0), "incomplete round two update"
    )
    return result


def tag(rows, best, updated):
    out = []
    seen = set()
    for item in rows:
        row = {**item, "kind": "rollout"}
        if not row["usable_for_value"]:
            continue
        group = row["split"]
        require(
            group in ("train", "val") and row["case"].startswith("D" if group == "train" else "V"),
            "unapproved group or held-out episode",
        )
        require(row["terminal"] in ("success", "timeout") and HORIZON <= row["length"] <= 900, "bad autonomous episode")
        if group == "train":
            require(row["scene_sha256"] not in seen, "duplicate training scene")
            seen.add(row["scene_sha256"])
            h = row["model_sha256"]
            source = "best" if h == best else ("recap" if h == updated else "history")
            row = {**row, "replay_group": source}
        out.append(row)
    require(not {x["scene_sha256"] for x in out if x["split"] == "val"} & seen, "training and validation overlap")
    require(len({x["case"] for x in out if x["split"] == "train"}) == len(seen), "duplicate D case")
    require(len({x["scene_seed"] for x in out if x["split"] == "train"}) == len(seen), "duplicate D seed")
    mix = Mix.from_rows(out)
    require(mix.best_hash == best, "selected source changed")
    return out


def make_cache(folder, rows, previous=None):
    root = folder / "tmp-real"
    if not root.exists():
        prior = {}
        choices = [RUN / group / "tmp-real" / str(s) for group in ("recap_fit_v1", "recap_fit_v2") for s in STEPS]
        if previous:
            choices.append(previous)
        for choice in choices:
            if (choice / "manifest.json").is_file():
                for r in read(choice / "manifest.json"):
                    prior[r["path"]] = (choice, r)
        new_bytes = sum(x["length"] * 2 * 168 * 224 * 3 for x in rows if x["path"] not in prior)
        require(shutil.disk_usage(folder).free > new_bytes + (96 << 30), "insufficient free space for training")
        with new_directory(root) as tmp:
            cache = tmp / "cache"
            cache.mkdir()

            def stage(r):
                if r["path"] not in prior:
                    return convert(r, cache)
                old, saved = prior[r["path"]]
                require(
                    all(saved[k] == v for k, v in r.items() if k not in ("replay_group", "advantage_reference")),
                    "cache source mismatch",
                )
                for suffix in (".npy", ".npz"):
                    name = saved["name"] + suffix
                    os.link(old / "cache" / name, cache / name)
                return {**saved, **r}

            with ThreadPoolExecutor(max_workers=4) as pool:
                prepared = list(pool.map(stage, rows))
            check_split(prepared)
            write(tmp / "manifest.json", prepared)
    manifest = read(root / "manifest.json")
    check_split(manifest)
    require(len(manifest) == len(rows) and len({x["name"] for x in manifest}) == len(rows), "bad manifest size")
    for new, old in zip(manifest, rows, strict=True):
        require(all(new[k] == v for k, v in old.items()), "changed episode")
    protected_json(folder / "manifest.json", manifest)
    mix = Mix.from_rows(manifest)
    summary = {
        "episodes": mix.episodes,
        "policy_draws": mix.cumulative(13000),
        "val": sum(r["split"] == "val" for r in manifest),
        "manifest_sha256": digest(root / "manifest.json"),
    }
    protected_json(folder / "data.json", summary)
    return root


def audit_labels(root, labels, epochs=8):
    rows = read(root / "manifest.json")
    report = read(labels / "report.json")
    mix = Mix.from_rows(rows)
    require(
        report["initial_value_sha256"] is None
        and report.get("label_rule") == "drop_autonomous_timeout_end_v1"
        and report["schema"] == 1
        and report["horizon"] == 50
        and report["limit"] == 900
        and report["quantile"] == 0.6
        and report["bins"] == 201
        and report["value_range"] == [-1, 0]
        and report["reward_scale"] == 1800
        and report["time_cost"] == -1 / 1800
        and report["terminal_failure"] == -0.5
        and report["terminal_success"] == 0
        and report["manual_windows"] == 0,
        "value model settings changed",
    )
    for key, file in (
        ("manifest", root / "manifest.json"),
        ("value", labels / "value.pt"),
        ("predictions", labels / "predictions.npz"),
        ("windows", labels / "windows.jsonl"),
    ):
        require(report[key + "_sha256"] == digest(file), f"bad {key} checksum")
    history = report["validation"]
    val = {r["name"] for r in rows if r["split"] == "val"}
    require(
        len(history) == epochs and all(set(x["per_episode"]) == val and math.isfinite(x["val_mae"]) for x in history),
        "incomplete held-out validation",
    )
    best = min(history, key=lambda r: r["val_mae"])
    require(best["epoch"] == report["best_epoch"] and best["val_mae"] == report["best_val_mae"], "validation mismatch")
    n = sum(r["length"] for r in rows if r["split"] == "train")
    require(
        report["source_episodes"] == mix.episodes
        and report["source_draws"] == mix.cumulative(n * epochs)
        and report["train_frames"] == n,
        "wrong value source mixture",
    )
    total = positive = 0
    terminal = Counter()
    scores = []
    reference_positive = 0
    n_reference = 0
    by_group = {}
    with (
        np.load(labels / "predictions.npz", allow_pickle=False) as predictions,
        (labels / "windows.jsonl").open() as stream,
    ):
        for r in rows:
            name = r["name"]
            v = predictions[name]
            require(
                v.shape == (r["length"],) and np.isfinite(v).all() and np.all((v >= -1.000001) & (v <= 0)),
                "invalid predictions",
            )
            if r["split"] != "train":
                continue
            # Rebuild raw sparse rewards independently of the training implementation.
            rewards = np.full(len(v), -1.0, dtype=float)
            rewards[-1] = 0 if r["success"] else -900
            targets = np.cumsum(rewards[::-1])[::-1] / 1800
            require(targets.min() >= -1 and targets.max() <= 0, "return outside support")
            timed_out = r["terminal"] == "timeout"
            require(timed_out == (not r["success"]) and r["terminal_reason"] == r["terminal"], "terminal mismatch")
            # All starts that leave a next observation are eligible. Append the last start only on success.
            adv = v[HORIZON:].astype(float) - HORIZON / 1800 - v[:-HORIZON]
            if timed_out:
                terminal["timeouts"] += 1
            else:
                adv = np.r_[adv, targets[-HORIZON] - float(v[-HORIZON])]
            if len(adv) == 0:
                continue
            use = r.get("advantage_reference", True)
            if use:
                scores.append(adv)
                n_reference += 1
            count = 0
            for start, expected in enumerate(adv):
                w = json.loads(next(stream))
                require(
                    w["name"] == name
                    and w["start"] == start
                    and not w["human"]
                    and abs(w["advantage"] - expected) < 1e-6
                    and w["positive"] is (w["advantage"] > report["threshold"]),
                    "wrong window or advantage",
                )
                positive += int(w["positive"])
                count += int(w["positive"])
                total += 1
            if use:
                reference_positive += count
            by_group.setdefault(r["replay_group"], []).append(count / len(adv))
        require(stream.readline() == "", "unexpected trailing labels")
    ref = np.concatenate(scores)
    require(
        total == report["autonomous_windows"]
        and 0 < positive == report["autonomous_positive"] < total
        and terminal["timeouts"] == report["timeout_windows_dropped"]
        and total + terminal["timeouts"] == sum(r["length"] - HORIZON + 1 for r in rows if r["split"] == "train")
        and n_reference == report["reference_episodes"]
        and len(ref) == report["reference_windows"]
        and reference_positive == report["reference_positive"]
        and abs(float(np.quantile(ref, 0.6)) - report["threshold"]) < 1e-6,
        "invalid label distribution",
    )
    quotas = mix.cumulative(13000)
    result = {
        "reference_positive_rate": reference_positive / len(ref),
        "cumulative_positive_rate": positive / total,
        "expected_policy_positive_rate_before_dropout": sum(
            float(np.mean(vals)) * quotas[g] / 13000 for g, vals in by_group.items()
        ),
        "best_epoch": best["epoch"],
        "val_mae": best["val_mae"],
        "windows": total,
        "positive": positive,
        "report_sha256": digest(labels / "report.json"),
        "timeout_windows_dropped": terminal["timeouts"],
    }
    protected_json(labels / "audit.json", result)
    return result
