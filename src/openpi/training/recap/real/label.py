"""Score real trajectories with a fixed value checkpoint; export per-frame diagnostics and train-only labels."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from openpi.training.recap import HORIZON
from openpi.training.recap import new_directory
from openpi.training.recap import read_json
from openpi.training.recap import require
from openpi.training.recap import sha256
from openpi.training.recap.real import siglip_value
from openpi.training.recap.real import value
from openpi.training.recap.real.corrections import manual_exclusions
from openpi.training.recap.real.review import exclusion
from openpi.training.recap.real.vision import FEATURE_ID


def frame_rows(row, data, ep, values, scores, threshold, times, manual_drops):
    human = data.human[ep]
    for t, v in enumerate(values):
        manual = bool(human[t])
        terminal = t == len(human) - 1 or human[t + 1] != human[t]
        observed = data.targets[ep][t]
        target = float(observed) if np.isfinite(observed) else None
        reward = None if target is None else (target if terminal else -1 / value.reward_scale(row["limit"]))
        reason = exclusion(row, t, manual, manual_drops=manual_drops) if t in scores else None
        eligible = t in scores and row["split"] == "train" and reason is None
        positive = (manual or scores[t] > threshold) if eligible else None
        yield (
            row["name"],
            row["case"],
            row["split"],
            t,
            int(times[t]),
            "human" if manual else "model",
            reward,
            target,
            float(v),
            scores.get(t),
            positive,
            reason,
        )


@torch.no_grad()
def label(root, fitted, output, *, device="cpu", batch=64, quantile=value.POST_QUANTILE, features=None):
    require(batch > 0 and 0 < quantile < 1, "invalid labeling parameters")
    fit = read_json(fitted / "fit.json")
    checkpoint = fitted / "value.pt"
    require(
        fit.get("target_rule") == value.TARGET_RULE
        and fit["value_model"] in (value.MODEL_ID, value.SIGLIP_ID)
        and fit["horizon"] == HORIZON
        and fit["value_sha256"] == sha256(checkpoint)
        and fit["manifest_sha256"] == sha256(root / "manifest.json"),
        "value checkpoint, manifest or architecture mismatch",
    )
    frozen = fit["value_model"] == value.SIGLIP_ID
    require(frozen == (features is not None), "provide the fitted SigLIP cache only for a SigLIP head")
    rows, limit, data = value.open_data(root, features)
    require(fit["limit"] == limit and fit["reward_scale"] == value.reward_scale(limit), "different time budgets")

    def load_net(path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if frozen:
            net = siglip_value.ValueHead(state["mean"], state["std"], separate=fit.get("separate_assisted_head", False))
        else:
            net = value.ValueNet(state["mean"], state["std"])
        net.load_state_dict(state)
        return net.to(device).eval()

    nets = {-1: load_net(checkpoint)}
    if frozen:
        require(
            fit["encoder"] == FEATURE_ID
            and fit["feature_hashes"] == data.feature_hashes
            and fit["backbone_sha256"] == data.backbone_sha256
            and fit["scoring"] == "out_of_fold",
            "feature provenance differs from training",
        )
        groups = siglip_value.split_folds(rows, len(fit["folds"]), fit["seed"])
        require(groups == fit["group_folds"], "changed placement folds")
        for fold, spec in enumerate(fit["folds"]):
            path = fitted / f"fold-{fold}.pt"
            require(
                spec["fold"] == fold
                and spec["sha256"] == sha256(path)
                and spec["excluded_groups"] == sorted(g for g, f in groups.items() if f == fold),
                "fold checkpoint or held-out group mismatch",
            )
            nets[fold] = load_net(path)
    predictions = {}
    diagnostics = []
    train = []
    scores = []
    for i, row in enumerate(rows):
        name = row["name"]
        fold = groups[siglip_value.group(row)] if frozen and row["split"] == "train" else -1
        v = data.predict(nets[fold], i, device, batch)
        require(np.isfinite(v).all(), f"nonfinite predictions for {name}")
        predictions[name] = v
        auto = ~data.human[i]
        diagnostics.append(
            {
                "name": name,
                "case": row["case"],
                "split": row["split"],
                "value_fold": fold,
                "session": row["test_session_id"],
                "autonomous_success": row["success"],
                "assisted_success": row["assisted"],
                "first_v": float(v[0]),
                "last_autonomous_v": float(v[auto][-1]),
                "mae": float(np.mean(abs(v[auto] - data.targets[i][auto]))),
            }
        )
        by_start = dict(value.advantages(row, data.human[i], v, limit))
        scores.append(by_start)
        if row["split"] == "train":
            train.extend({"name": name, "start": t, "advantage": a, "human": a is None} for t, a in by_start.items())
    manual_drops = {row["name"]: manual_exclusions(root, row) for row in rows}
    windows, summary = value.label_windows(rows, train, quantile=quantile, manual_drops=manual_drops)
    with new_directory(output) as tmp:
        labels = tmp / "windows.jsonl"
        with labels.open("w") as stream:
            for window in windows:
                stream.write(json.dumps(window, allow_nan=False) + "\n")
        with (tmp / "frames.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                (
                    "trial_id",
                    "case_id",
                    "split",
                    "frame",
                    "timestamp_ns",
                    "source",
                    "reward",
                    "return",
                    "value",
                    "advantage_50",
                    "positive_train",
                    "excluded_window_reason",
                )
            )
            for ep, r in enumerate(rows):
                with np.load(root / "cache" / (r["name"] + ".npz")) as z:
                    writer.writerows(
                        frame_rows(
                            r,
                            data,
                            ep,
                            predictions[r["name"]],
                            scores[ep],
                            summary["threshold"],
                            z["timestamp_ns"],
                            manual_drops[r["name"]],
                        )
                    )
        np.savez(tmp / "predictions.npz", **predictions)
        report = {
            **fit,
            **summary,
            "quantile": quantile,
            "episodes": diagnostics,
            "windows_sha256": sha256(labels),
            "frames_sha256": sha256(tmp / "frames.csv"),
            "predictions_sha256": sha256(tmp / "predictions.npz"),
        }
        (tmp / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(summary, indent=2))
    if not 0 < summary["autonomous_positive"] < summary["autonomous_windows"]:
        print("WARNING: collapsed labels; inspect frames.csv and collect more varied episodes before policy training.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("fitted", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--features", type=Path)
    parser.add_argument("--quantile", type=float, default=value.POST_QUANTILE)
    label(**vars(parser.parse_args()))
