"""Compare the final upload to a source inventory before signaling completion."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time


def inventory(episode: Path) -> dict:
    files = []
    for parent, _, names in os.walk(episode):
        for name in names:
            path = Path(parent) / name
            files.append((path.relative_to(episode).as_posix(), path.stat().st_size))
    return {
        "inventory_sha256": hashlib.sha256(json.dumps(sorted(files)).encode()).hexdigest(),
        "metadata_sha256": hashlib.sha256((episode / "metadata.json").read_bytes()).hexdigest(),
        "files": len(files),
        "bytes": sum(size for _, size in files),
    }


def snapshot(raw: Path, prefix: str, manifest: Path) -> None:
    expected = {}
    for episode in sorted(raw.glob(f"{prefix}*")):
        if not episode.is_dir() or episode.name.endswith(".in_progress"):
            continue
        statuses = [s for s in ("READY", "REJECTED", "INTERRUPTED") if (episode / s).is_file()]
        if len(statuses) != 1:
            raise ValueError(f"Expected one final status in {episode.name}")
        expected[episode.name] = {"status": statuses[0], "inventory": inventory(episode)}
    if not expected:
        raise ValueError(f"No episodes matching {prefix!r} in {raw}")
    manifest.write_text(json.dumps(expected, indent=2) + "\n")
    total_bytes = sum(row["inventory"]["bytes"] for row in expected.values())
    print(f"Source inventory: {len(expected)} episodes, {total_bytes} bytes", flush=True)


def wait_for_upload(raw: Path, manifest: Path) -> None:
    expected = json.loads(manifest.read_text())
    if not expected:
        raise ValueError(f"Empty source inventory: {manifest}")
    marker = raw.parent / "TRANSFER_COMPLETE"
    last_ready = -1
    while not marker.is_file():
        present = {path.name for path in raw.glob("episode_*") if path.is_dir()}
        ready = sum((raw / name / row["status"]).is_file() for name, row in expected.items())
        if ready != last_ready:
            print(f"Final destination: {ready}/{len(expected)} episodes with expected status", flush=True)
            last_ready = ready
        if ready == len(expected) and present == expected.keys():
            try:
                mismatched = [
                    name for name, row in expected.items() if inventory(raw / name) != row["inventory"]
                ]
            except OSError as error:
                mismatched = [str(error)]
            if not mismatched:
                marker.touch()
                print(f"Verified {len(expected)} published episodes. Created {marker}", flush=True)
                return
            print(f"Waiting for inventory match: {', '.join(mismatched)}", flush=True)
        time.sleep(30)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    for command in ("snapshot", "wait"):
        subcommand = subcommands.add_parser(command)
        subcommand.add_argument("--raw", type=Path, required=True)
        subcommand.add_argument("--manifest", type=Path, required=True)
        if command == "snapshot":
            subcommand.add_argument("--prefix", required=True)
    args = parser.parse_args()
    if args.command == "snapshot":
        snapshot(args.raw, args.prefix, args.manifest)
    else:
        wait_for_upload(args.raw, args.manifest)


if __name__ == "__main__":
    main()
