"""Poll completed MYK runs. Publish a group only after end-to-end SHA-256 verification."""

from hashlib import sha256
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

DRIVE = Path("/media/zjy/7100s")
DEST = DRIVE / "暂时存放" / "黄块训练-v3"
PROJECT = "mayukai/jiayi/pi05_ur10e_vegetable"
RUN = f"/mnt/data/nas/B_zone_nas/{PROJECT}/runs/yellow_block_v3_calibrated"
WEIGHTS = f"/mnt/data/oss/moqi-sh-oss/{PROJECT}/outputs/ur10e_vegetable/yellow_block_v3_calibrated"
GROUPS = [(6, "sim"), (7, "mix")]
SSH = ["ssh", "-oBatchMode=yes", "-oConnectTimeout=12", "-oServerAliveInterval=20", "-oServerAliveCountMax=4"]
TIMER = "pi05-yellow-block-v3-pull.timer"


def required(variant):
    files = ["validation.jsonl", "best/validation.json", "test_11000.json"]
    for step in ["5000", "7000", "9000", "11000", "best"]:
        files.extend(
            f"{step}/{key}"
            for key in (
                "model.safetensors",
                "metadata.pt",
                f"assets/yellow_v3_{variant}/train/norm_stats.json",
            )
        )
        if step != "best":
            files.append(f"{step}/optimizer.pt")
    return files


def remote(command, timeout=60):
    return subprocess.run([*SSH, "myk", command], check=True, text=True, stdout=subprocess.PIPE, timeout=timeout).stdout


def checksum(path):
    with path.open("rb") as stream:
        digest = sha256()
        for chunk in iter(lambda: stream.read(8388608), b""):
            digest.update(chunk)
        return digest.hexdigest()


def group(gpu, variant):
    name = f"ppu0{gpu}-{variant}"
    final = DEST / name
    if (final / ".verified").exists():
        return True
    if final.exists():
        raise FileExistsError(final)
    status = remote(f"cat {RUN}/ppu0{gpu}.status 2>/dev/null || true").split()
    if len(status) < 2 or status[1] not in ("completed", "already_finished"):
        print(name, "waiting", *status, flush=True)
        return False
    src = f"{WEIGHTS}/pi05_ur10e_yellow_v3_{variant}/yellow-block-v3-{variant}"
    files = required(variant)
    args = shlex.join(files)
    observed = remote(f"cd {src} && stat --format='%s %n' -- {args}")
    sizes = {f: int(n) for n, f in (line.split(maxsplit=1) for line in observed.splitlines())}
    if sizes.keys() != set(files) or min(sizes.values()) <= 0:
        raise ValueError("Missing or empty checkpoint file")
    part = DEST / f".{name}.partial"
    part.mkdir(exist_ok=True)
    needed = sum(max(0, n - ((part / f).stat().st_size if (part / f).exists() else 0)) for f, n in sizes.items())
    if shutil.disk_usage(part).free < needed + 2**30:
        raise OSError("Insufficient disk space")
    hashes = remote(f"cd {src} && sha256sum -- {args}", timeout=7200)
    expected = {f: h for h, f in (line.split(maxsplit=1) for line in hashes.splitlines())}
    if expected.keys() != set(files):
        raise ValueError("Incomplete remote SHA-256 manifest")
    subprocess.run(
        [
            "rsync",
            "-rt",
            "--partial",
            "--timeout=240",
            "--files-from=-",
            "-e",
            shlex.join(SSH),
            f"myk:{src}/",
            f"{part}/",
        ],
        input="\n".join(files) + "\n",
        text=True,
        check=True,
    )
    for f in files:
        path = part / f
        if path.stat().st_size != sizes[f] or checksum(path) != expected[f]:
            # A different mtime forces a fresh rsync on the next timer tick.
            path.touch()
            raise ValueError(f"SHA-256 mismatch for {f}")
    (part / "SHA256SUMS").write_text(hashes)
    (part / ".verified").write_text(f"myk:{src}\n")
    part.rename(final)
    return True


def main():
    if not DRIVE.is_mount() or not DEST.parent.is_dir():
        print("Waiting for local drive")
        return
    DEST.mkdir(exist_ok=True)
    done = []
    for gpu, variant in GROUPS:
        try:
            done.append(group(gpu, variant))
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            print(exc, file=sys.stderr)
            done.append(False)
    if all(done):
        (DEST / "TRANSFER_COMPLETE").write_text("Both V3 runs verified against MYK SHA-256 manifests.\n")
        subprocess.run(["systemctl", "--user", "disable", "--now", TIMER], check=True)


if __name__ == "__main__":
    main()
