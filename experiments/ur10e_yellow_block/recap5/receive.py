"""RECAP-5 receiver. Background SSH followers, four interleaved resumable data lanes per export."""

import base64
import concurrent.futures as ft
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import time
import traceback

from send import ALGO
from send import BASE
from send import BLOCK
from send import PACK
from send import STEPS
from send import M
from send import decode
from send import header

L = Path.home() / ".local/share/pi05-training/recap5-20261228"
DATA = Path("/data/code/.recap5-20261228")
Z = "/mnt/nvme0/joey-atec/recap5-20261228"
SSH = [
    "ssh",
    "-T",
    "-o",
    "BatchMode=yes",
    "-o",
    "Compression=no",
    "-o",
    "ConnectTimeout=15",
    "-o",
    "ServerAliveInterval=20",
    "-o",
    "ServerAliveCountMax=4",
    "105",
]
NORM = "assets/ur10e_yellow_block_slot_20261210_rtc_full76/train/norm_stats.json"
LABELS = "269d1f16ee978d164c08c90c9847cd4a5cd7fe84714f87351a137b6c56edffe4"
VALUE = "7de64e943c2899521f720385ff2b276f29cb60841c656b2691fce5be15108ff8"


def run_remote(args):
    return [*SSH, f"cd {Z} && source code/env.sh && exec python -B code/send.py {args}"]


def log(*s):
    print(datetime.datetime.now(datetime.UTC).astimezone().isoformat(timespec="seconds"), *s, flush=True)


def sha(f):
    with f.open("rb") as fd:
        return hashlib.file_digest(fd, "sha256").hexdigest()


def atom(path, b):
    assert path.resolve() == path
    assert not path.is_symlink()
    if path.is_file() and path.read_bytes() == b:
        return
    tmp = path.with_name("." + path.name + ".writing")
    assert not tmp.is_symlink()
    assert not tmp.exists() or tmp.stat().st_nlink == 1
    with tmp.open("wb") as stream:
        stream.write(b)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def record(path, **values):
    atom(
        path,
        json.dumps(
            dict(
                updated=datetime.datetime.now(datetime.UTC).astimezone().isoformat(timespec="seconds"),
                **values,
            ),
            ensure_ascii=False,
            indent=2,
        ).encode()
        + b"\n",
    )


def read(p):
    return json.loads(p.read_bytes())


def manifest(p, n):
    r = read(p / "receipt.json")
    assert r["step"] == n
    assert r["strict_reload"]
    assert r["algorithm"] == ALGO
    assert r["cfg_scale"] == 1.5
    assert r["parent"]["sha256"] == BASE
    assert r["label_sha"] == LABELS
    assert r["value_sha256"] == VALUE
    assert r["norm_path"] == NORM
    assert r["positive_prompt"] == r["eligible_positive"] - r["dropped"]
    assert r["draws"] == 16 * n == r["unique"]
    assert r["demo"] == r["rollout"] == 8 * n
    assert all(
        r[q][s]["windows"] == 108 and r[q][s]["prefix_max_abs"] < 1e-4
        for q in ("validation", "validation_scale_1")
        for s in ("0", "5")
    )
    expect = {k: v for v, k in (line.split() for line in (p / "SHA256SUMS").read_text().splitlines())}
    assert set(expect) == {M, NORM, "metadata.pt", "config.json", "receipt.json"}
    assert expect[M] == r["sha256"]
    assert expect[NORM] == r["norm_sha256"]
    assert all(sha(p / k) == h for k, h in expect.items() if k != M)
    assert read(p / "config.json")["train_episodes"] == 250
    return r


def dest(n):
    if n == 1000:
        mount = sp.check_output(["findmnt", "-rn", "-T", "/data/code", "-o", "TARGET,UUID,FSTYPE"], text=True).strip()
        assert mount == "/data 20000ede-8b93-42eb-a274-5a8aed606f0c ext4"
        assert DATA.resolve() == DATA
        DATA.mkdir(mode=0o700, exist_ok=True)
        assert DATA.stat().st_uid == os.getuid()
        base = DATA
    else:
        base = L / "received"
        base.mkdir(mode=0o700, exist_ok=True)
    return base / str(n)


def check(p, n):
    r = manifest(p, n)
    assert (p / M).resolve() == p / M
    assert (p / M).stat().st_size == r["size"]
    assert header(p / M)[2]["openpi_policy"] == ALGO
    assert sha(p / M) == r["sha256"]
    return r


def receive(n):
    wire = L / f"{n}-export.json"
    if not wire.is_file():
        info = json.loads(sp.check_output(run_remote(f"wait {n}"), timeout=390))
        if info["state"] != "ready":
            if info["state"] == "stopped":
                raise RuntimeError("remote training has stopped before checkpoint")
            return False
        atom(wire, json.dumps(info).encode())
        log(n, "ready")
    info = read(wire)
    status = L / f"{n}-local.json"
    target = dest(n)
    if target.exists():
        r = check(target, n)
        record(status, directory=str(target), sha256=r["sha256"], size=r["size"])
        return True
    if n != 500 and not (L / "500-local.json").exists():
        time.sleep(4)
        return False
    ref = L / "parent.safetensors" if n == 500 else dest(500) / M
    assert info["reference"] == (BASE if n == 500 else read(L / "500-local.json")["sha256"])
    assert ref.resolve() == ref
    assert sha(ref) == info["reference"]
    head0, spec0, _ = header(ref)
    head1 = base64.b64decode(info["head"])
    spec1 = json.loads(head1[8:])
    assert spec1.pop("__metadata__")["openpi_policy"] == ALGO
    assert spec0 == spec1
    assert set(info["files"]) == {NORM, "metadata.pt", "config.json", "receipt.json", "SHA256SUMS"}
    shell = target.with_name(f".{n}.partial")
    assert shell.resolve() == shell
    (shell / NORM).parent.mkdir(parents=True, exist_ok=True)
    for k, v in info["files"].items():
        atom(shell / k, base64.b64decode(v))
    r = manifest(shell, n)
    length = r["size"] - len(head1)
    assert length == ref.stat().st_size - len(head0)
    parts = (length + BLOCK - 1) // BLOCK
    data = shell / M
    assert data.resolve() == data
    assert not data.exists() or data.stat().st_nlink == 1
    table = L / f"shards-{n}"
    table.mkdir(exist_ok=True)
    assert table.resolve() == table
    with data.open("r+b" if data.exists() else "w+b", buffering=0) as f, ref.open("rb", buffering=0) as old:
        used = data.stat().st_blocks * 512
        assert shutil.disk_usage(shell).free > r["size"] - used + 1_400_000_000
        os.posix_fallocate(f.fileno(), 0, r["size"])
        assert os.pwrite(f.fileno(), head1, 0) == len(head1)
        todo = []
        for i in range(parts):
            offset = i * BLOCK
            rec = table / str(i)
            if (
                rec.is_file()
                and hashlib.sha256(os.pread(f.fileno(), BLOCK, len(head1) + offset)).hexdigest() == read(rec)["sha256"]
            ):
                continue
            todo.append(i)
        log(n, "remaining", len(todo), "of", parts)

        def lane(group):
            if not group:
                return
            cmd = run_remote(" ".join(["blocks", str(n), r["sha256"], *map(str, group)]))
            with sp.Popen(cmd, stdout=sp.PIPE) as task:
                try:
                    for j in group:
                        i, k, w, sz, h = PACK.unpack(task.stdout.read(PACK.size))
                        assert i == j
                        assert 0 <= sz <= 2 * BLOCK
                        assert k == min(BLOCK, length - i * BLOCK)
                        offset = i * BLOCK
                        payload = task.stdout.read(sz)
                        assert len(payload) == sz
                        b = decode(os.pread(old.fileno(), k, len(head0) + offset), w, payload)
                        assert hashlib.sha256(b).digest() == h
                        assert os.pwrite(f.fileno(), b, len(head1) + offset) == k
                        record(table / str(i), sha256=h.hex(), wire=sz)
                    assert task.stdout.read(1) == b""
                    assert task.wait() == 0
                except BaseException:
                    task.terminate()
                    raise

        with ft.ThreadPoolExecutor(4) as pool:
            list(pool.map(lane, [todo[a::4] for a in range(4)]))
        os.fsync(f.fileno())
    check(shell, n)
    assert not target.exists()
    shell.rename(target)
    size = sum(read(table / str(i))["wire"] for i in range(parts))
    record(status, directory=str(target), sha256=r["sha256"], size=r["size"], wire=size)
    log(n, "LOCAL OK", r["sha256"], size, target)
    if n == 500 and ref == L / "parent.safetensors" and ref.stat().st_nlink == 1 and ref.stat().st_uid == os.getuid():
        # Only the private temporary 6000-step transport copy. Original parents stay on 105, 3090 and the external disk.
        ref.unlink()
    return True


def follow(n):
    count = 0
    while True:
        try:
            if (L / f"{n}-local.json").exists():
                return
            if receive(n):
                return
            count = 0
        except Exception:
            traceback.print_exc()
            count += 1
            log(n, "retry", count)
            time.sleep(min(10 * count, 120))


if __name__ == "__main__":
    assert __debug__
    assert Path.cwd() == L == L.resolve()
    os.umask(0o077)
    lock = (L / "receive.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    log("watching", STEPS)
    with ft.ThreadPoolExecutor(3) as pool:
        list(pool.map(follow, STEPS))
    log("all local exports verified")
