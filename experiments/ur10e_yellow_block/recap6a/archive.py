"""Publish accepted RECAP-6A steps to the verified removable drive. Never edit a shared model."""

# ruff: noqa: RUF001 - preserve the existing Chinese catalog typography.
import csv
import fcntl
import hashlib
import html
import io
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import time
import urllib.parse

import receive as rx
from receive import NORM
from receive import STEPS
from receive import L
from receive import M
from receive import log
from receive import read
from receive import sha

DISK = Path("/media/zjy/RTL9210C")
UUID = "a0a4fbb8-48ec-4707-9dcf-6669c10af325"
W = DISK / "pi0.5微调权重"
REV = "V2-RECAP-6A-CFG-硬摁区间屏蔽-接220条6000"
DEST = W / "抓黄块" / ("抓黄块_12.30_" + REV + "_真机回采")
HISTORY = W / "整理记录/2026-12-30-RECAP6A"
LAUNCH = DISK / "VLA/pi05/openpi/examples/ur10e_slot/start_tmux.sh"
MODEL_FILES = {M, NORM, "receipt.json", "config.json", "metadata.pt"}
CSV = W / "权重清单.csv"
INDEX = W / "权重索引.html"
MARK1 = "<!-- RECAP-6A 20261230 -->"
MARK2 = "<!-- /RECAP-6A -->"


def disk():
    assert DISK.is_mount()
    assert W.resolve(strict=True) == W
    assert sp.check_output(["findmnt", "-rn", "-T", str(W), "-o", "UUID"], text=True).strip() == UUID
    assert DEST.resolve() == DEST
    assert HISTORY.resolve() == HISTORY


def atom(p, b):
    disk()
    assert W in p.parents
    assert p.resolve() == p
    if p.is_file() and p.read_bytes() == b:
        return
    tmp = p.with_name("." + p.name + f".{os.getpid()}.tmp")
    with tmp.open("xb") as out:
        out.write(b)
        out.flush()
        os.fsync(out.fileno())
    os.chmod(tmp, 0o664)
    os.replace(tmp, p)
    fd = os.open(p.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def check_entry(path, n):
    out = []
    for scale in ("1.0", "1.5"):
        cmd = ["bash", str(LAUNCH), "--checkpoint", str(path), "--rtc-version", "v2", "--cfg-scale", scale, "--check"]
        v = sp.check_output(cmd, cwd=LAUNCH.parents[2], text=True, stderr=sp.STDOUT, timeout=90)
        assert {f"checkpoint={path}", "rtc=v2", "recap_policy=5", "rtc_denoise_steps=10", f"cfg_scale={scale}"} <= set(
            v.splitlines()
        )
        out.append(v)
    rx.atom(L / f"{n}-entry.log", "\n".join(out).encode())


def verify_source(p, n):
    meta = rx.manifest(p, n)
    assert (p / M).stat().st_size == meta["size"]
    assert read(L / f"{n}-local.json")["sha256"] == meta["sha256"]
    return meta


def copy_step(n):
    disk()
    src = rx.dest(n)
    rec = verify_source(src, n)
    step = DEST / str(n)
    assert step.resolve() == step
    if not step.exists():
        stage = DEST / f".{n}.incomplete"
        assert stage.resolve() == stage
        assert shutil.disk_usage(DEST).free > rec["size"] + 2_000_000_000
        stage.mkdir(exist_ok=True)
        hashes = {name: h for h, name in (line.split() for line in (src / "SHA256SUMS").read_text().splitlines())}
        assert set(hashes) == MODEL_FILES
        hashes["SHA256SUMS"] = sha(src / "SHA256SUMS")
        for file in sorted(hashes, key=lambda name: name == M):
            dst = stage / file
            assert dst.resolve() == dst
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                assert sha(dst) == hashes[file]
                continue
            tmp = dst.with_name("." + dst.name + ".part")
            assert tmp.resolve() == tmp
            assert not tmp.exists() or tmp.stat().st_nlink == 1
            h = hashlib.sha256()
            with (src / file).open("rb") as reader, tmp.open("wb") as writer:
                for piece in iter(lambda: reader.read(8 << 20), b""):
                    h.update(piece)
                    writer.write(piece)
                writer.flush()
                os.fsync(writer.fileno())
            assert h.hexdigest() == hashes[file]
            os.chmod(tmp, 0o664)
            disk()
            tmp.rename(dst)
        assert rx.check(stage, n) == rec
        assert not step.exists()
        stage.rename(step)
    else:
        assert rx.check(step, n) == rec
    disk()
    check_entry(step, n)
    rx.record(L / f"{n}-disk-check.json", sha256=rec["sha256"], size=rec["size"], directory=str(step), cfg=[1.0, 1.5])
    log("external SHA-256 and entry checks OK", n, step)
    return rec


def link(path, title, style=""):
    raw = html.escape(path, quote=True)
    return (
        '<a class="'
        + style
        + '" href="'
        + urllib.parse.quote(path, safe="/-.")
        + '" title="'
        + raw
        + '">'
        + html.escape(title)
        + "</a>"
    )


def lookup(steps, before, original):
    old = original.decode("utf-8")
    rel = DEST.relative_to(W).as_posix() + "/"
    entries = list(csv.reader(io.StringIO(before.decode("utf-8-sig"))))
    first, items = entries[0], entries[1:]
    assert len(first) == 12
    assert all(len(r) == 12 for r in items)
    peers = [r for r in items if r[2] == REV]
    assert all(r[7] == rel + r[4] + "/" + M and int(r[4]) in steps for r in peers)
    assert all(r[2] == REV for r in items if re.search(r"RECAP-6A(?:-|$)", r[2], re.IGNORECASE))
    clean = [r for r in items if r[2] != REV]
    for n in steps:
        folder = DEST / str(n)
        st = (folder / M).stat()
        clean.append(
            [
                "抓黄块",
                "2026-12-30",
                REV,
                "真机回采",
                str(n),
                "整模",
                "CFG 1.0 / 1.5",
                (folder / M).relative_to(W).as_posix(),
                str(rx.dest(n) / M),
                str(st.st_size),
                str(len(rx.header(folder / M)[1])),
                "训练启动日志与回传校验记录",
            ]
        )
    groups = {(r[0], r[1], r[2], r[3]) for r in clean}
    yellow = sum(1 for g in groups if g[0] == "抓黄块")
    valid = [r for r in clean if r[5] in ("整模", "专家权重")]
    ypolicy = sum(r[0] == "抓黄块" for r in valid)
    inodes = {(p.st_dev, p.st_ino) for p in ((W / r[7]).stat() for r in valid)}
    assert len({r[7] for r in clean}) == len(clean)
    out = io.StringIO(newline="")
    csv.writer(out).writerows([first, *clean])
    assert old.count(MARK1) == old.count(MARK2) <= 1
    if MARK1 in old:
        old = old[: old.index(MARK1)] + old[old.index(MARK2) + len(MARK2) :]
    assert "RECAP-6A" not in old
    anchor = '<h2 id="block">'
    split = old.index("<tbody>", old.index(anchor)) + len("<tbody>")
    links = "".join(link(rel + str(n) + "/", str(n), "step") for n in steps)
    section = (
        MARK1
        + '<tr class="batch"><td colspan="4">12.30 · RECAP-6A　屏蔽与硬摁区间重叠的动作窗口</td></tr>'
        + '<tr class="fresh"><td title="训练启动日">12.30</td><td><b>'
        + link(rel, "RECAP-6A · 硬摁区间屏蔽 · CFG")
        + "</b><small>接 V2 220 条第 6000 步，沿用 Clean 第 500 步 Value。RTC v2，默认 CFG 1.5。"
        + link(rel + "说明.md", "训练与使用说明")
        + '</small></td><td><span class="badge">真机回采</span></td><td>'
        + links
        + "</td></tr>"
        + MARK2
    )
    new = old[:split] + section + old[split:]
    for pattern, text in [
        (r"\d+ 组实验，共 \d+ 条清单记录", f"{len(groups)} 组实验，共 {len(clean)} 条清单记录"),
        (r"抓黄块 · \d+</a>", f"抓黄块 · {yellow}</a>"),
        (r"\d+ 组实验 · \d+ 份策略权重 · ", f"{yellow} 组实验 · {ypolicy} 份策略权重 · "),
        (r"共计 \d+ 个权重入口对应 \d+ 个独立文件", f"共计 {len(valid)} 个权重入口对应 {len(inodes)} 个独立文件"),
    ]:
        new, k = re.subn(pattern, text, new, count=1)
        assert k == 1, pattern
    return out.getvalue().encode("utf-8-sig"), new.encode("utf-8")


def publish(steps):
    disk()
    checks = []
    lines = []
    for n in steps:
        p = DEST / str(n)
        r = rx.manifest(p, n)
        checks.extend(
            [f"{s}  {n}/{f}\n" for s, f in (line.split() for line in (p / "SHA256SUMS").read_text().splitlines())]
        )
        checks.append(f"{sha(p / 'SHA256SUMS')}  {n}/SHA256SUMS\n")
        lines.append(
            f"| [{n}]({n}/) | {r['draws']:,} | {r['masked']:,} | {r['effective']:,} | {r['positive_prompt']:,} |"
        )
    doc = (
        """# 抓黄块 RECAP-6A

训练于 2026 年 12 月 30 日在 3090 四卡启动。以同视角 V2 的 220 条示范第 6000 步为父策略。继续使用 Clean 的第 500 步 Value、220 条示范、30 条同源回采、10% 条件丢弃和原始样本顺序。已排除视角不同的 76 条示范。

本组只改变策略损失。控制帧从 0 计，硬摁区间含首尾。每个 50 帧动作窗口只要与人工标记相交，整窗不计入模仿损失。每步按全局有效窗口数取均值，没有替换或补采样。25 条终审硬摁轨迹中，10 条进入策略池，另 15 条为历史价值数据。未重训价值模型。

| 策略步数 | 原采样 | 屏蔽 | 有效 | 正提示 |
|---|---:|---:|---:|---:|
"""
        + "\n".join(lines)
        + """

## 推理与复核

在统一入口选上表的步数目录。沿用 RECAP-5 的双分支协议，日志出现 recap_policy=5 表示兼容协议，具体实验以 config.json 中的 recap6a 为准。使用 RTC v2 和原始黄块任务指令，默认 CFG 1.5。系数 1.0 只使用正条件。

请在本训练组目录下运行，将 500 换成要检查的步数。带 --check 仅检查入口。

~~~bash
bash "/media/$USER/RTL9210C/VLA/pi05/openpi/examples/ur10e_slot/start_tmux.sh" --checkpoint "$PWD/500" --rtc-version v2 --cfg-scale 1.5 --check
~~~

各步附各自的 SHA256SUMS、推理配置、归一化、metadata.pt 和 receipt.json。组内整文件校验表见 [WEIGHTS_SHA256SUMS](WEIGHTS_SHA256SUMS)。参考动作误差仅衡量离线拟合，不代表真机硬摁率或成功率。
"""
    )
    atom(DEST / "说明.md", doc.encode())
    atom(DEST / "WEIGHTS_SHA256SUMS", "".join(checks).encode())
    before = CSV.read_bytes()
    original = INDEX.read_bytes()
    after, new = lookup(steps, before, original)
    backup = HISTORY / ("before-" + str(steps[-1]) + "-" + hashlib.sha256(before + original).hexdigest()[:12])
    backup.mkdir(exist_ok=True)
    atom(backup / CSV.name, before)
    atom(backup / INDEX.name, original)
    disk()
    assert CSV.read_bytes() == before
    assert INDEX.read_bytes() == original
    atom(CSV, after)
    atom(INDEX, new)
    assert CSV.read_bytes() == after
    assert INDEX.read_bytes() == new
    assert lookup(steps, after, new) == (after, new)
    log("catalog confirmed", steps)


def publish_one(n):
    disk()
    HISTORY.mkdir(exist_ok=True)
    if not DEST.exists():
        assert not any("RECAP-6A" in p.name for p in DEST.parent.iterdir())
        DEST.mkdir()
        atom(DEST / "summary.json", (L / "package/summary.json").read_bytes())
    assert (DEST / "summary.json").read_bytes() == (L / "package/summary.json").read_bytes()
    rec = copy_step(n)
    rx.atom(L / "audit" / f"{n}-receipt.json", (DEST / str(n) / "receipt.json").read_bytes())
    steps = STEPS[: STEPS.index(n) + 1]
    publish(steps)
    rx.record(L / f"{n}-archived.json", step=n, sha256=rec["sha256"], directory=str(DEST / str(n)), size=rec["size"])


if __name__ == "__main__":
    assert __debug__
    assert Path.cwd() == L
    lock = (L / "archive.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for n in STEPS:
        if (L / f"{n}-archived.json").exists():
            continue
        log("Waiting for verified receiver", n)
        while not (L / f"{n}-local.json").is_file():
            time.sleep(4)
        log("Copying", n)
        publish_one(n)
    log("All exports on external SSD")
