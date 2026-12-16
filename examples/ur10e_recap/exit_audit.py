"""Start the offline audit outside tmux, or build the same portable CLI for another machine."""

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED
from zipfile import ZipFile

REPO = Path(__file__).resolve().parents[2]
MAIN = """\
import sys
if sys.version_info < (3, 10):
    raise SystemExit("需要 Python 3.10 或更新版本")
try:
    from openpi.training.recap.audit import main
except ModuleNotFoundError as exc:
    raise SystemExit(f"缺少 {exc.name}，请使用装有 PyAV、NumPy 和 Pillow 的 Python 环境")
try:
    raise SystemExit(main())
except (OSError, ValueError) as exc:
    raise SystemExit(str(exc)) from None
"""


def build(path):
    with ZipFile(path, "x", compression=ZIP_DEFLATED) as archive:
        archive.writestr("__main__.py", MAIN)
        archive.write(REPO / "LICENSE", "LICENSE")
        archive.writestr("openpi/training/__init__.py", "")
        for name in (
            "__init__",
            "shared/__init__",
            "shared/ur10e_pose",
            "training/recap/__init__",
            "training/recap/audit",
            "training/recap/prepare",
        ):
            source = f"openpi/{name}.py"
            archive.write(REPO / "src" / source, source)


def interpreter():
    override = os.environ.get("PI05_AUDIT_PYTHON")
    paths = (
        [override]
        if override
        else [
            sys.executable,
            Path(os.environ.get("UV_PROJECT_ENVIRONMENT") or REPO / ".venv") / "bin/python",
            REPO / ".venv/bin/python",
            Path.home() / ".venvs/openpi/bin/python",
        ]
    )
    for path in dict.fromkeys(map(str, paths)):
        if not os.access(path, os.X_OK):
            continue
        probe = subprocess.run(
            [path, "-c", "import sys,av,numpy,PIL;sys.exit(sys.version_info < (3,10))"],
            check=False,
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
        if not probe.returncode:
            return path
    raise RuntimeError("请将 PI05_AUDIT_PYTHON 指向装有 av、numpy、Pillow 的 Python 3.10+ 解释器")


def worker(root):
    reports = root / "audit"
    with (reports / ".exit.lock").open("a") as lock, tempfile.TemporaryDirectory() as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX)
        package = Path(tmp) / "recap-audit.pyz"
        build(package)
        with tempfile.NamedTemporaryFile(dir=reports, delete=False) as log:
            try:
                result = subprocess.run(
                    [interpreter(), str(package), str(root), "--incremental"],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            except Exception as exc:
                log.write(f"退出验收未能启动。{exc}\n".encode())
                raise
            finally:
                log.flush()
                Path(log.name).replace(reports / "latest.txt")
        return result.returncode


def launch(root):
    root = root.resolve(strict=True)
    if not any(p.is_dir() and any(p.iterdir()) for p in (root / "pending", root / "reviewed")):
        return
    reports = root / "audit"
    reports.mkdir(exist_ok=True)
    with (reports / "exit.log").open("a") as log:
        subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--worker", str(root)],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    print(f"已提交后台验收，结果见 {reports / 'latest.txt'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--exit", type=Path, help="目录中有回合时，在独立进程中运行增量验收")
    options.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    options.add_argument("--build", type=Path, help="生成独立 recap-audit.pyz")
    args = parser.parse_args()
    if args.build:
        build(args.build)
    elif args.worker:
        raise SystemExit(worker(args.worker))
    else:
        launch(args.exit)
