#!/usr/bin/env bash
set -euo pipefail
# Keep stdin attached to the terminal. Use argv lists throughout, including tmux pane commands.
exec python3 -B /dev/fd/3 "$0" "$@" 3<<'PY'
import argparse
import ipaddress
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
import uuid

script = Path(sys.argv[1]).resolve()
repo = script.parents[2]
session = "ur10e_rlt_slot"
target = "=" + session
prompt = "Insert the yellow block into the first slot of the tray."
capture = "examples/ur10e_capture"
actor = "scripts/rlt_stage2_actor.py"
manual = "examples/ur10e_basket/manual_chunk_ur10e.py"
env = os.environ.get
home = Path.home()
p = argparse.ArgumentParser(
    prog=script.name, allow_abbrev=False,
    description="黄块 RLT Stage 2 独立四窗格。默认块间停稳。--train-rtc 连续训练，--eval-rtc 独立评估。",
    epilog="可用 RLT_DIR、VLA_DIR、RUN_DIR、DEMO_BUFFER。运行目录请选择独占外盘，例如 "
           "/media/zjy/RTL9210C/rlt_stage2_runs/A01。仅使用可信本地权重。")
for name in ("rlt-dir", "vla-dir", "run-dir", "demo-buffer"):
    p.add_argument("--" + name, default=env(name.upper().replace("-", "_")), metavar="FILE" if name == "demo-buffer" else "DIR")
mode = p.add_mutually_exclusive_group()
mode.add_argument("--resume", nargs="?", const="", metavar="PATH", help="续训，默认 checkpoints/latest.pt")
mode.add_argument("--eval-rtc", action="store_true", help="独立目录 V2 评估，不写训练回放")
p.add_argument("--train-rtc", action="store_true", help="RTC V2 连续在线训练，提前 6 步推理，回合结束后更新")
p.add_argument("--actor-weights", nargs="?", const="", metavar="PATH", help="仅评估，默认 checkpoints/latest.pt")
p.add_argument("--chunk-length", type=int, choices=(10, 20), default=10)
p.add_argument("--port", type=int, default=8765)
p.add_argument("--viz-port", type=int, default=8090)
p.add_argument("--robot-ip", default=env("ROBOT_IP", "192.168.56.2"))
p.add_argument("--workspace", nargs=6, type=float, metavar=("XMIN","XMAX","YMIN","YMAX","ZMIN","ZMAX"))
p.add_argument("--prompt", default=env("PI05_PROMPT", prompt), help="仅接受 Stage 1 原始黄块第一格指令")
p.add_argument("--detach", action="store_true")
action = p.add_mutually_exclusive_group()
action.add_argument("--check", action="store_true", help="无副作用静态预检，不连接设备")
action.add_argument("--print-plan", "--dry-run", action="store_true", help="仅打印配置及四窗格命令")
action.add_argument("--quit", action="store_true", help="停止专属会话，训练时确认保存后退出")
a = p.parse_args(sys.argv[2:])

def require(ok, message):
    if not ok:
        raise SystemExit("RLT 启动器：" + message)

def tmux(*args):
    return subprocess.check_output(["tmux", *args], text=True).strip()

def exists(name):
    return subprocess.run(["tmux", "has-session", "-t", "=" + name], stderr=subprocess.DEVNULL).returncode == 0

def checkpoint_stamp(run):
    latest = Path(run) / "checkpoints/latest.pt"
    if latest.is_file() and latest.stat().st_size:
        st = latest.stat()
        return [st.st_ino, st.st_mtime_ns, latest.lstat().st_ino]
    return None

def quit_session():
    if not exists(session):
        print("没有运行中的 RLT 专属会话。")
        return
    data = tmux("show-options", "-qv", "-t", session, "@rlt_owner")
    require(data, "同名会话没有 RLT 标识，拒绝关闭。")
    owner = json.loads(data)
    require(owner["script"] == str(script), "会话属于其他工作树，拒绝关闭。")
    panes = owner["panes"]
    actual = tmux("list-panes", "-s", "-t", target, "-F", "#{pane_id}").splitlines()
    require(len(actual) == 4 and set(actual) == set(panes.values()), "窗格已变化，拒绝误关，请手动核查。")

    def stopped(pane):
        return tmux("display-message", "-p", "-t", pane, "#{pane_dead}") == "1"

    def interrupt(role):
        pane = panes[role]
        if not stopped(pane):
            tmux("send-keys", "-t", pane, "C-c")
            deadline = time.monotonic() + 90
            while not stopped(pane):
                require(time.monotonic() < deadline, role + " 未退出，已保留会话，请检查。")
                time.sleep(0.2)

    try:
        interrupt("rollout")
    finally:
        interrupt("backend")
    run = owner["train"]
    before = checkpoint_stamp(run) if run and not stopped(panes["model"]) else owner["initial"]
    interrupt("model")
    interrupt("camera")
    if run:
        after = checkpoint_stamp(run)
        require(after and after != before, "未确认 Learner 完成新快照，保留会话，请检查模型窗格及磁盘。")
        print("已确认保存", Path(run) / "checkpoints/latest.pt")
    require(tmux("show-options", "-qv", "-t", session, "@rlt_owner") == data, "会话已经改变。")
    tmux("kill-session", "-t", target)
    print("已关闭", session)

if a.quit:
    require(sys.argv[2:] == ["--quit"], "--quit 请单独使用。")
    quit_session()
    sys.exit()

for name in ("rlt_dir", "vla_dir", "run_dir"):
    if not getattr(a, name):
        p.error("缺少 --" + name.replace("_", "-") + "，也可设置 " + name.upper())
require(not (a.train_rtc and a.eval_rtc), "--train-rtc 和 --eval-rtc 不能同时使用。")
require(a.eval_rtc or a.actor_weights is None, "--actor-weights 只能与 --eval-rtc 一起使用。")
require(a.prompt == prompt, "当前契约只允许 --prompt " + prompt)
require(len({8023, a.port, a.viz_port}) == 3 and all(1 <= n <= 65535 for n in (a.port, a.viz_port)),
        "端口必须在 1–65535，且不能与 8023 或彼此冲突。")
try:
    ipaddress.IPv4Address(a.robot_ip)
except ValueError:
    p.error("--robot-ip 需要有效的 IPv4 地址")
if a.workspace:
    require(all(map(math.isfinite, a.workspace)) and all(lo < hi for lo, hi in zip(a.workspace[::2], a.workspace[1::2])),
            "--workspace 需要三组有限且递增的上下界。")

def path(s):
    return Path(s).expanduser().resolve()

rlt, vla, run = map(path, (a.rlt_dir, a.vla_dir, a.run_dir))
require(run.name, "--run-dir 不能使用根目录。")
demo = path(a.demo_buffer) if a.demo_buffer and not a.eval_rtc else None
latest = run / "checkpoints/latest.pt"
snapshot = None
if a.eval_rtc or a.resume is not None:
    snapshot = path(a.actor_weights or a.resume or latest)
if a.resume is not None:
    require(snapshot.parent == run / "checkpoints", "--resume 必须位于当前 run-dir/checkpoints 内。")
out = run.with_name(run.name + "-rtc-eval-" + uuid.uuid4().hex) if a.eval_rtc else run
require(not a.eval_rtc or (out != run and not os.path.lexists(out)), "评估目录必须独立且未使用。")

venvs = [repo / "examples/ur10e_slot/.venv", home / "code/PI0.5/examples/ur10e_slot/.venv",
         repo / ".venv", home / "code/PI0.5/.venv", home / ".venvs/openpi"]
venv = path(env("UV_PROJECT_ENVIRONMENT") or next((v for v in venvs if (v / "bin/python").is_file()), venvs[-1]))
model_python = venv / "bin/python"
data = path(env("OPENPI_DATA_HOME") or repo.parent / "cache/openpi")
teleop = path(env("TELEOP_ROOT") or home / "code/teleopration-gello")
ros = path(env("PI05_ROS_SETUP") or "/opt/ros/humble/setup.bash")
conda = path(env("PI05_CONDA_SH") or home / "miniforge3/etc/profile.d/conda.sh")
fast = conda.parent.parent.parent / "envs/fast/bin/python"
py_path = os.pathsep.join(map(str, [repo, repo / "src", repo / "packages/openpi-client/src"]))
robot_path = os.pathsep.join(map(str, [repo / ".venv/ur10e-client-deps", py_path, repo / capture, teleop]))
model_env = [f"OPENPI_DATA_HOME={data}", f"PYTHONPATH={py_path}", "TORCH_COMPILE_DISABLE=1", "OMP_NUM_THREADS=4"]
robot_env = [f"TELEOP_ROOT={teleop}", f"ROBOT_IP={a.robot_ip}", f"PI05_ROS_SETUP={ros}", f"PI05_CONDA_SH={conda}",
             f"RLT_CLIENT_PATH={robot_path}"]
# A pre-existing tmux server may have inherited a different slot profile.
if a.train_rtc:
    profile = "OPENPI_UR10E_SLOT_PROFILE=" + env("OPENPI_UR10E_SLOT_PROFILE", "")
    robot_env.append(profile)
    model_env.append(profile)
activate = """set -eo pipefail
source "$PI05_ROS_SETUP"
source "$PI05_CONDA_SH"
conda activate fast
set -u
export PYTHONPATH="$RLT_CLIENT_PATH${PYTHONPATH:+:$PYTHONPATH}"
export PYTHON_BIN="$(command -v python)"
unset PI05_CHECKPOINT PI05_PANE_LAUNCHER
"""
# The existing CLI calls its global input() once per episode, outside keys.listen().
# Provide just this prompt via runpy; init.sh and the keyboard listener retain their own TTY.
rounds = """import runpy, subprocess, sys
def confirm(message):
    if input("Enter 准备回位 / q 结束采集 > ") != "":
        return "q"
    subprocess.run(["./examples/ur10e_capture/init.sh", "--service-wait-sec", "30"], check=True)
    return "" if input(message) == "" else "q"
sys.argv.pop(0)
runpy.run_path(sys.argv[0], init_globals={"input": confirm}, run_name="__main__")
"""
model = ["env", *model_env, str(model_python), actor, "--rlt-dir", str(rlt), "--vla-dir", str(vla),
         "--run-dir", str(out), "--chunk-length", str(a.chunk_length), "--port", str(a.port),
         "--viz-port", str(a.viz_port)]
client = ["--port", str(a.port), "--robot-ip", a.robot_ip]
if a.workspace:
    client += ["--workspace", *map(str, a.workspace)]
if a.eval_rtc:
    model += ["--mode", "serve", "--actor-weights", str(snapshot), "--rtc"]
    rollout = ["python", manual, "robot", "--direct", "--rtc", "--init-first",
               "--execute-steps", str(a.chunk_length), "--prompt", prompt, *client]
else:
    model += ["--mode", "episode_barrier"]
    if demo:
        model += ["--demo-buffer", str(demo)]
    if snapshot:
        model += ["--resume", str(snapshot)]
    rollout = ["python", "-c", rounds, actor, "rollout", "--execute", *client]
    if a.train_rtc:
        model.append("--train-rtc")
        rollout.append("--train-rtc")

# Health checks and the rollout WebSocket must both reach the local policy directly.
wait = """no_proxy="${no_proxy:-${NO_PROXY:-}}"
if [[ "$no_proxy" != "*" ]]; then
    no_proxy="127.0.0.1,localhost,::1${no_proxy:+,$no_proxy}"
fi
export no_proxy NO_PROXY="$no_proxy"
started=$SECONDS
deadline=$((started + 900))
echo "等待双相机 (8023) 和策略服务 ($1) 就绪…"
until ss -H -ltn 'sport = :8023' | grep -q . && curl --noproxy '*' -fsS --max-time 2 "http://127.0.0.1:$1/healthz" >/dev/null 2>&1; do
    if (( SECONDS >= deadline )); then echo '相机或策略未就绪，请检查服务窗格。'; exit 1; fi
    sleep 1
    printf '\\r等待相机和策略服务 · 已用 %d 秒 …' "$((SECONDS - started))"
done
printf '\\r相机和策略服务已就绪 · 用时 %d 秒        \\n' "$((SECONDS - started))"
shift
"""
def robot(command, setup=""):
    return ["env", *robot_env, "bash", "-c", activate + setup + 'exec "$@"', "rlt", *command]

hint = "RTC V2 评估，Space 暂停，r 回位，q 退出客户端。" if a.eval_rtc else (
    "在线训练，Enter 确认，s 成功 / f 失败 / d 丢弃 / Space 键盘微调 / Esc 停止。")
commands = {
    "camera": robot([f"./{capture}/start_camera_service.sh"]),
    "backend": robot([f"./{capture}/start_ur10e_backend.sh"], 'export PI05_SLOT_HOMING=1 PI05_RLT_PREFLIGHT_IP="$ROBOT_IP"\n'),
    "model": model,
    "rollout": robot([str(a.port), *rollout], wait + f"echo '{hint}'\n"),
}
label = "RTC V2 在线训练，提前 6 步推理" if a.train_rtc else "在线训练，块间停稳"
print(f"RLT {session} | {'RTC V2 只读评估' if a.eval_rtc else label} | C={a.chunk_length}")
print(f"训练目录 {run}\n本次目录 {out}\n看板 http://127.0.0.1:{a.viz_port}/\n指令 {prompt}", flush=True)
if not a.workspace:
    print("注意：未传 --workspace，客户端没有附加工具 TCP 边界。", flush=True)
if a.print_plan:
    for role, cmd in commands.items():
        print(f"[{role}] {shlex.join(cmd)}")
    sys.exit()

for tool in ("tmux", "ss", "curl", "grep", "bash"):
    require(shutil.which(tool), "缺少 " + tool)
for name in {session, "pi05-ur10e-slot", env("PI05_SLOT_TMUX_SESSION") or "pi05-ur10e-slot",
             env("PI05_TMUX_SESSION") or "pi05-ur10e", "ur10e-capture"}:
    require(not exists(name), f"已有 tmux 会话 {name}，请先核查并关闭，不能同时控制设备。")
for port in (8023, a.port, a.viz_port):
    used = subprocess.check_output(["ss", "-H", "-ltn", f"sport = :{port}"])
    require(not used.strip(), f"端口 {port} 已被占用，请先关闭冲突服务。")

def check_file(file, executable=False):
    require(file.is_file() and os.access(file, os.X_OK if executable else os.R_OK),
            f"缺少或无法{'执行' if executable else '读取'} {file}")

for f in (model_python, fast, teleop / "scripts/start_camera_service.sh", teleop / "scripts/start_gello_to_ur.sh",
          *(repo / capture / f for f in ("start_camera_service.sh", "start_ur10e_backend.sh", "init.sh"))):
    check_file(f, True)
for f in (ros, conda, repo / actor, repo / manual, repo / "scripts/rlt_stage2_learner.py",
          repo / capture / "ur_capture/ros2_node.py", repo / capture / "ur_capture/rlt_dashboard.py",
          rlt / "contract.json", rlt / "rl_token_encoder.pt",
          rlt / "split.json", vla / "model.safetensors", data / "big_vision/paligemma_tokenizer.model"):
    check_file(f)
stats = list(vla.glob("assets/*/train/norm_stats.json"))
require(len(stats) == 1, "VLA 目录应有唯一的 assets/*/train/norm_stats.json。")
check_file(stats[0])
require(not run.exists() or run.is_dir(), "run-dir 必须是目录。")
parent = out
while not parent.exists():
    parent = parent.parent
require(parent.is_dir() and os.access(parent, os.W_OK | os.X_OK), f"无法在 {parent} 写入运行数据。")
if demo:
    check_file(demo)
if snapshot:
    check_file(snapshot)
if a.resume is not None:
    check_file(run / "contract.sha256")
    check_file(run / "manifest.json")
elif not a.eval_rtc and run.exists():
    for f in run.iterdir():
        require(f == demo or (f.name == "demo_buffer.npz" and f.is_file()),
                f"运行目录已有数据 {f.name}，请用 --resume 或全新目录。")
# Probe module availability without importing Torch, ROS, capture or any hardware driver.
def probe(python, search, modules, code="", *args):
    child = dict(os.environ, CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu", PYTHONPATH=search)
    probe_code = """import importlib.util, sys
missing = [x for x in sys.argv.pop(1).split() if importlib.util.find_spec(x) is None]
if missing: sys.exit("Python 缺少依赖 " + ", ".join(missing))
"""
    status = subprocess.run([python, "-B", "-c", probe_code + code, modules, *args], env=child, cwd=repo)
    require(status.returncode == 0, f"预检失败，请检查 {python} 和所选配置。")

probe(fast, robot_path, "numpy scipy PIL yaml websockets msgpack typing_extensions openpi_client teleoperation")
# Only read torch.save metadata. Never invoke pickle globals, allocate tensors or call settings() here.
validate = """
from dataclasses import asdict
import hashlib, io, json, pickle, zipfile
from pathlib import Path
from openpi.rlt.config import PROMPT, sha
from openpi.rlt.stage2.config import Stage2Config, check_disk

class Placeholder(dict):
    def __init__(self, *args): pass
    def __setstate__(self, state): pass

class Metadata(pickle.Unpickler):
    def find_class(self, module, name):
        return Placeholder
    def persistent_load(self, pid):
        return None

def verify(condition, reason):
    if not condition: sys.exit(reason)

run, out, rlt = map(Path, sys.argv[1:4])
chunk, snapshot, demo, mode = sys.argv[4:]
verify(sys.version_info >= (3,11), "模型环境需要 Python 3.11+")
check_disk(out, external=True)
contract = rlt / "contract.json"
identity = sha(contract)
meta = json.loads(contract.read_text())
verify(meta["prompt"] == PROMPT and meta["route"] in ("A", "B"), "Stage 1 路线或 prompt 不匹配")
verify(meta["encoder_sha256"] == sha(rlt / "rl_token_encoder.pt") and meta["split_sha256"] == sha(rlt / "split.json"),
       "Stage 1 编码器或 split 摘要不匹配")
cfg = Stage2Config(chunk_length=int(chunk), exploration_std=0.0, rtc=mode == "train_rtc")
if demo:
    import numpy as np
    with np.load(demo, allow_pickle=False) as d:
        verify(str(d["identity"]) == identity, "demo-buffer 契约不匹配")
        with d.zip.open("action.npy") as header:
            version = np.lib.format.read_magic(header)
            read_header = np.lib.format.read_array_header_1_0 if version == (1,0) else np.lib.format.read_array_header_2_0
            shape = read_header(header)[0]
            verify(len(shape) == 3 and shape[1:] == (int(chunk), 7), "demo-buffer 动作形状不匹配")
if snapshot:
    with zipfile.ZipFile(snapshot) as z:
        name, = [x for x in z.namelist() if x.endswith("/data.pkl")]
        verify(z.getinfo(name).file_size < 16 * 2**20, "快照元数据异常")
        s = Metadata(io.BytesIO(z.read(name))).load()
    verify(s["identity"] == identity and "actor" in s and "step" in s, "快照与 Stage 1 不匹配")
    expected = asdict(cfg)
    if mode == "eval":
        for k in ("safety", "rtc", "exploration_std"):
            expected[k] = s["config"][k]
    verify(s["config"] == expected, "快照参数或 chunk-length 不匹配")
    if mode != "eval":
        verify((run / "contract.sha256").read_text() == identity and Stage2Config.load(run / "manifest.json") == cfg,
               "续训目录与契约或参数不匹配")
        verify({"critic", "target", "actor_opt", "critic_opt", "episodes", "journal_sha", "demo_sha",
                "rng", "python_rng", "numpy_rng", "device_rng", "ready", "actor_updates", "total"} <= s.keys(),
               "续训需要完整 Learner 快照")
        verify(s["demo_sha"] == (sha(demo) if demo else None), "续训示范数据不匹配")
        index = run / "transitions.jsonl"
        rows = [json.loads(x) for x in index.read_bytes().splitlines(True) if x.endswith(b"\\n")] if index.exists() else []
        rows = rows[:s["episodes"]]
        verify(len(rows) == s["episodes"] and hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
               == s["journal_sha"], "续训回放索引不匹配")
"""
probe(model_python, py_path, "torch numpy yaml websockets msgpack safetensors transformers", validate,
      run, out, rlt, str(a.chunk_length), str(snapshot or ""), str(demo or ""),
      "eval" if a.eval_rtc else "train_rtc" if a.train_rtc else "resume")
print("静态预检通过。模型完整性、ROS 与设备状态需在实际启动时确认。", flush=True)
if a.check:
    sys.exit()

# Allocate all four panes before starting services. Keep dead panes for shutdown verification.
camera = tmux("new-session", "-d", "-s", session, "-n", "rlt", "-c", str(repo), "-P", "-F", "#{pane_id}")
tmux("set-option", "-t", session, "mouse", "on")
tmux("set-option", "-w", "-t", camera, "remain-on-exit", "on")
tmux("set-option", "-w", "-t", camera, "pane-border-status", "top")
tmux("set-option", "-w", "-t", camera, "pane-border-format", "#{@rlt_title}")
def split(pane, axis):
    return tmux("split-window", "-d", axis, "-t", pane, "-c", str(repo), "-P", "-F", "#{pane_id}")
right = split(camera, "-h")
panes = {"camera": camera, "backend": split(camera, "-v"), "model": right, "rollout": split(right, "-v")}
owner = dict(script=str(script), panes=panes, train=None if a.eval_rtc else str(run), initial=checkpoint_stamp(run))
tmux("set-option", "-t", session, "@rlt_owner", json.dumps(owner))
titles = {"camera":"双相机", "backend":"UR10e backend",
          "model":f"RLT {'RTC V2' if a.eval_rtc else 'Actor + Learner'} | 看板 {a.viz_port}", "rollout":"回位与交互"}
for role in ("model", "camera", "backend", "rollout"):
    pane = panes[role]
    tmux("set-option", "-p", "-t", pane, "@rlt_title", titles[role])
    tmux("respawn-pane", "-k", "-t", pane, "-c", str(repo), *commands[role])
tmux("select-pane", "-t", panes["rollout"])
if a.detach:
    print("tmux attach-session -t " + target)
else:
    os.execlp("tmux", "tmux", "switch-client" if env("TMUX") else "attach-session", "-t", target)
PY
