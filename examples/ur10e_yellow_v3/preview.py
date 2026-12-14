# ruff: noqa: RUF001 - Chinese punctuation in the review page.
import base64
from io import BytesIO
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image

root = Path.cwd()


def data(p):
    return base64.b64encode(p.read_bytes()).decode()


def clip(i):
    out = Path.cwd() / f"{i:04}.mp4"
    with av.open(str(root / f"movie/{i:04}.mp4")) as f, av.open(str(out), "w") as dst:
        stream = dst.add_stream("libx264", rate=30)
        stream.width = 448
        stream.height = 168
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "16", "threads": "2"}
        for frame in f.decode(video=0):
            for packet in stream.encode(frame.reformat(format="yuv420p")):
                dst.mux(packet)
        for packet in stream.encode():
            dst.mux(packet)
    return data(out)


html = """<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>黄块 V3.1 · 双机位与专家示范</title>
<style>
*{box-sizing:border-box}body{background:#f5f6f4;color:#203445;font:16px/1.6 system-ui;margin:0}main{max-width:980px;margin:32px auto;padding:0 18px}
small{color:#376862;font-weight:650}h1{margin:6px 0;font-size:30px}h2{font-size:19px;margin:12px 0}header,footer{padding:14px 0}
section{border-radius:12px;background:white;padding:18px 24px;margin-bottom:18px;border:1px solid #dae0de}figure{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin:0}
img,video{width:100%;display:block;min-width:0}button{border:0;background:#e6eeec;color:#20423c;border-radius:7px;font:inherit;padding:6px 15px;margin:0 5px 9px 0;cursor:pointer}button.on{background:#145852;color:white}p{margin:10px 0;font-size:14px}b{color:#a85d04}
</style><main><header><small>UR10e　/　MuJoCo　/　黄块 V3.1</small><h1>黄块第一槽的三种示范</h1>
左侧为固定相机，右侧为随末端运动的腕相机。黄块 29.7 × 24.3 × 64 mm，净槽口 39.5 × 32 mm。视频来自脚本专家，学习策略的表现需另行测试。</header>
<section><h2>仿真双机位　·　30 Hz</h2><nav></nav><video controls muted loop playsinline preload="auto"></video><p id="note"></p></section>
<section><h2>实采双机位　·　训练示范 #00</h2>
<p>起始位置</p><figure>"""
for i in (0, 390):
    if i:
        html += "</figure><p>接近放手</p><figure>"
    for cam in ["opst", "wrist"]:
        html += '<img alt="' + cam + '" src="data:image/png;base64,' + data(root / f"0/{cam}{i}.png") + '">'
html += "</figure></section><section><h2>腕机对照　·　左侧为真机，右侧为仿真</h2>"
with np.load(root / "sim/0000.npz") as x:
    phase = x["phase"]
    compare = {
        0: (0, "张开"),
        int(np.flatnonzero(phase == "lift")[-1]): (240, "夹持"),
        int(np.flatnonzero(phase == "insert")[-1]): (390, "下插"),
    }
with av.open(str(root / "movie/0000.mp4")) as stream:
    for i, frame in enumerate(stream.decode(video=0)):
        if i not in compare:
            continue
        j, label = compare[i]
        buf = BytesIO()
        Image.fromarray(frame.to_ndarray(format="rgb24")[:, 224:]).save(buf, format="PNG")
        real = data(root / f"0/wrist{j}.png")
        sim = base64.b64encode(buf.getvalue()).decode()
        html += f'<p>{label}</p><figure><img alt="真机" src="data:image/png;base64,{real}"><img alt="仿真" src="data:image/png;base64,{sim}"></figure>'
html += (
    """<p>两组画面用于比对视场和遮挡，黄块与槽盒初始位置不同。仿真复现了网格桌面、单个黄块、4×4 槽盒和指尖。线缆、倒影、照明及部分机身细节仍有差异。</p></section>
<footer>生成 1,100 条通过检查的轨迹。训练集 850 条直接插入、100 条偏移纠正、50 条碰沿恢复。验证和测试各 50 条。<br>轨迹成功指抓起后松爪，黄块在目标格内直立触底并稳定。接触按约 6–7 毫秒间隔抽查。</footer></main>
<script>const items="""
    + json.dumps(
        [
            [name, note, clip(i)]
            for i, name, note in [
                (0, "直接插入", "示范 #0000　按抓取后的黄块位置计算下插目标。"),
                (17, "偏移纠正", "示范 #0017　先偏离槽心，再依据实际夹持偏移重新对齐。"),
                (19, "碰沿恢复", "示范 #0019　触沿后抬起、回正并重插。故意制造碰沿的动作在训练中不计损失。"),
            ]
        ],
        ensure_ascii=False,
    )
    + """;
let vid=document.querySelector('video');function select(i){vid.src='data:video/mp4;base64,'+items[i][2];document.querySelector('#note').textContent=items[i][1];document.querySelectorAll('button').forEach((b,j)=>b.className=i===j?'on':'');if(i!==0)vid.play().catch(()=>{})}
items.forEach(([name],i)=>{let b=document.createElement('button');b.textContent=name;b.onclick=()=>select(i);document.querySelector('nav').append(b)});select(0)</script></html>"""
)
Path("preview.html").write_text(html)
