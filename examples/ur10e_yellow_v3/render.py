from pathlib import Path
import time

import av
from expert import build
from expert import cfg
import mujoco
import numpy as np
from PIL import Image


def setup():
    m = build()
    r = mujoco.Renderer(m, height=168, width=224)
    r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
    r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
    return m, r


def frames(m, r, x, indices):
    d = mujoco.MjData(m)
    a = x["tray"]
    m.body("field_tray").pos[:] = a[:3]
    m.body("field_tray").quat[:] = a[3:]
    rng = np.random.default_rng(int(x["seed"]))
    m.geom("field_tabletop").rgba[:3] = rng.uniform(0.31, 0.38)
    m.geom("field_target_geom").rgba[:3] = [rng.uniform(0.72, 0.91), rng.uniform(0.38, 0.51), 0.014]
    qs = x["q"]
    for i in indices:
        d.qpos[:] = qs[i]
        mujoco.mj_forward(m, d)
        for j, c in enumerate(["field_overview", "field_detail"]):
            r.update_scene(d, camera=c)
            intrinsics = cfg["K" + str(j)]
            for cam in r.scene.camera:
                scale = (cam.frustum_top - cam.frustum_bottom) / 480
                cam.frustum_center += (320 - intrinsics[0][2]) * scale
                cam.frustum_top += (intrinsics[1][2] - 240) * scale
                cam.frustum_bottom += (intrinsics[1][2] - 240) * scale
            yield r.render()


if __name__ == "__main__":
    m, r = setup()
    t = time.time()
    x = np.load("sim/0000.npz")
    for n, img in enumerate(frames(m, r, x, range(len(x["q"])))):
        if n // 2 in [0, 95, 155, 224, 250, 282]:
            Image.fromarray(img).save(f"v{n}.png")
    print(n, time.time() - t)
    r.close()


def encode(i, m, r):
    path = Path("movie") / f"{i:04}.mp4"
    if path.exists():
        return
    x = np.load(f"sim/{i:04}.npz")
    tmp = path.with_suffix(".tmp.mp4")
    with av.open(str(tmp), "w") as f:
        st = f.add_stream("libx264", rate=30)
        st.width = 448
        st.height = 168
        st.pix_fmt = "yuv444p"
        st.options = {"crf": "13", "preset": "veryfast", "threads": "2", "keyint": "30"}
        it = frames(m, r, x, range(len(x["q"])))
        for im in it:
            pair = np.concatenate((im, next(it)), axis=1)
            for packet in st.encode(av.VideoFrame.from_ndarray(pair, format="rgb24")):
                f.mux(packet)
        for packet in st.encode():
            f.mux(packet)
    tmp.replace(path)
