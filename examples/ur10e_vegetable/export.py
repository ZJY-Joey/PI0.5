"""Write independent LeRobot v2.1 splits, with one lossless image Parquet per episode."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
from scipy.spatial.transform import Rotation
from lerobot.common.datasets.utils import DEFAULT_FEATURES, create_empty_dataset_info, get_hf_features_from_features
from contract import CAMERAS, FPS, TASK, pose_on_home_branch, rgb224

def put_json(p, value):
    p.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")

def jsonlines(p, rows):
    p.write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in rows))

def stats(a):
    return {k:np.atleast_1d(v).tolist() for k,v in {"mean":a.mean(axis=0),"std":a.std(axis=0),
            "min":a.min(axis=0),"max":a.max(axis=0),"count":len(a)}.items()}

def normstats(a):
    a=a.astype(np.float64)
    return {k:v.tolist() for k,v in zip(("mean","std","q01","q99"),(a.mean(0),a.std(0),*np.quantile(a,[.01,.99],axis=0)))}

def check_rotations(raw, unwrapped):
    before=Rotation.from_rotvec(raw[:,3:6])
    after=Rotation.from_rotvec(unwrapped[:,3:6].astype(float))
    assert np.max((before.inv()*after).magnitude())<1e-5
    return [float(np.linalg.norm(np.diff(x[:,3:6],axis=0),axis=1).max()) for x in (raw,unwrapped)]

def encode_pair(args):
    directory, row=args
    images={}
    for field,cam in CAMERAS.items():
        src=row[cam]
        content=(directory/src["path"]).read_bytes()
        if hashlib.sha256(content).hexdigest()!=src["sha256"]:
            raise ValueError(f"Frame digest mismatch: {directory.name} {src['path']}")
        with Image.open(io.BytesIO(content)) as img:
            assert img.size==(640,480)
            im=rgb224(img)
        encoded=io.BytesIO()
        Image.fromarray(im).save(encoded,format="PNG",compress_level=1)
        images[field]=(im,{"bytes":encoded.getvalue(),"path":None})
    return images

def main(
    raw,
    out,
    manifest,
    *,
    splits=("train", "val", "test"),
    write_norm_stats=True,
    capture_task="place_in_basket",
    capture_object="vegetable",
    task_prompt=TASK,
):
    out.mkdir(parents=True,exist_ok=True)
    if (out/"COMPLETE").exists():raise FileExistsError(out/"COMPLETE")
    spec=json.loads(manifest.read_text())
    horizon = spec["horizon"]
    assert (spec["fps"], spec["task"]) == (FPS, task_prompt) and horizon > 0
    accepted=[r for r in spec["episodes"] if "split" in r]
    assert len({r["episode"] for r in accepted})==len(accepted)
    groups={r["scene_group"]:r["split"] for r in accepted if "scene_group" in r}
    assert all(groups[r["scene_group"]]==r["split"] for r in accepted if "scene_group" in r)
    dimensions=["x_m","y_m","z_m","rx_rad","ry_rad","rz_rad","gripper_open_positive"]
    vec={"dtype":"float32","shape":(7,),"names":dimensions}
    image={"dtype":"image","shape":(224,224,3),"names":["height","width","channel"]}
    features={**DEFAULT_FEATURES,"state":vec,"actions":vec,**{k:image for k in CAMERAS}}
    schema=get_hf_features_from_features(features).arrow_schema
    states=[]; actions=[]; summary={}; max_jumps=[0.,0.]
    for split in splits:
        subset = [row for row in accepted if row["split"] == split]
        meta=out/split/"meta";data=out/split/"data/chunk-000"
        meta.mkdir(parents=True,exist_ok=True);data.mkdir(parents=True,exist_ok=True)
        index=0; episodes=[]; ep_stats=[]; starts=[]
        with ThreadPoolExecutor(max_workers=12) as pool:
            for idx,entry in enumerate(subset):
                d=raw/entry["episode"]
                m=json.loads((d/"metadata.json").read_text())
                assert (d/"READY").exists() and (m["task"], m["object"], m["outcome"]) == (
                    capture_task, capture_object, "success"
                )
                rows=[json.loads(l) for l in (d/"records.jsonl").read_text().splitlines()]
                assert len(rows)==entry["n"]
                rows=rows[entry["start"]:entry["stop"]]
                n = len(rows)
                assert n >= horizon and not entry["gaps"]
                telemetry=[r["telemetry"] for r in rows]
                s=np.array([[*t["actual_tcp_pose_rotvec"],t["gripper_actual_open_positive"]] for t in telemetry])
                a=np.array([t["control.observed_action"]["action"] for t in telemetry])
                raw_s,raw_a=s,a
                s,a=pose_on_home_branch(s),pose_on_home_branch(a)
                max_jumps=np.maximum(max_jumps,np.maximum(check_rotations(raw_s,s),check_rotations(raw_a,a))).tolist()
                count = n - horizon + 1
                cols={"state":s,"actions":a,"index":np.arange(index,index+n),"timestamp":np.arange(n,dtype=np.float32)/FPS,
                      "frame_index":np.arange(n),"episode_index":np.full(n,idx),"task_index":np.zeros(n,np.int64)}
                estats={k:stats(v) for k,v in cols.items()}
                pixels={k:[] for k in CAMERAS}
                fname=data/f"episode_{idx:06d}.parquet"
                with pq.ParquetWriter(fname,schema,compression="zstd") as writer:
                    for begin in range(0,n,32):
                        end=min(n,begin+32)
                        batch={k:v[begin:end].tolist() for k,v in cols.items()}
                        batch.update({k:[] for k in CAMERAS})
                        for frame, pair in enumerate(pool.map(encode_pair,[(d,r) for r in rows[begin:end]]),begin):
                            for k,(im,blob) in pair.items():
                                batch[k].append(blob)
                                if frame%10==0:pixels[k].append(im[::8,::8])
                        writer.write_table(pa.Table.from_pydict(batch,schema=schema))
                assert pq.ParquetFile(fname).metadata.num_rows==n
                for k,pix in pixels.items():
                    imstats=stats(np.concatenate(pix).reshape(-1,3).astype(float)/255)
                    imstats.update({key:np.array(imstats[key]).reshape(3,1,1).tolist() for key in ("min","max","mean","std")})
                    imstats["count"]=[len(pix)];estats[k]=imstats
                ep_stats.append({"episode_index":idx,"stats":estats})
                episodes.append({"episode_index":idx,"tasks":[task_prompt],"length":n})
                starts.append(dict(episode_index=idx,raw_episode=d.name,global_start=index,valid_starts=count,
                                   raw_first=entry["start"],raw_stop=entry["stop"],
                                   **{key: entry[key] for key in ("scene_group", "stage") if key in entry}))
                if split == "train" and write_norm_stats:
                    states.append(s[:count])
                    # Match the actions visible across all complete training windows.
                    actions.append(np.stack([a[k : k + count] for k in range(horizon)], axis=1).reshape(-1, 7))
                index+=n
                print(split,idx+1,len(subset),d.name,flush=True)
        info=create_empty_dataset_info("v2.1",FPS,"ur10e",features,False)
        info.update(total_episodes=len(subset),total_frames=index,total_tasks=1,total_chunks=1,splits={split:f"0:{len(subset)}"})
        put_json(meta/"info.json",info);jsonlines(meta/"episodes.jsonl",episodes);jsonlines(meta/"episodes_stats.jsonl",ep_stats)
        jsonlines(meta/"tasks.jsonl",[{"task_index":0,"task":task_prompt}]);put_json(meta/"full_windows.json",starts)
        summary[split]={"episodes":len(subset),"frames":index,"starts":sum(r["valid_starts"] for r in starts)}
    if write_norm_stats:
        put_json(
            out / "norm_stats.json",
            {"norm_stats": {"state": normstats(np.concatenate(states)), "actions": normstats(np.concatenate(actions))}},
        )
    put_json(out/"summary.json",{"splits":summary,"max_rotvec_step_before_after_rad":max_jumps,
                                "manifest_sha256":hashlib.sha256(manifest.read_bytes()).hexdigest()})
    (out/"episode_manifest.json").write_bytes(manifest.read_bytes())
    (out/"COMPLETE").write_text("verified export\n")
    print(summary,max_jumps)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("out",type=Path);p.add_argument("manifest",type=Path)
    a=p.parse_args();main(a.raw,a.out,a.manifest)
