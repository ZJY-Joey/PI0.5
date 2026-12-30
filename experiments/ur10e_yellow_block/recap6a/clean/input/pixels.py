"""Shared CPU decoder. Reused on GPU host before training, without CUDA."""

import hashlib
import io
import numpy as np
from PIL import Image
import av


def sha(x):
    return hashlib.sha256(x).hexdigest()


def array_hash(x):
    f = io.BytesIO()
    np.lib.format.write_array_header_1_0(f, np.lib.format.header_data_from_array_1_0(x))
    h = hashlib.sha256(f.getvalue())
    h.update(memoryview(x))
    return h.hexdigest()


def decode(row, paths, indices=None):
    n = row["frames"]
    out = np.empty((n, 2, 168, 224, 3), np.uint8)
    mins = []
    for j, path in enumerate(paths):
        blob = path.read_bytes()
        key = path.name
        filehash = sha(blob)
        assert row["source_hashes"].setdefault(key, filehash) == filehash
        with av.open(io.BytesIO(blob)) as stream:
            v = stream.streams.video[0]
            v.thread_count = 2
            demo = indices is None
            assert (v.width, v.height) == ((224, 336) if demo else (640, 480))
            assert v.average_rate == 30
            pos = count = 0
            pts = -1
            low = 255
            for i, frame in enumerate(stream.decode(v)):
                assert not frame.is_corrupt and frame.pts > pts
                pts = frame.pts
                count += 1
                rgb = frame.to_ndarray(format="rgb24")
                low = min(low, int(rgb[::8, ::8].std()))
                if demo:
                    out[i] = rgb.reshape(2, 168, 224, 3)
                    pos += 1
                elif pos < n and i == indices[pos, j]:
                    stop = int(np.searchsorted(indices[:, j], i, side="right"))
                    out[pos:stop, j] = np.asarray(
                        Image.fromarray(rgb).resize((224, 168), getattr(Image, "Resampling", Image).BILINEAR)
                    )
                    pos = stop
            assert pos == n and count == (n if demo else row["timing"][key[:-4]]["decoded_frames_expected"])
            mins.append(low)
    assert min(mins) > 3
    pixel_hash = sha(memoryview(out))
    assert pixel_hash == row.setdefault("pixels_sha256", pixel_hash)
    assert array_hash(out) == row["images_sha256"]
    return out, mins
