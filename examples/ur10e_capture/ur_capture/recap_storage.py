"""Crash-resistant recording primitives. All sensor streaming I/O runs off the control thread."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import csv
import errno
from fractions import Fraction
import json
import os
import queue
import threading
import time

import numpy as np

CAMERAS = ("base", "wrist")
FPS = 30
SEGMENT_FRAMES = 2 * FPS
SYNC_SECONDS = 1.0


def sync_directory(folder):
    fd = os.open(folder, os.O_DIRECTORY | os.O_RDONLY)
    try:
        try:
            os.fsync(fd)
        except OSError as exc:
            # Some removable filesystems do not implement directory fsync.
            if exc.errno not in (errno.EINVAL, errno.ENOTSUP):
                raise
    finally:
        os.close(fd)


def sync_file(path):
    with path.open("rb") as file:
        os.fsync(file.fileno())


def flush(file):
    file.flush()
    os.fsync(file.fileno())


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as file:
        file.write(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        flush(file)
    temp.replace(path)
    sync_directory(path.parent)


class Journal:
    """Append-only records. Never block a controller callback on a slow disk."""

    def __init__(self, directory, transform):
        self.directory = directory
        self.transform = transform
        self.error = None
        self.queue = queue.Queue(maxsize=512)
        self.finished = threading.Event()
        self.thread = threading.Thread(target=self.run, name="recap-journal", daemon=True)
        self.thread.start()

    def put(self, kind, data):
        try:
            self.queue.put_nowait((kind, data))
        except queue.Full:
            self.error = RuntimeError("录制日志写入积压")

    def run(self):
        try:
            with (self.directory / "journal.jsonl").open("x", encoding="utf-8") as file:
                sync_directory(self.directory)
                deadline = time.monotonic() + SYNC_SECONDS
                while not self.finished.is_set() or not self.queue.empty():
                    try:
                        kind, data = self.queue.get(timeout=0.05)
                    except queue.Empty:
                        pass
                    else:
                        if kind == "trace":
                            # Use the same model coordinate conversion as the final CSVs.
                            data = {
                                **data,
                                **{k: np.asarray(self.transform(data[k])).tolist() for k in ("state", "applied")},
                            }
                        file.write(json.dumps([kind, data], ensure_ascii=False, allow_nan=False) + "\n")
                    if time.monotonic() >= deadline:
                        flush(file)
                        deadline = time.monotonic() + SYNC_SECONDS
                flush(file)
        except Exception as exc:
            self.error = exc

    def close(self):
        self.finished.set()
        self.thread.join(timeout=5)
        if self.thread.is_alive():
            raise RuntimeError("日志线程未及时结束")
        if self.error:
            raise RuntimeError(f"录制日志异常 {self.error}") from self.error


class Segments:
    """Publish both videos and their shared index together by renaming a directory."""

    def __init__(self, directory, trial_id, header):
        import cv2  # noqa: PLC0415

        self.cv = cv2
        self.root = directory
        self.trial_id = trial_id
        self.header = header
        self.writers = {}
        self.index = None
        self.shapes = {}
        self.number = 0
        self.count = 0
        self.total = 0
        self.sync_jobs = deque()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="recap-video-sync")

    def check(self):
        while self.sync_jobs and self.sync_jobs[0].done():
            self.sync_jobs.popleft().result()

    def finish(self):
        self.release()
        self.pool.shutdown(wait=True)
        self.check()

    def append(self, pair, receipt):
        self.check()
        if self.count == 0:
            self.start = receipt
            self.part = self.root / f"{self.number:06d}.partial"
            self.part.mkdir()
            self.index = (self.part / "frames.csv").open("x", newline="")
            self.table = csv.writer(self.index)
            self.table.writerow(self.header)
        for key, frame in zip(CAMERAS, (pair.opst_frame, pair.wrist_frame), strict=True):
            image = frame.bgr
            h, w, c = image.shape
            if c != 3 or w * 3 != h * 4 or image.dtype != np.uint8:
                raise RuntimeError("expected 4:3 BGR camera frames")
            if self.shapes.setdefault(key, image.shape) != image.shape or not 0 < frame.capture_monotonic_ns <= receipt:
                raise RuntimeError("invalid image sequence")
            if key not in self.writers:
                path = self.part / f"{key}.mp4"
                writer = self.cv.VideoWriter(str(path), self.cv.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
                if not writer.isOpened():
                    raise RuntimeError("mp4v encoder unavailable")
                self.writers[key] = writer
                if self.total == 0 and key == "base":
                    photo = self.root.parent / "start.jpg"
                    if not self.cv.imwrite(str(photo), image):
                        raise RuntimeError("could not save initial view")
                    self.sync_jobs.append(self.pool.submit(sync_file, photo))
            self.writers[key].write(image)
            self.table.writerow(
                [self.trial_id, key, pair.pair_sequence, frame.capture_monotonic_ns, receipt, f"{key}.mp4", self.total]
            )
        self.count += 1
        self.total += 1
        if self.count >= SEGMENT_FRAMES or receipt - self.start >= 2_000_000_000:
            self.commit()

    def release(self):
        for writer in self.writers.values():
            writer.release()
        self.writers.clear()
        if self.index is not None:
            self.index.close()
            self.index = None

    def commit(self):
        if not self.count:
            return
        self.release()
        sealed = self.root / f"{self.number:06d}"
        self.part.rename(sealed)
        # A storage flush can take longer than the camera queue can absorb. Pass
        # paths only to a separate worker. Never retain raw images in that queue.
        self.check()
        if len(self.sync_jobs) >= 4:
            raise RuntimeError("采集盘持续写入积压，保留现有视频分段")
        self.sync_jobs.append(self.pool.submit(sync_segment, sealed))
        self.number += 1
        self.count = 0


def sync_segment(part):
    for name in ("base.mp4", "wrist.mp4", "frames.csv"):
        sync_file(part / name)
    sync_directory(part)
    sync_directory(part.parent)


def verify_count(path, expected):
    import cv2  # noqa: PLC0415

    video = cv2.VideoCapture(str(path))
    try:
        if not video.isOpened() or int(video.get(cv2.CAP_PROP_FRAME_COUNT)) != expected:
            raise RuntimeError(f"{path.name}: incomplete video")
    finally:
        video.release()


def join_video(paths, dest, expected):
    """Copy MPEG-4 packets with contiguous timestamps. Fall back to OpenCV in ROS-only environments."""
    try:
        import av  # noqa: PLC0415
    except ImportError:
        av = None
    if av is None or not hasattr(av.container.OutputContainer, "add_stream_from_template"):
        join_opencv(paths, dest)
    else:
        clock = Fraction(1, FPS)
        index = 0
        with av.open(str(dest), "w") as out:
            stream = None
            for path in paths:
                with av.open(str(path)) as src:
                    video = src.streams.video[0]
                    if stream is None:
                        stream = out.add_stream_from_template(video)
                    for packet in src.demux(video):
                        if not packet.size:
                            continue
                        packet.stream = stream
                        packet.time_base = clock
                        packet.pts = packet.dts = index
                        packet.duration = 1
                        out.mux(packet)
                        index += 1
        if index != expected:
            raise RuntimeError("分段视频与帧索引数量不符")
    verify_count(dest, expected)
    sync_file(dest)


def join_opencv(paths, dest):
    import cv2  # noqa: PLC0415

    writer = None
    try:
        for path in paths:
            video = cv2.VideoCapture(str(path))
            try:
                while True:
                    ok, image = video.read()
                    if not ok:
                        break
                    if writer is None:
                        writer = cv2.VideoWriter(str(dest), cv2.VideoWriter_fourcc(*"mp4v"), FPS, image.shape[1::-1])
                        if not writer.isOpened():
                            raise RuntimeError("无法合并视频")
                    writer.write(image)
            finally:
                video.release()
    finally:
        if writer is not None:
            writer.release()


def merge_segments(directory, dest, *, parts=None):
    """Read only the contiguous committed prefix. Keep source segments until the final outcome is durable."""
    if parts is None:
        parts = sorted(p for p in directory.iterdir() if len(p.name) == 6 and p.name.isdigit() and p.is_dir())
    if not parts:
        raise RuntimeError("没有完整的双机位视频分段")
    count = 0
    index_file = dest / "frames.tmp"
    with index_file.open("w", newline="") as output:
        writer = csv.writer(output)
        for number, part in enumerate(parts):
            if part.name != f"{number:06d}" or part.is_symlink():
                raise RuntimeError("视频分段不连续")
            with (part / "frames.csv").open(newline="") as source:
                table = csv.reader(source)
                header = next(table)
                if not number:
                    writer.writerow(header)
                for row in table:
                    if row[1] != CAMERAS[count % 2] or int(row[-1]) != count // 2:
                        raise RuntimeError("视频帧索引不连续")
                    writer.writerow(row)
                    count += 1
            if count % 2:
                raise RuntimeError("双路视频缺帧")
        flush(output)
    for key in CAMERAS:
        temp = dest / f"{key}.tmp.mp4"
        join_video([part / f"{key}.mp4" for part in parts], temp, count // 2)
        temp.replace(dest / f"{key}.mp4")
    index_file.replace(dest / "frames.csv")
    sync_directory(dest)
    return count // 2
