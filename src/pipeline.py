import time
import cv2
import numpy as np
import multiprocessing as mp
from multiprocessing import shared_memory

from .worker_reader import reader_proc, SENTINEL as SENTINEL_R
from .worker_process import process_proc, SENTINEL as SENTINEL_P
from .worker_player import player_proc, SENTINEL as SENTINEL_D

SENTINEL = None


def probe_video_shape_dtype(video_path: str):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    ok, frame0 = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("Could not read first frame from video.")
    return frame0.shape, frame0.dtype


def run(video_path: str, num_slots: int = 60):
    ctx = mp.get_context("spawn")
    stop = ctx.Event()

    shape, dtype = probe_video_shape_dtype(video_path)
    dtype_str = np.dtype(dtype).str

    free_slots = ctx.Queue(maxsize=num_slots)
    for i in range(num_slots):
        free_slots.put(i)

    q_r2p = ctx.Queue(maxsize=num_slots)  # reader -> process
    q_p2d = ctx.Queue(maxsize=num_slots)  # process -> display

    nbytes = int(num_slots * np.prod(shape) * np.dtype(dtype_str).itemsize)
    shm = shared_memory.SharedMemory(create=True, size=nbytes)

    reader = ctx.Process(
        target=reader_proc,
        args=(video_path, q_r2p, free_slots, stop, shm.name, shape, dtype_str, num_slots),
        daemon=True,
    )
    worker = ctx.Process(
        target=process_proc,
        args=(q_r2p, q_p2d, stop, shm.name, shape, dtype_str, num_slots),
        daemon=True,
    )
    player = ctx.Process(
        target=player_proc,
        args=(q_p2d, free_slots, stop, shm.name, shape, dtype_str, num_slots),
        daemon=False,
    )

    reader.start()
    worker.start()
    player.start()

    try:
        while True:
            if not player.is_alive():
                stop.set()
                break
            if not reader.is_alive() or not worker.is_alive():
                stop.set()
                # ensure player unblocks
                try:
                    q_p2d.put_nowait(SENTINEL)
                except Exception:
                    pass
                break
            time.sleep(0.1)
    finally:
        for p in (player, worker, reader):
            p.join(timeout=2.0)
            if p.is_alive():
                p.terminate()
                p.join()

        shm.close()
        shm.unlink()
