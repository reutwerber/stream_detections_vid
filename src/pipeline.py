import time
import cv2
import numpy as np
import multiprocessing as mp
from multiprocessing import shared_memory
import logging

from .worker_reader import reader_proc, SENTINEL as R_SENTINEL
from .worker_player import player_proc, SENTINEL as P_SENTINEL

# Ensure both modules agree on the sentinel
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

    q = ctx.Queue(maxsize=num_slots)
    free_slots = ctx.Queue(maxsize=num_slots)
    for i in range(num_slots):
        free_slots.put(i)

    dtype_np = np.dtype(dtype_str)
    nbytes = int(num_slots * np.prod(shape) * dtype_np.itemsize)
    shm = shared_memory.SharedMemory(create=True, size=nbytes)

    reader = ctx.Process(
        target=reader_proc,
        args=(video_path, q, free_slots, stop, shm.name, shape, dtype_str, num_slots),
        daemon=True,
    )
    player = ctx.Process(
        target=player_proc,
        args=(q, free_slots, stop, shm.name, shape, dtype_str, num_slots),
        daemon=False,
    )

    reader.start()
    player.start()

    try:
        while True:
            if not player.is_alive():
                stop.set()
                break
            if not reader.is_alive():
                try:
                    q.put_nowait(SENTINEL)
                except Exception:
                    pass
                break
            time.sleep(0.1)
    finally:
        player.join(timeout=2.0)
        if player.is_alive():
            player.terminate()
            player.join()

        reader.join(timeout=2.0)
        if reader.is_alive():
            reader.terminate()
            reader.join()

        shm.close()
        shm.unlink()
