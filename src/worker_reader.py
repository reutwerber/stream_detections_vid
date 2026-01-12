import queue
import cv2
import numpy as np
from multiprocessing import shared_memory
import multiprocessing as mp
from multiprocessing.synchronize import Event

SENTINEL = None

def reader_proc(
    video_path: str,
    q_out: mp.Queue, # FrameMeta
    free_slots: mp.Queue, # int
    stop: Event,
    shm_name: str,
    shape: tuple[int, int, int],
    dtype_str: str,
    num_slots: int) -> None:

    # capture video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        stop.set()
        q_out.put_nowait(SENTINEL)

        raise RuntimeError(f"Failed to open video: {video_path}")

    # write frame to shared memory
    shm = shared_memory.SharedMemory(name=shm_name)
    dtype = np.dtype(dtype_str)
    ring = np.ndarray((num_slots, *shape), dtype=dtype, buffer=shm.buf)

    frame_id = 0
    try:
        while not stop.is_set():
            ret, frame = cap.read()
            if not ret:
                break

            try:
                slot_id = free_slots.get(timeout=0.2)
            except queue.Empty:
                continue

            ring[slot_id][:] = frame
            pts_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            q_out.put((frame_id, pts_ms, slot_id))
            frame_id += 1

    finally:
        cap.release()
        try:
            q_out.put(SENTINEL)
        except Exception:
            pass
        shm.close()
