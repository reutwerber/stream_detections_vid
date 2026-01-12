import queue
import cv2
import numpy as np
from multiprocessing import shared_memory

SENTINEL = None

def reader_proc(video_path, q, free_slots, stop, shm_name, shape, dtype_str, num_slots: int):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        stop.set()
        q.put_nowait(SENTINEL)

        raise RuntimeError(f"Failed to open video: {video_path}")

    dtype = np.dtype(dtype_str)

    shm = shared_memory.SharedMemory(name=shm_name)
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
            q.put((frame_id, pts_ms, slot_id))
            frame_id += 1

    finally:
        cap.release()
        try:
            q.put(SENTINEL)
        except Exception:
            pass
        shm.close()
