import queue
import cv2
import numpy as np
from multiprocessing import shared_memory

SENTINEL = None

def reader_proc(video_path, q, free_slots, stop, shm_name, shape, dtype_str, num_slots: int):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        stop.set()
        try:
            q.put_nowait(SENTINEL)
        except Exception:
            pass
        raise RuntimeError(f"Failed to open video: {video_path}")

    dtype = np.dtype(dtype_str)

    shm = shared_memory.SharedMemory(name=shm_name)
    ring = np.ndarray((num_slots, *shape), dtype=dtype, buffer=shm.buf)

    frame_id = 0
    try:
        while not stop.is_set():
            ok, frame = cap.read()
            if not ok:
                break

            pts_ms = cap.get(cv2.CAP_PROP_POS_MSEC)

            try:
                slot_id = free_slots.get(timeout=0.2)
            except queue.Empty:
                continue

            if frame.shape != shape:
                frame = cv2.resize(frame, (shape[1], shape[0]))
            if frame.dtype != dtype:
                frame = frame.astype(dtype, copy=False)

            ring[slot_id][:] = frame
            q.put((frame_id, pts_ms, slot_id))
            frame_id += 1

    finally:
        cap.release()
        try:
            q.put(SENTINEL)
        except Exception:
            pass
        shm.close()
