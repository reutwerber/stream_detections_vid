import queue
import cv2
import numpy as np
from multiprocessing import shared_memory

SENTINEL = None

def blur_boxes(frame, boxes, ksize=31):
    """
    frame: BGR image (numpy array)
    boxes: list of (x, y, w, h)
    ksize: odd kernel size for GaussianBlur
    """
    h_img, w_img = frame.shape[:2]
    if ksize % 2 == 0:
        ksize += 1  # must be odd

    for (x, y, w, h) in boxes:
        # Clamp to image bounds (important!)
        x0 = max(0, x)
        y0 = max(0, y)
        x1 = min(w_img, x + w)
        y1 = min(h_img, y + h)

        if x1 <= x0 or y1 <= y0:
            continue

        roi = frame[y0:y1, x0:x1]
        frame[y0:y1, x0:x1] = cv2.GaussianBlur(roi, (ksize, ksize), 0)

    return frame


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
            ret, frame = cap.read()
            if not ret:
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
