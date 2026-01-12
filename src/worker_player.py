import time
import queue
import cv2
import numpy as np
import logging
from multiprocessing import shared_memory

from .utils import ms_to_hhmmss_ms

SENTINEL = None

def player_proc(q, free_slots, stop, shm_name, shape, dtype_str, num_slots: int, window_name="Video"):
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    dtype = np.dtype(dtype_str)
    shm = shared_memory.SharedMemory(name=shm_name)
    ring = np.ndarray((num_slots, *shape), dtype=dtype, buffer=shm.buf)

    base_real = None
    base_pts = None

    try:
        while not stop.is_set():
            t0 = time.monotonic()
            try:
                item = q.get(timeout=0.5)
            except queue.Empty:
                waited_ms = (time.monotonic() - t0) * 1000.0
                logging.warning(f"Playback stalled: waited {waited_ms:.1f} ms for next frame")
                continue

            if item is SENTINEL:
                break

            _frame_id, pts_ms, slot_id = item

            now = time.monotonic()
            if base_real is None:
                base_real = now
                base_pts = pts_ms

            desired_time = base_real + (pts_ms - base_pts) / 1000.0
            delay = desired_time - time.monotonic()
            if delay > 0:
                time.sleep(delay)

            frame = ring[slot_id].copy()
            timestamp_str = ms_to_hhmmss_ms(pts_ms)
            cv2.putText(frame, timestamp_str, (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)

            cv2.imshow(window_name, frame)
            cv2.waitKey(1)

            free_slots.put(slot_id)

    finally:
        cv2.destroyAllWindows()
        stop.set()
        shm.close()
