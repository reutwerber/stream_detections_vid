import time
import queue

# fix for Windows high-DPI displays
import ctypes

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PER_MONITOR_AWARE
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

import cv2
import numpy as np
import logging
import multiprocessing as mp
from multiprocessing import shared_memory
from multiprocessing.synchronize import Event
from .utils import ms_to_hhmmss_ms
from .worker_reader import SENTINEL

def blur_boxes(frame, boxes):
    h_img, w_img = frame.shape[:2]

    for (x, y, w, h) in boxes:
        # Clamp to image bounds
        x0 = max(0, x)
        y0 = max(0, y)
        x1 = min(w_img, x + w)
        y1 = min(h_img, y + h)

        if x1 <= x0 or y1 <= y0:
            continue

        roi = frame[y0:y1, x0:x1]
        frame[y0:y1, x0:x1] = cv2.GaussianBlur(roi, (31, 31), 0)

    return frame


def player_proc(
    q_in: mp.Queue, # FrameWithDetections
    free_slots: mp.Queue, # int
    stop: Event,
    shm_name: str,
    shape: tuple[int, int, int],
    dtype_str: str,
    num_slots: int) -> None:
    dtype = np.dtype(dtype_str)
    shm = shared_memory.SharedMemory(name=shm_name)
    ring = np.ndarray((num_slots, *shape), dtype=dtype, buffer=shm.buf)

    base_real = None
    base_pts = None

    try:
        while not stop.is_set():
            t0 = time.monotonic()
            try:
                item = q_in.get(timeout=0.5)
            except queue.Empty:
                waited_ms = (time.monotonic() - t0) * 1000.0
                logging.warning(f"Playback stalled: waited {waited_ms:.1f} ms for next frame")
                continue

            if item is SENTINEL:
                stop.set()
                break

            _, pts_ms, slot_id, boxes = item

            now = time.monotonic()
            if base_real is None:
                base_real = now
                base_pts = pts_ms

            desired_time = base_real + (pts_ms - base_pts) / 1000.0
            delay = desired_time - time.monotonic()
            if delay > 0:
                time.sleep(delay)

            # copy for drawing
            frame = ring[slot_id].copy()

            # timestamp
            timestamp_str = ms_to_hhmmss_ms(pts_ms)
            cv2.putText(frame, timestamp_str, (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)

            # draw boxes
            for (x, y, w, h) in boxes:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)

            # blur all detections
            blur_boxes(frame, boxes)

            # stream video frame by frame
            window_name = "blurred video"
            cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
            cv2.imshow(window_name, frame)
            cv2.waitKey(1)

            # release slot back to reader
            free_slots.put(slot_id)

    finally:
        cv2.destroyAllWindows()
        stop.set()
        shm.close()
