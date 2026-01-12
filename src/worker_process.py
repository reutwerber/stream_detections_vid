import queue
import cv2
import numpy as np
import imutils
import multiprocessing as mp
from multiprocessing import shared_memory
from multiprocessing.synchronize import Event
from .worker_reader import SENTINEL

def process_proc(
    q_in: mp.Queue, # FrameMeta
    q_out: mp.Queue, # FrameWithDetections
    stop: Event,
    shm_name: str,
    shape: tuple[int, int, int],
    dtype_str: str,
    num_slots: int,
    min_area: int = 500,
) -> None:
    """
    Motion-based detection using frame differencing.
    Emits bounding boxes (x, y, w, h) for moving objects.
    """
    dtype = np.dtype(dtype_str)

    shm = shared_memory.SharedMemory(name=shm_name)
    ring = np.ndarray((num_slots, *shape), dtype=dtype, buffer=shm.buf)

    prev_gray = None

    try:
        while not stop.is_set():
            try:
                item = q_in.get(timeout=0.5)
            except queue.Empty:
                continue

            # propagate end-of-stream
            if item is SENTINEL:
                q_out.put(SENTINEL)
                break

            frame_id, pts_ms, slot_id = item

            frame = ring[slot_id] # Read frame directly from shared memory
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            if prev_gray is None:
                prev_gray = gray.copy()
                boxes = []
            else:
                diff = cv2.absdiff(gray, prev_gray)
                thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)[1]
                thresh = cv2.dilate(thresh, None, iterations=2)

                cnts = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cnts = imutils.grab_contours(cnts)

                boxes = []
                for c in cnts:
                    area = cv2.contourArea(c)
                    if area < min_area:
                        continue
                    x, y, w, h = cv2.boundingRect(c)
                    boxes.append((x, y, w, h))

                prev_gray = gray.copy()

            # Send metadata + detections
            q_out.put((frame_id, pts_ms, slot_id, boxes))

    finally:
        shm.close()
        stop.set()
