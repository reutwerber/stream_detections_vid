import sys
import time
import queue
import cv2
import numpy as np
import multiprocessing as mp
from multiprocessing import shared_memory
import logging

SENTINEL = None

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

def ms_to_hhmmss_ms(ms: float) -> str:
    total_ms = int(round(ms))
    hours = total_ms // 3_600_000
    minutes = (total_ms // 60_000) % 60
    seconds = (total_ms // 1_000) % 60
    millis = total_ms % 1_000
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{millis:03d}"


def reader_proc(
    video_path: str,
    q: mp.Queue,
    free_slots: mp.Queue,
    stop: mp.Event,
    shm_name: str,
    shape: tuple[int, int, int],
    dtype_str: str,
):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        stop.set()
        try:
            q.put_nowait(SENTINEL)
        except Exception:
            pass
        raise RuntimeError(f"Failed to open video: {video_path}")

    # Attach to shared memory (single contiguous ring buffer)
    dtype = np.dtype(dtype_str)
    slot_bytes = int(np.prod(shape) * dtype.itemsize)

    shm = shared_memory.SharedMemory(name=shm_name)
    ring = np.ndarray((NUM_SLOTS, *shape), dtype=dtype, buffer=shm.buf)

    frame_id = 0
    try:
        while not stop.is_set():
            ok, frame = cap.read()
            if not ok:
                break

            pts_ms = cap.get(cv2.CAP_PROP_POS_MSEC)

            # Backpressure: wait for a free slot index
            try:
                slot_id = free_slots.get(timeout=0.2)
            except queue.Empty:
                continue

            # Ensure consistent shape/dtype (avoid surprises)
            if frame.shape != shape:
                frame = cv2.resize(frame, (shape[1], shape[0]))
            if frame.dtype != dtype:
                frame = frame.astype(dtype, copy=False)

            # Copy frame into shared memory slot
            ring[slot_id][:] = frame

            # Send only metadata
            q.put((frame_id, pts_ms, slot_id))
            frame_id += 1

    finally:
        cap.release()
        try:
            q.put(SENTINEL)
        except Exception:
            pass
        shm.close()


def player_proc(
    q: mp.Queue,
    free_slots: mp.Queue,
    stop: mp.Event,
    shm_name: str,
    shape: tuple[int, int, int],
    dtype_str: str,
    window_name="Video",
):
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    dtype = np.dtype(dtype_str)

    # Attach to shared memory
    shm = shared_memory.SharedMemory(name=shm_name)
    ring = np.ndarray((NUM_SLOTS, *shape), dtype=dtype, buffer=shm.buf)

    base_real = None
    base_pts = None

    try:
        while not stop.is_set():
            t0 = time.monotonic()
            try:
                item = q.get(timeout=0.5)
            except queue.Empty:
                waited_ms = (time.monotonic() - t0) * 1000.0
                logging.warning(
                    f"Playback stalled: waited {waited_ms:.1f} ms for next frame"
                )
                continue

            if item is SENTINEL:
                break

            frame_id, pts_ms, slot_id = item

            now = time.monotonic()
            if base_real is None:
                base_real = now
                base_pts = pts_ms

            desired_time = base_real + (pts_ms - base_pts) / 1000.0
            now = time.monotonic()
            lateness_ms = (now - desired_time) * 1000.0

            if lateness_ms > 1.0:  # threshold to avoid noise
                logging.warning(
                    f"Late frame: {lateness_ms:.1f} ms late "
                    f"(PTS={ms_to_hhmmss_ms(pts_ms)})"
                )

            delay = desired_time - time.monotonic()
            if delay > 0:
                time.sleep(delay)

            frame = ring[slot_id].copy() # copy to avoid shared memory issues

            timestamp_str = ms_to_hhmmss_ms(pts_ms)
            cv2.putText(
                frame,
                timestamp_str,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow(window_name, frame)
            cv2.waitKey(1)

            # Release slot back to reader
            free_slots.put(slot_id)

    finally:
        cv2.destroyAllWindows()
        stop.set()
        shm.close()


def probe_video_shape_dtype(video_path: str):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    ok, frame0 = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("Could not read first frame from video.")
    return frame0.shape, frame0.dtype


# Global ring size
NUM_SLOTS = 30


def main():
    if len(sys.argv) < 2:
        print("Usage: python src/main.py <path_to_video.mp4>")
        raise SystemExit(2)

    video_path = sys.argv[1]

    shape, dtype = probe_video_shape_dtype(video_path)
    dtype_str = np.dtype(dtype).str  # portable serialization

    ctx = mp.get_context("spawn")
    stop = ctx.Event()

    # Metadata queue: (frame_id, pts_ms, slot_id)
    q = ctx.Queue(maxsize=NUM_SLOTS)

    # Free slots queue for backpressure / ownership
    free_slots = ctx.Queue(maxsize=NUM_SLOTS)
    for i in range(NUM_SLOTS):
        free_slots.put(i)

    # Create ONE shared memory block large enough for NUM_SLOTS frames
    dtype_np = np.dtype(dtype_str)
    nbytes = int(NUM_SLOTS * np.prod(shape) * dtype_np.itemsize)
    shm = shared_memory.SharedMemory(create=True, size=nbytes)

    reader = ctx.Process(
        target=reader_proc,
        args=(video_path, q, free_slots, stop, shm.name, shape, dtype_str),
        daemon=True,
    )
    player = ctx.Process(
        target=player_proc,
        args=(q, free_slots, stop, shm.name, shape, dtype_str),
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

        # Parent must unlink shared memory
        shm.close()
        shm.unlink()


if __name__ == "__main__":
    main()
