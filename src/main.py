import sys
import time
import queue
import cv2
import multiprocessing as mp

SENTINEL = None

def reader_proc(video_path: str, q: mp.Queue, stop: mp.Event):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        stop.set()
        # If we can't open, ensure consumer unblocks
        try:
            q.put_nowait(SENTINEL)
        except Exception:
            pass
        raise RuntimeError(f"Failed to open video: {video_path}")

    frame_id = 0
    try:
        while not stop.is_set():
            ok, frame = cap.read()
            if not ok:
                break

            pts_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            q.put((frame_id, pts_ms, frame)) #TODO - change to shared memory
            frame_id += 1
    finally:
        cap.release()
        # Always try to signal end
        try:
            q.put(SENTINEL)
        except Exception:
            pass


def ms_to_hhmmss_ms(ms: float) -> str:
    total_ms = int(round(ms))
    hours = total_ms // 3_600_000
    minutes = (total_ms // 60_000) % 60
    seconds = (total_ms // 1_000) % 60
    millis = total_ms % 1_000
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{millis:03d}"


def player_proc(q: mp.Queue, stop: mp.Event, window_name="Video"):
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    base_real = None
    base_pts = None

    try:
        while not stop.is_set():
            try:
                item = q.get(timeout=0.5) # never block forever
            except queue.Empty:
                continue

            if item is SENTINEL:
                break

            frame_id, pts_ms, frame = item

            # Initialize timing alignment on first frame
            now = time.monotonic()
            if base_real is None:
                base_real = now
                base_pts = pts_ms

            desired = base_real + (pts_ms - base_pts) / 1000.0

            # Wait until the correct presentation time
            delay = desired - time.monotonic()
            if delay > 0:
                time.sleep(delay)

            # (Optional) overlay timestamp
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

            # Recalculate actual display time to avoid drift
            desired_time = base_real + (pts_ms - base_pts) / 1000.0
            delay = desired_time - time.monotonic()
            if delay > 0:
                time.sleep(delay)

            cv2.imshow(window_name, frame)
            cv2.waitKey(1) # Max wait between frames is 1 ms

    finally:
        cv2.destroyAllWindows()
        stop.set()


def main():
    if len(sys.argv) < 2:
        print("Usage: python src/main.py <path_to_video.mp4>")
        raise SystemExit(2)

    video_path = sys.argv[1]

    ctx = mp.get_context("spawn") # Windows-safe
    stop = ctx.Event()
    q = ctx.Queue(maxsize=30)

    reader = ctx.Process(target=reader_proc, args=(video_path, q, stop), daemon=True)
    player = ctx.Process(target=player_proc, args=(q, stop), daemon=False)

    reader.start()
    player.start()

    # Supervisor: if one dies, stop the other
    try:
        while True:
            if not player.is_alive():
                stop.set()
                break
            if not reader.is_alive():
                # Reader ended or crashed; ensure player unblocks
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


if __name__ == "__main__":
    main()
