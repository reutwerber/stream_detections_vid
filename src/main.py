import sys
import logging
from .pipeline import run

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(processName)s | %(levelname)s | %(message)s",
)

def main():
    if len(sys.argv) < 2:
        print("Usage: python -m src.main <path_to_video.mp4>")
        raise SystemExit(2)

    run(sys.argv[1], num_slots=60)

if __name__ == "__main__":
    main()
