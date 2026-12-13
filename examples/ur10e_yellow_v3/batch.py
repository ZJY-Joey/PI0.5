from pathlib import Path
import sys
import time

from render import encode
from render import setup

if __name__ == "__main__":
    Path("movie").mkdir(exist_ok=True)
    m, r = setup()
    try:
        for i in range(int(sys.argv[1]), 1100, int(sys.argv[2])):
            while not Path(f"sim/{i:04}.npz").exists():
                time.sleep(1)
            encode(i, m, r)
            if i % 20 < 3:
                print(i, flush=True)
    finally:
        r.close()
