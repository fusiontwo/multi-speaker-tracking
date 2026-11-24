"""Wait for both a GPU slot and host-memory slot without reserving either while idle."""
import fcntl
import os
from pathlib import Path
import sys


def main():
    runtime = Path(os.environ["XDG_RUNTIME_DIR"])
    with (runtime/"msbaseline-gpu.lock").open("a") as gpu, (runtime/"msbaseline-heavy-cpu.lock").open("a") as cpu:
        first, second = gpu, cpu
        while True:
            fcntl.flock(first, fcntl.LOCK_EX)
            try:
                fcntl.flock(second, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                fcntl.flock(first, fcntl.LOCK_UN)
                first, second = second, first
                continue
            # The resource monitor holds both until its child exits.
            for stream in (first, second):
                os.set_inheritable(stream.fileno(), True)
            os.execvp(sys.argv[1], sys.argv[1:])


if __name__ == "__main__":
    main()
