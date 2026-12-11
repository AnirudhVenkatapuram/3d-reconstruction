"""Sleep in a local CPU-only test process until its parent is terminated."""
import json
import os
from pathlib import Path
import sys
import time

path = Path(sys.argv[1])
with path.open('x') as f:
    json.dump({'pid': os.getpid(), 'ppid': os.getppid(), 'pgrp': os.getpgrp(),
               'cgroup': Path('/proc/self/cgroup').read_text()}, f)
    f.flush(); os.fsync(f.fileno())
time.sleep(60)
