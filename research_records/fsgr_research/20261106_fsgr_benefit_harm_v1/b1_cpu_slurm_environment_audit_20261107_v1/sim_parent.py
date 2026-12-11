"""Own-process termination simulation; never calls scancel or submits jobs."""
from pathlib import Path
import sys
import time
import watchdog

root = Path(__file__).resolve().parent
out = Path(sys.argv[1]).resolve(strict=True)
child = root / 'sim_child.py'
watchdog.run(executable=sys.executable, executable_sha256=watchdog.sha(sys.executable),
             script=str(child), script_sha256=watchdog.sha(child), args=[str(out / 'child.json')],
             work_dir=str(root), receipt_dir=str(out), deadline_monotonic=time.monotonic() + 30,
             terminate_grace_seconds=2)
