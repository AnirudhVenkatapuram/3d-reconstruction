#!/usr/bin/env python3
"""Rebuild published numerical tables in a temporary directory and verify equality."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
TABLES = ("paired_summary.csv", "per_target_deltas.csv", "absolute_scores.csv", "dreamsim_full_support.csv")


def main():
    with tempfile.TemporaryDirectory(prefix="paper1-reproduction-") as tmp:
        evidence = Path(tmp) / "evidence"
        shutil.copytree(ROOT / "evidence", evidence)
        subprocess.run([sys.executable, str(evidence / "summarize.py")], check=True)
        for file in TABLES:
            if (evidence / file).read_bytes() != (ROOT / "evidence" / file).read_bytes():
                raise SystemExit(f"Regenerated table differs: {file}")
        supplementary = subprocess.check_output([sys.executable, str(evidence / "render_supplement_tables.py")])
        if supplementary != (ROOT / "paper/supplement_tables.md").read_bytes():
            raise SystemExit("Regenerated supplement table source differs")
    subprocess.run([sys.executable, str(ROOT / "reproduction/run.py"), "verify"], check=True)
    print("Verified numerical tables and supplement source against the published files.")


if __name__ == "__main__":
    main()
