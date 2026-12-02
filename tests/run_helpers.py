"""Shared setup for the harness tests: a small real dataset built with the real pipeline."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG = """root_seed: 5
max_attempts: 50
experiments:
  mix:
    vary: { T: [2, 6] }
    fixed: { E: 3, places: 4, D: 2, V: 2, N: 2 }
    stories_per_cell: 6
  plain:
    vary: { T: [4] }
    fixed: { E: 3, places: 4, D: 0, V: 0, N: 0 }
    stories_per_cell: 6
  easy:
    vary: { T: [2] }
    fixed: { E: 3, places: 4, D: 0, V: 0, N: 0 }
    stories_per_cell: 6
"""


def build_dataset(tmp: Path) -> Path:
    cfg = tmp / "mini.yaml"
    cfg.write_text(CONFIG)
    out = tmp / "data"
    subprocess.run([sys.executable, "-m", "dwsbench.build", str(cfg), str(out)], cwd=ROOT, check=True,
                   capture_output=True)
    return out / "dataset.jsonl"
