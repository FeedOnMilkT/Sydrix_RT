"""Runs sydrix_kernel_profile on an installed model as `sydrix` would: with what its card says.

Usage: scripts/dev profile-ops ~/.sydrix/models/qwen3.5-4b/q4_k_m.sdx [options of the profiler]
"""

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # tools/bench

from common import engine_command  # noqa: E402
from tune_gpu import PROFILER  # noqa: E402

if __name__ == "__main__":
    models = [a for a in sys.argv[1:] if a.endswith(".sdx")]
    if len(models) != 1:
        raise SystemExit(__doc__)
    options = [a for a in sys.argv[1:] if a != models[0]]
    raise SystemExit(subprocess.run(engine_command(PROFILER, Path(models[0]), *options)).returncode)
