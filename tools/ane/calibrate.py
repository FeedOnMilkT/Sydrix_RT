"""Calibrates what prefill hands to the Neural Engine, for one model on this Mac (ADR-015): finds
the graphs with which whole conversations are fastest, builds them, and writes the plan into the
model's schedule. calibrate_products.py does the work and says how.

Usage: scripts/dev ane-calibrate <model-id>[:<quant>] [--memory MIB] [--sizes 256,512]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import calibrate_products
from engine import NoMemory, chip_id
from sdx_file import Sdx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import schedule_file  # noqa: E402
from common import sydrix_home  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("model", help="<model-id>[:<quant>] in the model store")
    parser.add_argument("--memory", type=int, metavar="MIB",
                        help="for all graphs; default: what is free next to the model")  # fmt: skip
    parser.add_argument("--sizes", type=lambda s: [int(n) for n in s.split(",")],
                        default=calibrate_products.SIZES,
                        help="tokens of the chunks to try")  # fmt: skip
    parser.add_argument("--adopt", action="store_true",
                        help="measure nothing: move what was calibrated before a schedule had\n"
                             "room for it (products.json) into the model's schedule")  # fmt: skip
    parser.add_argument("--keep", type=Path, help="write the graphs here instead of installing")
    args = parser.parse_args()

    model_id, _, quant = args.model.partition(":")
    sdx_path = sydrix_home() / "models" / model_id / f"{quant or 'q4_k_m'}.sdx"
    if not sdx_path.exists():
        sys.exit(f"{sdx_path} not found")
    model_id = Sdx(sdx_path).header["model_id"]
    calib_dir = args.keep or sydrix_home() / "calib" / chip_id() / model_id
    calib_dir.mkdir(parents=True, exist_ok=True)
    if args.adopt:
        moved = schedule_file.adopt(calib_dir, sdx_path.stem)
        print("moved into the schedule" if moved else "nothing to move")
        return
    memory = args.memory * 2**20 if args.memory else None
    calibrate_products.calibrate(sdx_path, calib_dir, memory, args.sizes)


if __name__ == "__main__":
    try:
        main()
    except NoMemory as e:
        sys.exit(f"{e}: close other programs and calibrate again")
