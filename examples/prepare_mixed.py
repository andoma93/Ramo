"""Prepare a local lower-precision cold-expert file for Ramo's MLX experiment."""

import argparse
from pathlib import Path
import sys

sdk = Path(__file__).resolve().parents[1] / "sdk"
if (sdk / "ramo").is_dir():
    sys.path.insert(0, str(sdk))

from ramo._mixed import prepare_mixed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local 4-bit MLX Qwen3-30B-A3B directory")
    parser.add_argument("--calibration", type=Path, required=True, help="JSON frequencies, 48 rows by 128 experts")
    parser.add_argument("--output", type=Path, required=True, help="New sidecar file in an existing directory")
    parser.add_argument("--bits", type=int, choices=(2, 3), default=3, help="Cold expert precision (default 3)")
    parser.add_argument("--hot", type=int, default=32, help="Original 4-bit experts per layer (1–127, default 32)")
    parser.add_argument("--cpu", action="store_true", required=True, help="Allow local CPU processing")
    parser.add_argument("--gpu", action="store_true", required=True, help="Allow local GPU processing")
    args = parser.parse_args()
    try:
        size = prepare_mixed(**vars(args))
    except ImportError:
        parser.error("Install the optional MLX backend before converting weights.")
    except OSError:
        parser.error("Check the local model, calibration, free disk space and new output location.")
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(f"Prepared {size:,} bytes with {args.hot} hot experts per layer and {args.bits}-bit cold experts.")


if __name__ == "__main__":
    main()
