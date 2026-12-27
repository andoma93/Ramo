"""Pack a trusted local MLX Qwen3-30B-A3B checkpoint without changing precision."""

import argparse
from pathlib import Path
import sys

sdk = Path(__file__).resolve().parents[1] / "sdk"
if (sdk / "ramo").is_dir():
    sys.path.insert(0, str(sdk))

from ramo._packed import prepare_packed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local 4-bit MLX Qwen3-30B-A3B directory")
    parser.add_argument("--output", type=Path, required=True, help="New .ramopack file (about 15.2 GiB)")
    parser.add_argument("--cpu", action="store_true", required=True, help="Allow local CPU processing")
    args = parser.parse_args()
    try:
        size = prepare_packed(**vars(args))
    except FileExistsError:
        parser.error("Choose a new .ramopack file. Existing files are never replaced.")
    except OSError:
        parser.error("Check the local model, available disk space and output directory.")
    except ValueError as error:
        parser.error(str(error))
    print(f"Prepared {size:,} bytes in layer and expert order. Original 4-bit weights preserved.")


if __name__ == "__main__":
    main()
