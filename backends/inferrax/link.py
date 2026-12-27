"""Link the prototype and its tests against a local, locked Inferrax build."""

import json
from pathlib import Path
import subprocess
import sys


def main(out):
    libs = {"inferrax", "serde", "serde_json", "safetensors"}
    paths = {}
    search = set()
    with (out / "artifacts.jsonl").open(encoding="utf-8") as messages:
        for message in messages:
            record = json.loads(message)
            if record["reason"] == "build-script-executed":
                search.add(record["out_dir"])
            if record["reason"] != "compiler-artifact":
                continue
            name = record["target"]["name"]
            for filename in record["filenames"]:
                path = Path(filename)
                if path.suffix in (".rlib", ".rmeta", ".dylib"):
                    search.add(str(path.parent))
                if name in libs and path.suffix == ".rlib" and paths.setdefault(name, filename) != filename:
                    raise SystemExit("Ambiguous dependency artifacts. Use a fresh build directory.")
    if set(paths) != libs:
        raise SystemExit("Missing a required locked dependency.")
    args = ["rustc", "--edition=2024", "-O", str(Path(__file__).with_name("main.rs"))]
    for folder in sorted(search):
        args.extend(["-L", folder])
    for name in sorted(libs):
        args.extend(["--extern", f"{name}={paths[name]}"])
    tests = out / "ramo-inferrax-tests"
    subprocess.run([*args, "--test", "-o", tests], check=True)
    subprocess.run([tests], check=True)
    subprocess.run([*args, "-o", out / "ramo-inferrax"], check=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
