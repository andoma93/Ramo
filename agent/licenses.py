"""Bundle Go and dependency notices without recording build-machine paths."""
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent


def go(*args):
    return subprocess.check_output(["go", *args], cwd=HERE, text=True, encoding="utf-8").strip()


def main():
    modules = json.loads(go("mod", "edit", "-json"))["Require"]
    parts = [go("version"), (Path(go("env", "GOROOT")) / "LICENSE").read_text(encoding="utf-8")]
    for module in modules:
        name = module["Path"]
        path = Path(go("list", "-m", "-f", "{{.Dir}}", name))
        parts.extend([f"{name} {module['Version']}", (path / "LICENSE").read_text(encoding="utf-8")])
        if (path / "NOTICE").is_file():
            parts.append((path / "NOTICE").read_text(encoding="utf-8"))
    output = HERE.parent / "dist" / "THIRD_PARTY.txt"
    output.parent.mkdir(exist_ok=True)
    output.write_text("\n\n".join(parts), encoding="utf-8")


if __name__ == "__main__":
    main()
