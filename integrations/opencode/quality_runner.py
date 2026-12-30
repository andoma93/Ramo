"""Run one anonymous candidate per disposable Linux container, never on the host."""

import json
import re
import subprocess
import threading

DEFAULT_IMAGE = "python:3.13-slim"
MAX_BYTES = 16384

# Only this constant goes on the command line. Send the candidate and inputs
# through stdin. Keep AST parsing, compilation and execution inside Docker.
_WORKER = r'''
import ast, builtins, json, os, sys

status = dict(line.split(":", 1) for line in open("/proc/self/status") if ":" in line)
if (os.getuid() != 65534 or int(status["Seccomp"]) != 2 or
        int(status["NoNewPrivs"]) != 1 or int(status["CapEff"], 16) != 0):
    sys.exit(2)
print("ready", flush=True)

allowed = """
    abs all any bool dict enumerate filter float int isinstance len list map
    max min next iter range reversed round set sorted str sum tuple zip
""".split()
methods = set("""
    add append clear copy count discard endswith extend get index insert
    items join keys lower pop popitem remove replace reverse setdefault
    sort split startswith strip update upper values
""".split())


def plain(value, depth=0):
    if depth > 4:
        return False
    if type(value) is list:
        return len(value) <= 64 and all(plain(x, depth+1) for x in value)
    if type(value) is dict:
        return len(value) <= 64 and all(type(k) is str and len(k) < 128 and
            plain(v, depth+1) for k, v in value.items())
    return value is None or (type(value) is int and value.bit_length() <= 64) or (
        type(value) is str and len(value) < 128)


def grade(source, name, inputs):
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return "syntax"
    if (len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef)
            or tree.body[0].name != name or tree.body[0].decorator_list):
        return "signature"
    # Enforce the requested narrow language as well as process isolation.
    for i, node in enumerate(ast.walk(tree)):
        if (i > 1200 or isinstance(node, (ast.Import, ast.ImportFrom, ast.ClassDef,
                ast.Global, ast.Nonlocal, ast.With, ast.AsyncFunctionDef))
                or isinstance(node, ast.Name) and node.id != "_" and node.id.startswith("_")
                or isinstance(node, ast.Attribute) and node.attr not in methods):
            return "unsupported"
    namespace = {"__builtins__": {k: getattr(builtins, k) for k in allowed}}
    exec(compile(tree, "<answer>", "exec"), namespace)
    results = []
    for args in inputs:
        value = namespace[name](*args)
        if not plain(value):
            return "return_type"
        results.append(value)
    return [bool((ast.get_docstring(tree.body[0]) or "").strip()), results]


try:
    result = grade(**json.load(sys.stdin))
    output = json.dumps(result, allow_nan=False)
    print(output if len(output) <= 16000 else '"result_too_large"')
except BaseException:
    print('"runtime"')
'''


def _control(*args):
    try:
        return subprocess.run(["docker", *args], check=True, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, text=True, timeout=15).stdout.strip()
    except (subprocess.SubprocessError, OSError) as exc:
        raise ValueError("Check Docker, the local image and the container limits.") from exc


def resolve_image(image):
    if not isinstance(image, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9./_:@-]{0,255}", image):
        raise ValueError("Choose one locally available Docker image.")
    # Reject images that implicitly attach volumes.
    info = _control("image", "inspect", "--format",
                    '{{.Id}} {{.Os}} {{.Architecture}} {{json (index .Config "Volumes")}}', image)
    match = re.fullmatch(r"(sha256:[a-f0-9]{64}) linux (amd64|arm64) (?:null|\{\})", info)
    if not match:
        raise ValueError("Use a local Linux Python image with no declared volumes.")
    return match[1], match[2]


def _create(image):
    digest, architecture = resolve_image(image)
    cid = _control("create", "--pull=never", "--platform=linux/" + architecture, "--network=none",
                   "--ipc=none", "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
                   "--user=65534:65534", "--pids-limit=8", "--cpus=1", "--memory=128m",
                   "--memory-swap=128m", "--ulimit=cpu=2:2", "--ulimit=nofile=32:32",
                   "--ulimit=fsize=0:0", "--log-driver=none", "--workdir=/", "--no-healthcheck",
                   "--entrypoint=python3", "-i", digest, "-ISB", "-c", _WORKER)
    if not re.fullmatch("[0-9a-f]{64}", cid):
        raise ValueError("Docker did not create an isolated evaluator.")
    return cid


def _exchange(cid, payload):
    # Bound even the Docker client's output and wall time. A timeout,
    # interruption or oversize reply must also stop the underlying container.
    with subprocess.Popen(["docker", "start", "-ai", cid], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as process:
        timer = threading.Timer(15, process.kill)
        timer.start()
        try:
            process.stdin.write(payload)
            process.stdin.close()
            data = process.stdout.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                return "result_too_large"
            if not data.startswith(b"ready\n"):
                raise ValueError("Container did not confirm isolated execution.")
            if process.wait():
                return "resource_limit"
            return json.loads(data[6:])
        finally:
            timer.cancel()
            if process.poll() is None:
                process.kill()


def check(image, name, cases, source):
    """Compare only bounded plain data to expectations kept outside the container."""
    payload = json.dumps(dict(name=name, inputs=[args for args, _ in cases], source=source)).encode()
    if len(payload) > MAX_BYTES:
        return "answer_too_large", False, 0
    cid = _create(image)
    try:
        result = _exchange(cid, payload)
    finally:
        _control("rm", "--force", cid)
    if isinstance(result, str) and result in (
            "syntax", "signature", "unsupported", "runtime", "resource_limit",
            "return_type", "result_too_large"):
        return result, False, 0
    if (not isinstance(result, list) or len(result) != 2 or type(result[0]) is not bool
            or not isinstance(result[1], list) or len(result[1]) != len(cases)):
        raise ValueError("Invalid evaluator result.")
    passed = sum(out == expected for out, (_, expected) in zip(result[1], cases))
    return "pass" if passed == len(cases) else "incorrect", result[0], passed
