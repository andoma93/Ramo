"""Compare local GGUF CPU, full GPU, partial GPU and independent jobs with exact IDs."""

import argparse
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from statistics import median

from . import Client, Generation, GenerationPool, LocalModel, MIB, RamoError
from ._llama import _single_file

PROMPT = "The capital of Italy is"
DRM = Path("/sys/class/drm")


def _number(path):
    try:
        text = path.read_text(encoding="ascii").strip()
        if re.fullmatch(r"[0-9]{1,18}", text):
            return int(text)
    except (OSError, UnicodeError):
        pass
    return None


def _device(profile):
    """Only one unambiguous AMD DRM device, or Apple silicon with shared RAM."""
    if sys.platform == profile.get("os") == "darwin" and profile.get("arch") == "arm64":
        return None
    if sys.platform != "linux" or profile.get("os") != "linux":
        raise RamoError("This trial requires Apple silicon or a single Linux AMD GPU.")
    cards = [p for p in DRM.iterdir() if re.fullmatch(r"card[0-9]+", p.name)]
    if len(cards) != 1:
        raise RamoError("Expected exactly one DRM graphics card.")
    device = (cards[0] / "device").resolve(strict=True)
    if any((p / "device").resolve(strict=True) != device for p in DRM.glob("renderD[0-9]*")):
        raise RamoError("Ambiguous DRM render devices.")
    if ((device / "vendor").read_text().strip().lower() != "0x1002"
            or (device / "driver").resolve(strict=True).name != "amdgpu"):
        raise RamoError("Expected the Linux amdgpu driver and an AMD graphics device.")
    return device


def _vram(device):
    total = _number(device / "mem_info_vram_total")
    used = _number(device / "mem_info_vram_used")
    if not total or used is None or used > total or total < MIB:
        raise RamoError("The driver did not report a valid VRAM budget.")
    return total // MIB, (total - used) // MIB


def _thermal_limits():
    """Optional macOS scheduler limits. These are neither watts nor degrees."""
    try:
        report = subprocess.run(["/usr/bin/pmset", "-g", "therm"], timeout=2, check=True,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    limits = {}
    for key in ("CPU_Scheduler_Limit", "CPU_Speed_Limit"):
        match = re.search(rb"(?m)^\s*" + key.encode() + rb"\s*=\s*(\d{1,3})\s*$", report)
        if match and 0 <= int(match[1]) <= 100:
            limits[key] = int(match[1])
    return limits or None


class Samples:
    """Optional read-only GPU telemetry. Keep aggregates, never machine paths."""

    def __init__(self, device):
        self.sensor = None
        self.values = {"temperature_c": [], "power_w": []}
        if device:
            sensors = list((device / "hwmon").glob("hwmon[0-9]*"))
            if len(sensors) == 1:
                self.sensor = sensors[0]

    def read(self):
        if not self.sensor:
            return
        temp = _number(self.sensor / "temp1_input")
        power = _number(self.sensor / "power1_average")
        if power is None:
            power = _number(self.sensor / "power1_input")
        if temp is not None and 0 < temp <= 200000:
            self.values["temperature_c"].append(temp / 1000)
        if power is not None and 0 < power <= 2000000000:
            self.values["power_w"].append(power / 1000000)

    @contextmanager
    def measure(self):
        if not self.sensor:
            yield
            return
        done = threading.Event()

        def sample():
            while not done.wait(0.25):
                self.read()

        self.read()
        thread = threading.Thread(target=sample, daemon=True)
        thread.start()
        try:
            yield
        finally:
            done.set()
            thread.join()
            self.read()

    def report(self):
        return {key: dict(samples=len(v), median=median(v), max=max(v)) if v else None
                for key, v in self.values.items()}


class _HostPressure(RamoError):
    pass


class Headroom:
    """Recheck host and discrete budgets from the owner thread before each job."""

    def __init__(self, client, estimate):
        self.client, self.estimate = client, estimate
        self.profile = client.hardware
        self.device = _device(self.profile)
        self.initial = self.minimum = self.vram_min = self.vram_initial = None
        self.total = self.reserve = None
        if self.device:
            self.total, self.vram_min = _vram(self.device)
            self.vram_initial = self.vram_min
            self.reserve = max(512, self.total // 8)
        self.check(2, load_gpu=True)

    def check(self, copies=0, *, load_gpu=False):
        budget = self.client.budget
        free = budget["maximumMiB"]
        if self.initial is None:
            self.initial = budget
            self.minimum = free
        self.minimum = min(self.minimum, free)
        if free < max(1, copies * self.estimate):
            raise _HostPressure("Insufficient live host memory above the reserve.")
        if self.device:
            if _device(self.profile) != self.device:
                raise RamoError("The GPU changed during the trial.")
            total, available = _vram(self.device)
            self.vram_min = min(self.vram_min, available)
            if total != self.total or available < self.reserve + (self.estimate if load_gpu else 0):
                raise RamoError("Insufficient or changed discrete VRAM above the reserve.")
        return free

    def wait_for_batch(self):
        """A closed accelerator worker's allocations may outlive its process."""
        start = time.monotonic()
        while True:
            try:
                self.check(2, load_gpu=True)
            except _HostPressure:
                remaining = start + 15 - time.monotonic()
                if remaining <= 0:
                    raise
                time.sleep(min(0.5, remaining))
            else:
                return (time.monotonic() - start) * 1000

    def report(self):
        return dict(memory="discrete" if self.device else "unified", initial_host=self.initial,
                    minimum_host_budget_mib=self.minimum, estimate_per_worker_mib=self.estimate,
                    vram_total_mib=self.total, vram_reserve_mib=self.reserve,
                    initial_free_vram_mib=self.vram_initial, minimum_free_vram_mib=self.vram_min)


def _checked(result, limit, reference):
    ids = result.token_ids if isinstance(result, Generation) else None
    if (type(ids) is not tuple or not 1 <= len(ids) <= limit
            or any(type(i) is not int or not 0 <= i < 2**31 for i in ids)
            or (reference is not None and ids != reference)):
        raise RamoError("Missing or different token IDs. No ranking is valid.")
    for value in (result.elapsed_ms, result.ttft_ms):
        if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
            raise RamoError("Missing or invalid timing.")
    return ids


def _model(args, layers):
    return LocalModel("llama", args.model, cpu=True, gpu=bool(layers), gpu_layers=layers,
                      context=args.context, threads=args.threads, timeout=args.timeout)


def _confirm(model, expected):
    count = model.offloaded_layers
    if type(count) is not int or count < 0 or count > 65536 or (
            count != expected if expected >= 0 else not count):
        raise RamoError("The runtime did not confirm the requested offload count.")
    return count


def _single(args, room, layers, reference):
    room.check(1, load_gpu=bool(layers))
    samples = Samples(room.device)
    with _model(args, layers) as model:
        actual = _confirm(model, layers)
        if layers == -1 and actual <= args.partial_layers:
            raise RamoError("Choose a partial layer count below the model's full offload count.")
        room.check()
        warm = model.generate(PROMPT, max_tokens=args.max_tokens)
        reference = _checked(warm, args.max_tokens, reference)
        trials = []
        with samples.measure():
            for _ in range(args.repetitions):
                room.check()
                result = model.generate(PROMPT, max_tokens=args.max_tokens)
                _checked(result, args.max_tokens, reference)
                trials.append(dict(elapsed_ms=result.elapsed_ms, ttft_ms=result.ttft_ms,
                                   decode_tps=result.decode_tps, tps=1000 * len(reference) / result.elapsed_ms))
            room.check()
        return reference, dict(offloaded_layers=actual, load_ms=model.load_ms, samples=trials,
                               telemetry=samples.report(), median_tps=median(s["tps"] for s in trials))


class _Verified:
    def __init__(self, model, reference):
        self.model, self.reference = model, reference

    def generate(self, prompt, *, max_tokens):
        result = self.model.generate(prompt, max_tokens=max_tokens)
        _checked(result, max_tokens, self.reference)
        return result


def _batch(args, room, full_count, reference):
    @contextmanager
    def worker(layers):
        with _model(args, layers) as model:
            _confirm(model, full_count if layers else 0)
            yield _Verified(model, reference)

    # Open the GPU worker first, immediately after checking its full footprint.
    wait_ms = room.wait_for_batch()
    factories = {"full": lambda: worker(-1), "cpu": lambda: worker(0)}
    samples = Samples(room.device)
    with GenerationPool(factories, required_mib=dict.fromkeys(factories, room.estimate),
                        budget=room.check) as pool:
        calibration = pool.calibrate(PROMPT, max_tokens=args.max_tokens, repetitions=args.repetitions)
        with samples.measure():
            result = pool.compare([PROMPT] * args.jobs, max_tokens=args.max_tokens, repetitions=args.repetitions)
            room.check()
    mixed = sum(1 for entry in result["allocations"] if all(entry["jobs"].values()))
    return dict(calibration_ms=calibration, headroom_wait_ms=wait_ms, mixed_batches=mixed,
                telemetry=samples.report(), **result)


def run(args):
    if args.cpu is not True or args.gpu is not True:
        raise ValueError("Explicit CPU and GPU consent is required.")
    for value, high, low in ((args.repetitions, 10, 3), (args.jobs, 16, 2), (args.partial_layers, 65535, 1),
                             (args.max_tokens, 128, 1), (args.context, 2048, 32), (args.timeout, 600, 1),
                             (args.threads, min(256, os.cpu_count() or 1), 1)):
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"Trial value must be an integer from {low} to {high}.")
    if args.max_tokens >= args.context:
        raise ValueError("Leave context space for the prompt.")
    args.model = _single_file(Path(args.model).expanduser())
    estimate = (args.model.stat().st_size + MIB - 1) // MIB + 512
    with Client(args.agent) as client:
        room = Headroom(client, estimate)
        limits_before = _thermal_limits() if not room.device else None
        singles = {}
        reference = None
        for label, layers in (("cpu", 0), ("full", -1), ("partial", args.partial_layers)):
            reference, singles[label] = _single(args, room, layers, reference)
        batch = _batch(args, room, singles["full"]["offloaded_layers"], reference)
        limits_after = _thermal_limits() if not room.device else None
        return dict(prompt=PROMPT, token_ids=reference, identical_ids=True, jobs=args.jobs,
                    max_tokens=args.max_tokens, context=args.context, threads_per_worker=args.threads,
                    repetitions=args.repetitions, host=room.profile, resources=room.report(),
                    macos_limits_before=limits_before, macos_limits_after=limits_after,
                    individual=singles, independent=batch,
                    ranking=sorted(singles, key=lambda mode: -singles[mode]["median_tps"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model", required=True, help="Trusted local single GGUF")
    parser.add_argument("--agent", help="Matching local ramo-agent executable")
    parser.add_argument("--cpu", action="store_true", required=True, help="Allow local CPU inference")
    parser.add_argument("--gpu", action="store_true", required=True, help="Allow local GPU inference")
    parser.add_argument("--partial-layers", type=int, default=8, help="GPU layers for the partial run (default 8)")
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--max-tokens", type=int, default=8, help="1–128 generated tokens")
    parser.add_argument("--context", type=int, default=512, help="32–2048 tokens")
    parser.add_argument("--timeout", type=int, default=180, help="1–600 seconds per load or generation")
    parser.add_argument("--jobs", type=int, default=4, help="2–16 independent jobs per batch")
    parser.add_argument("--repetitions", type=int, default=3, help="3–10 measured runs per mode")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(run(args), allow_nan=False))
        return 0
    except (ValueError, RamoError, OSError) as exc:
        error = str(exc) if isinstance(exc, (ValueError, RamoError)) else "Cannot read the local checkpoint or GPU data."
        print(json.dumps(dict(error=error, ranking=None)))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
