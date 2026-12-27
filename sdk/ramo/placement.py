"""One-shot placement of a contiguous Qwen3 stage within an existing grant."""

from dataclasses import dataclass, replace
import math

from ._expert_wire import STAGE_GRANTS, StageLayout
from .client import CHUNK, MAX_GRANT_MIB, MIB, Lease, RamoError, ProtocolError, _count, _integer


@dataclass(frozen=True)
class Placement:
    """A recommendation only. Zero layers means no attachment or upload is advised."""

    layer: int
    layers: int
    remote: bool
    reason: str
    weight_bytes: int
    target_mib: int
    p95_ms: float = 0.0
    mib_per_sec: float = 0.0
    upload_s: float = 0.0
    available_mib: int = 0
    reserve_mib: int = 0
    remaining_s: int | None = 0


def _upload_seconds(size, plan):
    # The probe counts payload in both directions. Each weight frame also
    # requires a synchronous reply. Allow for Python, IPC and worker setup.
    frames = 1 + (size + CHUNK - 1) // CHUNK
    rate = min(128.0, plan.mib_per_sec / 2)
    if rate == 0:
        return math.inf
    return 1.0 + 1.25 * (size / MIB / rate + frames * plan.p95_ms / 1000)


def plan_stage(lease: Lease, *, resident_layers: int, layer=0, max_layers=4, target_mib=0,
               max_rtt_ms=15.0, max_upload_s=180.0, min_runtime_s=30.0) -> Placement:
    """Choose the smallest feasible stage covering a target, or the largest partial fit.

    A zero target aims for 1 GiB of local headroom above the OS reserve.
    Weight bytes are the tensor payload, not a guarantee of net memory savings.
    The latency budget applies to the measured link, excluding model execution.
    This may probe the approved route but never requests or uploads a stage.
    """
    return _plan(lease, False, resident_layers, layer, max_layers, target_mib,
                 max_rtt_ms, max_upload_s, min_runtime_s)


def choose_stage(leases, *, resident_layers: int, layer=0, max_layers=4, target_mib=0,
                 max_rtt_ms=15.0, max_upload_s=180.0, min_runtime_s=30.0) -> tuple[Lease | None, Placement]:
    """Choose one of up to eight approved grants owned by a single client.

    Prefer full coverage, then greater partial coverage, lower p95, lower
    upload estimate and finally input order. The caller retains every lease.
    """
    if (not isinstance(leases, (list, tuple)) or not 1 <= len(leases) <= 8
            or not all(isinstance(item, Lease) for item in leases)
            or any(item._client is not leases[0]._client for item in leases)
            or len({item._key for item in leases}) != len(leases)):
        raise ValueError("Select one to eight distinct leases from a single client.")

    args = (resident_layers, layer, max_layers, target_mib, max_rtt_ms, max_upload_s, min_runtime_s)
    plans = [_plan(item, False, *args) for item in leases]

    def rank(index):
        plan = plans[index]
        deficit = max(0, plan.target_mib * MIB - plan.weight_bytes)
        return deficit, plan.p95_ms, plan.upload_s, index

    # Probing later links consumes time on earlier grants. Recheck a winner
    # against live state without opening another connection. A grant can
    # drop out or lose layers before its turn, so rerank after a reduction.
    for _ in range(len(leases) * len(STAGE_GRANTS) + 1):
        index = min((i for i, p in enumerate(plans) if p.remote), key=rank, default=None)
        if index is None:
            break
        fresh = _plan(leases[index], True, *args)
        previous = plans[index]
        plans[index] = fresh
        if fresh.remote and fresh.layers == previous.layers:
            return leases[index], fresh

    # Never choose arbitrarily if rapidly changing memory prevents a stable fit.
    if any(p.remote for p in plans):
        return None, replace(plans[0], remote=False, layers=0, weight_bytes=0, upload_s=0.0,
                             reason="Local memory changed during selection. Retry when stable.")
    return None, plans[0]


def _plan(lease, reuse, resident_layers, layer, max_layers, target_mib,
          max_rtt_ms, max_upload_s, min_runtime_s):
    if not isinstance(lease, Lease):
        raise ValueError("Provide a Ramo lease.")
    _integer(resident_layers, 1, 48)
    _integer(layer, 0, resident_layers - 1)
    _integer(max_layers, 1, len(STAGE_GRANTS))
    _integer(target_mib, 0, MAX_GRANT_MIB)
    for value in (max_rtt_ms, max_upload_s, min_runtime_s):
        if type(value) not in (int, float) or not 0 <= value < math.inf:
            raise ValueError("Expected finite nonnegative time limits.")
    if not max_rtt_ms or not max_upload_s:
        raise ValueError("Latency and upload limits must be positive.")

    plan = Placement(layer, 0, False, "", 0, target_mib)
    if lease.terms.workload != "stage":
        return replace(plan, reason="An approved decoder stage grant is required.")

    try:
        # Sampling and route setup can take time. Recheck the live grant and
        # memory after the probe, before using either to size the stage.
        for measured in (False, True):
            budget = lease._client.budget
            status = lease.status()
            remaining = _count(status.get("remaining"))
            if status["unlimited"]:
                if not status["trusted"] or remaining:
                    raise ProtocolError("Invalid open-ended grant.")
                remaining = None
            elif remaining > lease.terms.seconds:
                raise ProtocolError("Invalid remaining time.")
            headroom = budget["maximumMiB"]
            goal = target_mib or max(0, 1024 - headroom)
            plan = replace(plan, available_mib=budget["availableMiB"], reserve_mib=budget["reserveMiB"],
                           remaining_s=remaining, target_mib=goal)
            if _count(status.get("used")):
                return replace(plan, reason="The approved stage is already occupied.")
            if not headroom:
                return replace(plan, reason="Local memory has no safe headroom. Pause before running the model.")
            if not goal:
                return replace(plan, reason="Local memory already has at least 1 GiB above the reserve.")
            if remaining is not None and remaining <= min_runtime_s + 1:
                return replace(plan, reason="The grant has too little time left for upload and execution.")
            if not measured:
                route = lease._stage_measurement() if reuse else lease.probe()
                plan = replace(plan, p95_ms=route["p95Ms"], mib_per_sec=route["mibPerSec"])
                if route["samples"] != 21:
                    return replace(plan, reason="Too few latency samples for a reliable p95.")
                if plan.p95_ms > max_rtt_ms:
                    return replace(plan, reason="The selected route exceeds the p95 latency budget.")
            elif status["route"] != route["link"]:
                return replace(plan, reason="The selected route changed during planning.")
    except ProtocolError:
        return replace(plan, reason="The agent returned incomplete or inconsistent measurements.")
    except RamoError:
        return replace(plan, reason="The grant, memory budget or authenticated route is unavailable.")

    limit = "the four-layer protocol limit"
    for count, minimum in enumerate(STAGE_GRANTS, 1):
        if lease.terms.mib < minimum:
            limit = "the approved memory quota"
            break
        if layer + count > resident_layers:
            limit = "the resident layer range"
            break
        if count > max_layers:
            limit = "the selected layer limit"
            break
        size = StageLayout(count).bank_bytes
        estimate = _upload_seconds(size, plan)
        if estimate > max_upload_s:
            limit = "the upload time budget"
            break
        # Remaining seconds round up, so hold one second in reserve.
        if remaining is not None and estimate + min_runtime_s + 1 > remaining:
            limit = "the remaining grant duration"
            break
        plan = replace(plan, layers=count, remote=True, weight_bytes=size, upload_s=estimate)
        if size >= goal * MIB:
            return replace(plan, reason=f"The smallest stage covering {goal} MiB fits the grant and time limits.")

    if plan.remote:
        return replace(plan, reason=f"Partial fit below {goal} MiB, limited by {limit}.")
    return replace(plan, reason=f"Even one layer would exceed {limit}.")
