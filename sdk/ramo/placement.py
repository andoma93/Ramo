"""One-shot placement checks for Qwen3 within an existing grant."""

from dataclasses import dataclass, replace
import math

from ._expert_wire import STAGE_GRANTS, StageLayout
from .client import CHUNK, MAX_GRANT_MIB, MIB, Lease, RamoError, ProtocolError, _count, _integer


@dataclass(frozen=True)
class IndependentPlacement:
    """Full resident Qwen3-30B-A3B replica, with one active sequence."""

    context: int
    weight_bytes: int
    kv_bytes: int
    workspace_bytes: int | None
    cache_bytes: int
    required_mib: int
    grant_mib: int
    free_grant_mib: int | None
    provider_total_mib: int | None
    provider_budget_mib: int | None
    capacity_ok: bool
    blockers: tuple[str, ...]
    reason: str
    # No current grant authorizes standalone Qwen3 generation.
    supported: bool = False
    remote: bool = False


def plan_independent(lease: Lease, *, context=2048, workspace_bytes=None, cache_bytes=0,
                     provider_budget_mib=None) -> IndependentPlacement:
    """Check capacity without requesting a grant, attaching a helper or sending data.

    The fixed layout uses affine 4-bit weights (group size 64) and BF16 KV.
    Supply measured peak workspace and additional cache bytes, excluding the
    weights and KV already counted. Without workspace, required_mib is a floor.
    provider_budget_mib is sustainable headroom after the provider's reserve
    measured for this grant. Neither the rounded profile nor the requester's
    budget is a substitute. Even a capacity fit grants no execution rights.
    """
    if not isinstance(lease, Lease):
        raise ValueError("Provide a Ramo lease.")
    _integer(context, 32, 8192)
    if workspace_bytes is not None and (type(workspace_bytes) is not int or workspace_bytes <= 0):
        raise ValueError("Provide a positive measured workspace size in bytes.")
    if type(cache_bytes) is not int or cache_bytes < 0:
        raise ValueError("Provide nonnegative additional cache bytes.")
    if provider_budget_mib is not None:
        _integer(provider_budget_mib, 0, MAX_GRANT_MIB)

    # Untied embedding and output tables each have one BF16 scale and bias
    # per group of 64 values. The last norm is a single BF16 vector.
    layers, width = 48, StageLayout.width
    table = 151_936 * (width // 2 + width // 64 * 4)
    weights = layers * StageLayout(1).bank_bytes + 2 * table + width * 2
    # The pinned MLX LM cache grows in 256-token increments. Each layer
    # stores keys and values for four heads of 128 BF16 elements each.
    slots = (context + 255) // 256 * 256
    kv = layers * slots * 2 * 4 * 128 * 2
    required = (weights + kv + (workspace_bytes or 0) + cache_bytes + MIB - 1) // MIB
    grant = lease.terms.mib
    blockers = []
    total = free = None
    try:
        reported = lease.hardware.get("totalMiB")
        status = lease.status()
        used = _count(status.get("used"))
        seconds = _count(status.get("remaining"))
        if (used > grant * MIB or seconds > lease.terms.seconds
                or status["unlimited"] and (not status["trusted"] or seconds)
                or reported is not None and (reported % 1024 or reported > 1 << 30)):
            raise ProtocolError("Invalid grant or provider profile.")
        if not status["unlimited"] and not seconds:
            blockers.append("The approved session has expired.")
        else:
            total = reported or None
            free = (grant * MIB - used) // MIB
            if free < required:
                blockers.append(f"The replica needs at least {required} MiB. "
                                f"The grant has {free} MiB free of {grant} MiB.")
            if used:
                blockers.append("The grant is already occupied.")
    except (ProtocolError, KeyError):
        blockers.append("The agent returned inconsistent grant or provider measurements.")
    except RamoError:
        blockers.append("The approved session is unavailable.")

    # Provider profiles round down to whole GiB.
    if provider_budget_mib is None:
        blockers.append("The provider's sustainable memory budget is unknown.")
    elif total and provider_budget_mib >= total + 1024:
        blockers.append("The measured budget exceeds the provider's rounded hardware profile.")
    elif provider_budget_mib < required:
        blockers.append(f"The provider budget of {provider_budget_mib} MiB is below the {required} MiB minimum.")
    if workspace_bytes is None:
        blockers.append("Peak workspace has not been measured.")
    capacity_ok = not blockers
    blockers.append("Current grants do not support standalone Qwen3 generation.")
    return IndependentPlacement(context, weights, kv, workspace_bytes, cache_bytes, required,
                                grant, free, total, provider_budget_mib, capacity_ok, tuple(blockers),
                                "Keep independent requests local. " + blockers[0])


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
