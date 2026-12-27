"""Opt-in same-host MLX and peer expert test for TestTrainedExpertStorage."""

import json
import os
import sys
from contextlib import redirect_stdout
from dataclasses import asdict, replace
from importlib.metadata import distribution
from pathlib import Path

import ramo
from ramo import Client, LocalModel, Terms


def stage_range():
    start = int(os.environ.get("RAMO_TEST_STAGE_START") or 0)
    count = int(os.environ.get("RAMO_TEST_STAGE_LAYERS") or 2)
    resident = int(os.environ.get("RAMO_TEST_RESIDENT_LAYERS") or 24)
    if not 1 <= count <= 4 or start < 0 or start + count > min(resident, 48):
        raise ValueError("Select one to four resident decoder layers.")
    return start, count


def request_lease(client, link, channel, plan):
    # Both expected pins are exchanged only with the parent test. Discovery
    # supplies an address, never authority to send any part of the model.
    own_pin = client.fingerprint
    print(own_pin, file=channel, flush=True)
    name, expected_pin = json.loads(input())
    assert own_pin != expected_pin
    client.select([link], browse=True)
    for _ in range(16):
        found = [peer for peer in client.discover(seconds=1) if peer.name == name]
        if found:
            break
    target, = found
    assert target.links == (link,)
    verified = False

    def verify(local, remote):
        nonlocal verified
        if verified or local != own_pin or remote != expected_pin:
            return False
        verified = True
        return True

    terms = (Terms(384, 600, workload="qwen", model=True, cpu=True, gpu=True)
             if plan in ("remote", "paired") else Terms(384, 600, workload="blocks"))
    if plan == "stage":
        from ramo.expert_trial import _terms
        terms = _terms(stage_range()[1])
    if os.environ.get("RAMO_TEST_TRUSTED") == "1":
        terms = replace(terms, seconds=2, unlimited=True)
    lease = client.request(target, terms, verify=verify, link=link)
    assert verified and lease.fingerprint == expected_pin and lease.terms == terms
    assert lease.trusted == terms.unlimited and lease.status()["unlimited"] == terms.unlimited
    assert client.refresh() == (lease,) and lease.status()["used"] == 0
    return lease


def measure(model, prompt, expected=None):
    timings = []
    for trial in range(11):
        result = model.generate(prompt, max_tokens=8)
        if expected is None:
            expected = result.token_ids
        assert 2 <= len(expected) <= 8 and result.token_ids == expected
        if trial:
            timings.append(timing(result))
    return expected, timings


def timing(result):
    # Optional SDK fields must be measured here. JSON null would silently
    # become zero when decoded into a concrete number by the parent.
    assert result.ttft_ms is not None and result.decode_tps is not None
    assert result.peak_bytes is not None
    return dict(ttft_ms=result.ttft_ms, decode_tps=result.decode_tps,
                elapsed_ms=result.elapsed_ms, peak_bytes=result.peak_bytes)


def attach(model, lease, plan, placement=None):
    if plan == "stage":
        start, count = stage_range() if placement is None else (placement.layer, placement.layers)
        return model.remote_stage(lease, layer=start, layers=count, share_weights=True,
                                  share_activations=True, compare=True)
    if plan in ("remote", "paired"):
        return model.remote_experts(lease, layer=0, share_weights=True, share_activations=True,
                                    compare=plan == "paired")
    return model.experts(lease, layer=0, share_weights=True,
                         cache_mib=64 if plan in ("cache", "prefetch") else 0,
                         prefetch=2 if plan == "prefetch" else 0)


def counters(storage, plan):
    if plan in ("remote", "paired", "stage"):
        return dict(sent_bytes=storage.sent_bytes, received_bytes=storage.received_bytes,
                    calls=storage.calls, compute_ms=storage.compute_ms)
    return dict(bytes_read=storage.bytes_read, read_ms=storage.read_ms, stats=storage.stats())


def check_runtime(model, storage, lease, placement, prompt):
    """Keep the live model on its owner thread while a loopback client drives it."""
    from concurrent.futures import ThreadPoolExecutor
    from http.client import HTTPConnection
    import secrets
    from ramo.server import Runtime

    key = secrets.token_urlsafe(32)
    headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
    with Runtime(0, model, key, qwen=True, plan=placement, lease=lease) as server:
        def request(stream):
            conn = HTTPConnection("127.0.0.1", server.server_port, timeout=90)
            try:
                body = dict(model="ramo", messages=[dict(role="user", content=prompt)],
                            max_tokens=8, stream=stream)
                conn.request("POST", "/v1/chat/completions", json.dumps(body), headers)
                response = conn.getresponse()
                assert response.status == 200
                raw = response.read()
                if not stream:
                    return json.loads(raw)["choices"][0]["message"]["content"]
                frames = raw.strip().split(b"\n\n")
                assert frames[-1] == b"data: [DONE]"
                return "".join(json.loads(line[6:])["choices"][0]["delta"].get("content", "")
                               for line in frames[:-1])
            finally:
                conn.close()

        with ThreadPoolExecutor(max_workers=1) as pool:
            results = []
            for stream in (False, True):
                before = storage.calls
                job = pool.submit(request, stream)
                server.timeout = 10
                server.handle_request()
                results.append(job.result())
                assert storage.calls > before and not server.failed
            assert results[0] and results[0] == results[1] and server.requests_served == 2


def main(channel):
    wheel = distribution("ramo-sdk")
    if (not __debug__ or os.environ.get("RAMO_TEST_METAL") != "1"
            or not wheel.read_text("WHEEL")
            or not Path(ramo.__file__).samefile(wheel.locate_file("ramo/__init__.py"))):
        raise RuntimeError("The installed wheel and explicit Metal opt-in are required.")
    link = os.environ["RAMO_TEST_LINK"]
    model_path = os.environ["RAMO_TEST_QWEN"]
    plan = os.environ.get("RAMO_TEST_PLAN") or "storage"
    if plan not in ("storage", "cache", "prefetch", "remote", "paired", "stage"):
        raise ValueError("Select storage, cache, prefetch, remote, paired or stage.")
    if not link or not Path(model_path).is_absolute() or not Path(model_path).is_dir():
        raise ValueError("Select a trusted interface and an existing local model directory.")
    prompt = "The capital of Italy is"
    unseen = "The largest planet in the Solar System is"
    resident = os.environ.get("RAMO_TEST_RESIDENT_LAYERS")
    if plan == "stage":
        stage_range()
    with LocalModel("mlx", model_path, cpu=True, gpu=True, stream=True, timeout=360,
                    resident_layers=int(resident) if resident else None) as model:
        if plan in ("paired", "stage"):
            from ramo.expert_trial import compare, _measure
            ids, cold = _measure(model, prompt, 8)
        else:
            ids, local = measure(model, prompt)
            expected = model.generate(unseen, max_tokens=8).token_ids
            assert 1 <= len(expected) <= 8
        with Client(agent=os.environ["RAMO_SDK_AGENT"]) as client:
            lease = request_lease(client, link, channel, plan)
            try:
                placement = None
                if os.environ.get("RAMO_TEST_AUTO") == "1":
                    from ramo.placement import plan_stage
                    assert plan == "stage"
                    start, limit = stage_range()
                    placement = plan_stage(lease, resident_layers=int(resident or 24),
                                           layer=start, max_layers=limit, target_mib=600)
                    assert placement.remote and placement.layer == start and 1 <= placement.layers <= limit
                    assert lease.status()["used"] == 0 and client.refresh() == (lease,)
                with attach(model, lease, plan, placement) as storage:
                    if plan in ("paired", "stage"):
                        paired = compare(model, storage, ids)
                        if plan == "stage":
                            start, count = stage_range()
                            if placement is not None:
                                paired["placement"] = asdict(placement)
                                count = placement.layers
                            paired.update(layer=start, stage_layers=count, grant_mib=lease.terms.mib)
                            rows = paired["samples"]
                        else:
                            rows = paired.pop("samples")
                        keys = ("ttft_ms", "decode_tps", "elapsed_ms", "peak_bytes")
                        local, remote = ([{k: row[k] for k in keys} for row in rows[mode]]
                                         for mode in ("local", "remote"))
                        totals = dict(counters(storage, plan), paired=dict(paired, cold_local=cold))
                        unseen_count = paired["unseen_tokens"]
                        if placement is not None:
                            check_runtime(model, storage, lease, placement, prompt)
                            totals["paired"]["api_stream_match"] = True
                    else:
                        _, remote = measure(model, prompt, ids)
                        # Freeze counters before the held-out input.
                        totals = counters(storage, plan)
                        assert model.generate(unseen, max_tokens=8).token_ids == expected
                        unseen_count = len(expected)
                    status = lease.status()
                    assert status["route"] == link and 0 < status["used"] <= lease.terms.mib * 1024**2
                    assert storage.bytes_written == status["used"]
                    report = dict(local=local, remote=remote, load_ms=model.load_ms,
                                  upload_ms=storage.upload_ms, ids=len(ids), unseen_ids=unseen_count,
                                  bytes_written=storage.bytes_written, used=status["used"], **totals)
                    print(json.dumps(report, allow_nan=False), file=channel, flush=True)
                    assert input() == "release"
                assert lease.status()["used"] == 0 and client.refresh() == (lease,)
                print(0, file=channel, flush=True)
                assert input() == "close"
            finally:
                lease.close()
            assert client.total_mib == 0


if __name__ == "__main__":
    # Keep model/backend messages out of the parent test's result channel.
    with open(os.devnull, "w") as sink, redirect_stdout(sink):
        main(sys.__stdout__)
