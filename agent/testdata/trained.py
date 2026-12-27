"""Opt-in local MLX and peer expert storage test for TestTrainedExpertStorage."""

import json
import os
import sys
from statistics import median
from contextlib import redirect_stdout
from importlib.metadata import distribution
from pathlib import Path

import ramo
from ramo import Client, LocalModel, Terms


def request_storage(client, link, channel):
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

    terms = Terms(384, 600, workload="blocks")
    lease = client.request(target, terms, verify=verify, link=link)
    assert verified and lease.fingerprint == expected_pin and lease.terms == terms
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
    return expected, {key: median(row[key] for row in timings) for key in timings[0]}


def timing(result):
    # Optional SDK fields must be measured here. JSON null would silently
    # become zero when decoded into a concrete number by the parent.
    assert result.ttft_ms is not None and result.decode_tps is not None
    assert result.peak_bytes is not None
    return dict(ttft_ms=result.ttft_ms, decode_tps=result.decode_tps,
                elapsed_ms=result.elapsed_ms, peak_bytes=result.peak_bytes)


def main(channel):
    wheel = distribution("ramo-sdk")
    if (not __debug__ or os.environ.get("RAMO_TEST_METAL") != "1"
            or not wheel.read_text("WHEEL")
            or not Path(ramo.__file__).samefile(wheel.locate_file("ramo/__init__.py"))):
        raise RuntimeError("The installed wheel and explicit Metal opt-in are required.")
    link = os.environ["RAMO_TEST_LINK"]
    model_path = os.environ["RAMO_TEST_QWEN"]
    if not link or not Path(model_path).is_absolute() or not Path(model_path).is_dir():
        raise ValueError("Select a trusted interface and an existing local model directory.")
    prompt = "The capital of Italy is"
    with LocalModel("mlx", model_path, cpu=True, gpu=True, stream=True, timeout=360) as model:
        ids, local = measure(model, prompt)
        with Client(agent=os.environ["RAMO_SDK_AGENT"]) as client:
            lease = request_storage(client, link, channel)
            try:
                with model.experts(lease, layer=0, share_weights=True) as storage:
                    _, remote = measure(model, prompt, ids)
                    status = lease.status()
                    assert status["route"] == link and 0 < status["used"] <= 384 * 1024**2
                    assert storage.bytes_written == status["used"] and storage.bytes_read > 0
                    report = dict(local=local, remote=remote, load_ms=model.load_ms,
                                  read_ms=storage.read_ms, upload_ms=storage.upload_ms,
                                  ids=len(ids), bytes_written=storage.bytes_written,
                                  bytes_read=storage.bytes_read, used=status["used"])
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
