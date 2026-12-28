"""Offline checks for the fixed, paired expert-bank benchmark."""

from contextlib import redirect_stderr
import io
import mmap
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sdk"))
sys.path.insert(0, str(ROOT / "examples"))
import cluster_reads as cluster


PIN = "ab" * 32
LOCAL = "cd" * 32
FLAGS = ["--model", "fixture", "--agent", "agent", "--link", "test",
         "--fingerprint", PIN, "--requester-fingerprint", LOCAL,
         "--cpu", "--gpu", "--share-weights", "--share-activations"]


class ScheduleTests(unittest.TestCase):
    def test_selective_placement_keeps_decode_local(self):
        self.assertFalse(cluster.options(FLAGS).prefill_only)
        self.assertTrue(cluster.options(FLAGS + ["--prefill-only"]).prefill_only)
        local, peer = Mock(), Mock()
        dispatch = cluster.place_prefill(local, peer)
        single = SimpleNamespace(shape=(1, 1, 2048))
        bulk = SimpleNamespace(shape=(1, 33, 2048))
        self.assertIs(dispatch(single), local.return_value)
        self.assertIs(dispatch(bulk), peer.return_value)
        local.assert_called_once_with(single)
        peer.assert_called_once_with(bulk)
        for tokens, full, selected in ((1, 32, 0), (2, 33, 0), (3, 33, 1), (33, 33, 1), (34, 34, 2)):
            row = dict(prompt_tokens=tokens, tokens=32)
            self.assertEqual(cluster.expected_calls(row, False), full)
            self.assertEqual(cluster.expected_calls(row, True), selected)

    def test_explicit_flags_and_exact_fingerprint_required(self):
        for flag in FLAGS[-4:]:
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cluster.options([v for v in FLAGS if v != flag])
        for extra in (["--fingerprint", PIN[:-1]], ["--tokens", "128", "--held-out"],
                      ["--cache-mib", "6001"], ["--bank", "1"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cluster.options(FLAGS + extra)
        self.assertEqual(cluster.options(FLAGS).bank, 0)
        self.assertEqual(cluster.options(FLAGS + ["--bank", "3"]).bank, 3)

    def test_only_exact_ids_at_the_requested_budget(self):
        for choices in ([], ["--held-out"], ["--tokens", "128"]):
            args = cluster.options(FLAGS + choices + ["--cache-mib", "5120"])
            references = cluster.reference(args)
            self.assertEqual(len(references), 12)
            for ref in references:
                row = dict(ref, readers=4, split_min=1, cost_aware=0, bypassed=0, active_mib=5120,
                           pressure_before=1, pressure_after=1, read_policy="rows", mapped_layers=3, native=1)
                cluster.check_row(row, ref, 5120, "rows")
                for change in (dict(token_sha256="0" * 64), dict(tokens=1), dict(active_mib=6000),
                               dict(read_policy="adaptive"), dict(mapped_layers=2), dict(native=0),
                               dict(pressure_after=2), dict(bypassed=1), dict(prompt_tokens=0)):
                    with self.assertRaises(ValueError):
                        cluster.check_row(row | change, ref, 5120, "rows")

    def test_chunk_stream_and_resize_stop(self):
        size = cluster.CHUNK
        self.assertTrue(all(n % size == 0 for *_, n in cluster.LAYOUTS[2].tensors()))
        data = cluster.BankStream(iter([memoryview(b"AABB"), memoryview(b"CC")]))
        self.assertEqual(data.read(4), b"AABB")
        self.assertEqual(data.read(2), b"CC")
        with self.assertRaises(ValueError):
            data.read(1)
        source = Mock(ceiling=6000, changes=0)
        source.choose.side_effect = [6000, 5120]
        budget = cluster.MatchedBudget(source)
        self.assertEqual(budget.choose(), 6000)
        with self.assertRaises(MemoryError):
            budget.choose()


class PairingTests(unittest.TestCase):
    def setUp(self):
        self.args = cluster.options(FLAGS)
        client = self.client = object.__new__(cluster.PairedClient)
        client._screen = dict(sdkComputer=True, supportsReconnect=True, callerPersistent=True)
        client.fingerprint = LOCAL
        client._leases = {}
        client.refresh = Mock(return_value=())
        client._selected = ("test",)
        client.select = Mock()
        self.target = SimpleNamespace(links=("test",), compatible=True, protocol_version="3", _peer="fixture")
        client.discover = Mock(return_value=[self.target])
        terms = cluster.Terms(384, 600, "qwen", model=True, cpu=True, gpu=True, unlimited=True)
        self.lease = Mock(fingerprint=PIN, terms=terms, trusted=True)
        self.lease.status.return_value = dict(route="test", used=0, remaining=0)
        client.request = Mock(return_value=self.lease)

    def test_one_link_no_verification_fallback_and_close_on_error(self):
        with self.assertRaisesRegex(ValueError, "failed"):
            with self.client.paired(self.args) as lease:
                self.assertIs(lease, self.lease)
                self.assertFalse(self.client.request.call_args.kwargs["verify"](LOCAL, PIN))
                raise ValueError("failed")
        self.client.select.assert_called_once_with(["test"], browse=True)
        self.lease.close.assert_called_once()
        self.lease.trusted = False
        with self.assertRaises(cluster.RamoError), self.client.paired(self.args):
            self.fail("An untrusted grant cannot receive weights.")
        self.assertEqual(self.lease.close.call_count, 2)

    def test_no_request_for_wrong_local_identity_or_ambiguous_route(self):
        self.client.fingerprint = PIN
        with self.assertRaises(cluster.RamoError), self.client.paired(self.args):
            self.fail()
        self.client.fingerprint = LOCAL
        self.client.discover.return_value = [self.target, self.target]
        with self.assertRaises(cluster.RamoError), self.client.paired(self.args):
            self.fail()
        self.client.request.assert_not_called()

    @patch.object(cluster.Client, "_send")
    def test_pin_and_trust_checked_before_confirmation(self, send):
        row = dict(state="verify", fingerprint=PIN, known=True, reconnect=True, caller="sdk",
                   requestedUnlimited=True, peer="fixture", route="test")
        with self.client.paired(self.args):
            for changes in (dict(fingerprint=LOCAL), dict(reconnect=False), dict(peer="other"),
                            dict(route="other"), dict(known=False), dict(caller="other")):
                self.client._rows = {"id": row | changes}
                with self.assertRaises(cluster.RamoError):
                    self.client._send("confirm", id="id")
            send.assert_not_called()
            self.client._rows = {"id": row}
            self.client._send("confirm", id="id")
            send.assert_called_once_with("confirm", id="id")


class DelegateTests(unittest.TestCase):
    def test_interrupted_upload_drops_views_before_outer_mapping_closes(self):
        local = SimpleNamespace(switch_mlp=object())
        block = SimpleNamespace(mlp=local)
        budget = SimpleNamespace(ceiling=5120, changes=0)
        model = SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(layers=[None] * 3 + [block])),
                                _budget=budget, active_cache_mib=5120)

        def construct(source, upload, evaluate):
            upload(2, (source[:] for _ in range(2)))

        def interrupt(stream, identifier):
            self.assertEqual(stream.read(4), bytes(4))
            raise failure

        modules = {"ramo._mlx": SimpleNamespace(_RemoteMLP=construct),
                   "ramo._layout": SimpleNamespace(DirectBank=SimpleNamespace)}
        for complete in (False, True):
            failure = cluster.RamoError("upload interrupted")
            remote = Mock(bytes_written=cluster.LAYOUTS[2].bank_bytes if complete else 4)
            remote._upload.side_effect = interrupt
            remote._release.side_effect = cluster.RamoError("grant ended")
            # The mapping closes while the original exception is still live.
            with (self.subTest(complete=complete), self.assertRaises(cluster.RamoError) as caught,
                  mmap.mmap(-1, 4) as mapping, patch.dict(sys.modules, modules),
                  patch.object(cluster, "streamed_source", lambda _: memoryview(mapping)),
                  patch.object(cluster, "RemoteExperts", return_value=remote),
                  cluster.delegate(model, Mock(), 3)):
                self.fail()
            self.assertIs(caught.exception, failure)
            self.assertTrue(mapping.closed)
            self.assertIs(block.mlp, local)
            self.assertIs(model._budget, budget)
            self.assertEqual(remote._release.call_count, int(complete))

    def test_streamed_upload_checks_each_plane_without_mutating_the_pool(self):
        layout = cluster.LAYOUTS[2]
        fields, spans = [], []
        tables = {}
        for name, key, shape, size in layout.tensors():
            projection = tables.setdefault(name, {})
            projection[key] = object()
            stride = size // layout.count
            spans.append((range(size + 8), 8, stride))
            fields.append((projection, key, 0, stride, shape[1:], object(), name))
        bank = SimpleNamespace(layer=3, count=layout.count, packed_span=None, fields=fields,
                               spans=spans, bank=tables)
        mlp = SimpleNamespace(switch_mlp=bank, gate=object(), num_experts=layout.count,
                              top_k=layout.top, norm_topk_prob=True, sharding_group=None)
        raw = Mock()
        raw.flags.writeable = False
        numpy = Mock()
        numpy.frombuffer.return_value = raw
        numpy.shares_memory.return_value = True
        mx = Mock()
        modules = {"ramo._mlx": SimpleNamespace(_CachedExperts=SimpleNamespace), "numpy": numpy,
                   "mlx": SimpleNamespace(core=mx), "mlx.core": mx}
        with patch.dict(sys.modules, modules):
            source = cluster.streamed_source(mlp)
            self.assertIs(source.gate, mlp.gate)
            self.assertIs(mlp.switch_mlp, bank)
            self.assertEqual(len(mx.from_dlpack.call_args_list), 9)
            for entry in mx.from_dlpack.call_args_list:
                self.assertIs(entry.kwargs["copy"], False)
            for name, projection in tables.items():
                self.assertIsNot(source.switch_mlp[name], projection)
                for key in projection:
                    self.assertIsNot(source.switch_mlp[name][key], projection[key])
            raw.flags.writeable = True
            with self.assertRaises(ValueError):
                cluster.streamed_source(mlp)
            raw.flags.writeable = False
            numpy.shares_memory.return_value = False
            with self.assertRaises(ValueError):
                cluster.streamed_source(mlp)
            numpy.shares_memory.return_value = True
            data, offset, width = spans[-1]
            spans[-1] = (data, offset, width - 1)
            with self.assertRaises(ValueError):
                cluster.streamed_source(mlp)

    @patch.object(cluster, "RemoteExperts")
    @patch.object(cluster, "streamed_source")
    def test_streamed_delegation_swaps_only_one_layer_then_restores_it(self, source, factory):
        tensor = object()
        pool = SimpleNamespace(tensors=[tensor])
        bank = SimpleNamespace(pool=pool, fields=[({"weight": tensor}, "weight")])
        local = SimpleNamespace(switch_mlp=bank)
        block = SimpleNamespace(mlp=local)
        budget = Mock(ceiling=5120, changes=0)
        model = SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(layers=[None] * 3 + [block])),
                                _pool=pool, _budget=budget, active_cache_mib=5120)
        remote = factory.return_value
        remote.bytes_written = cluster.LAYOUTS[2].bank_bytes
        worker = Mock()
        modules = {"ramo._mlx": SimpleNamespace(_RemoteMLP=worker),
                   "ramo._layout": SimpleNamespace(DirectBank=SimpleNamespace)}
        with patch.dict(sys.modules, modules):
            with cluster.delegate(model, Mock(), 3):
                self.assertIs(block.mlp, worker.return_value)
                self.assertIs(worker.call_args.args[0], source.return_value)
                self.assertIs(local.switch_mlp, bank)
            self.assertIs(block.mlp, local)
            self.assertIs(model._budget, budget)
            remote._release.assert_called_once()
            pool.tensors[0] = object()
            with self.assertRaises(ValueError), cluster.delegate(model, Mock(), 3):
                self.fail()
            self.assertEqual(remote._release.call_count, 2)

    @patch.object(cluster, "RemoteExperts")
    def test_restores_mapping_before_release_including_on_bad_outputs(self, factory):
        mapping = SimpleNamespace(bank=object())
        local = SimpleNamespace(switch_mlp=mapping)
        block = SimpleNamespace(mlp=local)
        budget = Mock(ceiling=6000, changes=0)
        model = SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(layers=[block])),
                                _budget=budget, active_cache_mib=6000)
        remote = factory.return_value
        remote.bytes_written = cluster.LAYOUTS[2].bank_bytes
        worker = object()

        def construct(mlp, upload, evaluate):
            self.assertIs(mlp.switch_mlp, mapping.bank)
            upload(2, iter(()))
            return worker

        def released():
            self.assertIs(block.mlp, local)
            self.assertIs(local.switch_mlp, mapping)
            self.assertIs(model._budget, budget)

        remote._release.side_effect = released
        modules = {"ramo._mlx": SimpleNamespace(_RemoteMLP=construct),
                   "ramo._layout": SimpleNamespace(DirectBank=SimpleNamespace)}
        with patch.dict(sys.modules, modules):
            with self.assertRaisesRegex(ValueError, "output mismatch"):
                with cluster.delegate(model, Mock()) as active:
                    self.assertIs(active, remote)
                    self.assertIs(block.mlp, worker)
                    self.assertIs(local.switch_mlp, mapping)
                    raise ValueError("output mismatch")
            remote._release.assert_called_once()
            remote.bytes_written = 0
            remote._upload.side_effect = cluster.RamoError("upload interrupted")
            with self.assertRaises(cluster.RamoError), cluster.delegate(model, Mock()):
                self.fail()
            released()
            remote._release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
