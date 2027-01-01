"""Portable verification of the protocol and optional accelerator replay."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from metrics import age_curve, capacity, plateau, recall_counts
from model import Head, attention_weights, evaluate, first_moments, write_succeeded
from storage import Condition, Journal, PairedData, conditions, db_path, unpack
from train import execute_slice


CONFIG = json.loads(Path(__file__).with_name("config.json").read_text())
DEVICE = torch.device("cpu")
TOL = {"rtol": 2e-5, "atol": 2e-6}
torch.set_num_threads(1)


def fixture():
    rng = torch.Generator().manual_seed(313)
    return torch.randn((5, 64), generator=rng).to(DEVICE), torch.tensor([1, 7, 3, 5, 4], device=DEVICE)


def new_head(name, initial=None):
    if initial is None:
        rng = torch.Generator().manual_seed(321)
        initial = [torch.randn((64, d), generator=rng) / 8 for d in (16, 16, 16)]
    return Head(initial, name, DEVICE, CONFIG)


def assert_close(a, b):
    torch.testing.assert_close(a, b, **TOL)


def recurse_close(test, a, b):
    if isinstance(a, torch.Tensor):
        assert_close(a, b)
    elif isinstance(a, dict):
        test.assertEqual(a.keys(), b.keys())
        for key in a:
            recurse_close(test, a[key], b[key])
    elif isinstance(a, (tuple, list)):
        test.assertEqual(len(a), len(b))
        for left, right in zip(a, b):
            recurse_close(test, left, right)
    else:
        test.assertEqual(a, b)


class ProtocolTests(unittest.TestCase):
    def test_weights_against_scalar_prefixes(self):
        scores = torch.tensor([[0.4, 0.7, -0.3], [-1.0, -0.5, 1.5], [0.3, -0.2, 0.5]],
                              device=DEVICE)
        visible = torch.ones_like(scores, dtype=torch.bool).tril()
        source = scores.cpu().numpy()
        for name in CONFIG["functions"]:
            with self.subTest(name=name):
                expected = np.zeros((3, 3), dtype=np.float32)
                for i in range(3):
                    row = source[i, :i + 1].astype(np.float64)
                    if name == "softmax":
                        weight = np.exp(row - max(row))
                        weight /= weight.sum()
                    elif name == "linear":
                        weight = row
                    elif name in ("relu", "normalized_relu"):
                        weight = np.maximum(row, 0)
                    elif name in ("sigmoid", "normalized_sigmoid"):
                        weight = 1 / (1 + np.exp(-row))
                    else:
                        weight = np.where(row >= 0, row, row * 0.01)
                    if name.startswith("normalized"):
                        weight /= weight.sum() + 1e-8
                    expected[i, :i + 1] = weight
                assert_close(attention_weights(scores, name, visible).cpu(),
                             torch.from_numpy(expected))

    def test_dense_prefix_full_and_gradients(self):
        x, labels = fixture()
        for name in CONFIG["functions"]:
            with self.subTest(name=name):
                head = new_head(name)
                expected = []
                for n in range(1, len(x) + 1):
                    expected.append(head.last_query(x[:n])[0])
                scores, v = head.projections(x)
                mask = torch.ones_like(scores, dtype=torch.bool).tril()
                causal = head.weights(scores, mask) @ v
                full = head.weights(scores) @ v
                assert_close(causal, torch.cat(expected))
                self.assertGreater((causal[:-1] - full[:-1]).abs().max().item(), 1e-5)
                inputs = (expected[-1], causal[-1:], full[-1:])
                losses = [F.cross_entropy(z, labels[-1:]) for z in inputs]
                grads = [torch.autograd.grad(loss, tuple(head.parameters()), retain_graph=True)
                         for loss in losses]
                self.assertTrue(all(grad.abs().max().item() > 0 for grad in grads[0]))
                errors = []
                for z, loss, gradients in zip(inputs[1:], losses[1:], grads[1:]):
                    assert_close(inputs[0], z)
                    assert_close(losses[0], loss)
                    for g0, g1 in zip(grads[0], gradients):
                        assert_close(g0, g1)
                    errors.append([float((a - b).detach().abs().max().item())
                                   for a, b in zip((inputs[0], losses[0], *grads[0]),
                                                   (z, loss, *gradients))])
                print(f"{DEVICE} {name} max errors [logits,loss,Q,K,V] "
                      f"causal={errors[0]} full={errors[1]}", flush=True)
                changed = labels.clone()
                changed[0] = (changed[0] + 1) % 16
                alternative = F.cross_entropy(head.last_query(x)[0], changed[-1:])
                assert_close(losses[0], alternative)
                for a, b in zip(grads[0], torch.autograd.grad(alternative, tuple(head.parameters()))):
                    assert_close(a, b)

    def test_relu_zero_and_adam_momentum(self):
        x, labels = fixture()
        x = x[:1].clone().zero_()
        x[0, 0] = 1
        q = torch.ones(64, 16) * 0.2
        k = -q
        v = torch.linspace(-1, 1, 1024).reshape(64, 16)
        for name in ("relu", "normalized_relu", "leaky_relu"):
            head = new_head(name, (q, k, v))
            adam = torch.optim.Adam(head.parameters(), foreach=False, **CONFIG["adam"])
            logits, scores, weights = head.last_query(x)
            self.assertLess(scores.item(), 0)
            self.assertTrue(torch.isfinite(logits).all().item())
            F.cross_entropy(logits, labels[:1]).backward()
            grads = sum(param.grad.abs().max().item() for param in head.parameters())
            if name == "leaky_relu":
                self.assertGreater(grads, 0)
                continue
            self.assertEqual(weights.item(), 0)
            self.assertEqual(grads, 0)
            self.assertEqual(first_moments(tuple(head.parameters()), adam), [])
            adam.step()
            self.assertTrue(all(t.count_nonzero().item() == 0
                                for t in first_moments(tuple(head.parameters()), adam)))
            with torch.no_grad():
                head.w_k.neg_()
            adam.zero_grad(set_to_none=True)
            F.cross_entropy(head.last_query(x)[0], labels[:1]).backward()
            adam.step()
            with torch.no_grad():
                head.w_k.neg_()
            adam.zero_grad(set_to_none=True)
            before = [param.detach().clone() for param in head.parameters()]
            F.cross_entropy(head.last_query(x)[0], labels[:1]).backward()
            self.assertTrue(all(param.grad.count_nonzero().item() == 0 for param in head.parameters()))
            self.assertTrue(any(t.count_nonzero().item()
                                for t in first_moments(tuple(head.parameters()), adam)))
            adam.step()
            self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, head.parameters())))

    def test_metrics_boundaries(self):
        self.assertFalse(write_succeeded(1, 1, 0.9, 0, 0.8))
        self.assertFalse(write_succeeded(1, 1, 0.7999, 1, 0.8))
        self.assertFalse(write_succeeded(2, 1, 0.81, 1, 0.8))
        self.assertTrue(write_succeeded(1, 1, 0.8, 1, 0.8))
        scores = torch.ones(1, 16, device=DEVICE)
        scores[0, 0] = 3
        self.assertLess(scores.softmax(-1)[0, 0].item(), 0.8)
        self.assertEqual(recall_counts(np.array([scores.argmax().item() == 0]),
                                        np.array([], dtype=bool))["M"], 1)
        self.assertIsNone(recall_counts(np.array([True]), np.array([], dtype=bool))["R_old"])
        self.assertEqual(capacity([1, 2, 3, 3, 5], 100, "horizon")["value"], 3)
        self.assertTrue(capacity(list(range(1, 20)) + [19], 95, "horizon")["right_censored"])
        self.assertEqual(capacity([], 100, "write_failure"),
                         {"value": 0, "cause": "write_failure", "right_censored": False,
                          "recall_crossing": None})
        self.assertTrue(capacity([1], 95, "unresolved_write")["right_censored"])
        self.assertEqual(plateau([5] * 128, 128)["status"], "plateau")
        self.assertEqual(plateau([5] * 64 + [10] * 64, 128)["status"], "unresolved")
        counts = [1] * 384 + [5] * 64 + [6] * 64
        self.assertEqual(plateau(counts[:-1], 512)["status"], "unavailable")
        self.assertEqual(plateau(counts, 512), {
            "tail_mean": 5.5, "first_half": 5.0, "second_half": 6.0, "status": "plateau",
        })
        self.assertEqual(age_curve([np.array(row) for row in [[1], [0, 1], [1, 1, 1]]]),
                         [(0, 3, 3, 1.0), (1, 1, 2, 0.5), (2, 1, 1, 1.0)])

    def test_pairing_extension_and_resume(self):
        condition = Condition(16, "softmax", 0)
        config = {**CONFIG, "schedule": {"updates_per_slice": 1024, "writes_per_slice": 8}}
        with TemporaryDirectory() as first, TemporaryDirectory() as second:
            root, resumed_root = Path(first), Path(second)
            whole = PairedData(root, config, 5)
            prefix = PairedData(resumed_root, config, 2)
            manifest = whole.manifest(config, 5)
            self.assertEqual(len(manifest), 210)
            self.assertEqual(len(set(row["run"] for row in manifest)), 210)
            for row in manifest:
                self.assertEqual(row["parameters"], 128 * row["width"] + 1024)
            for seed in CONFIG["seeds"]:
                paired = [r for r in manifest if r["seed"] == seed]
                self.assertEqual(len({r["data_sha256"] for r in paired}), 1)
                self.assertEqual(len({r["v_sha256"] for r in paired}), 1)
                for width in CONFIG["widths"]:
                    matches = [r for r in paired if r["width"] == width]
                    self.assertEqual(len({(r["q_sha256"], r["k_sha256"]) for r in matches}), 1)
            while not execute_slice(root, config, condition, whole, DEVICE, 5):
                pass

            yielding = {**config, "schedule": {"updates_per_slice": 1, "writes_per_slice": 1}}
            self.assertFalse(execute_slice(resumed_root, yielding, condition, prefix, DEVICE, 2))
            with Journal.open(db_path(resumed_root, condition), readonly=True) as journal:
                state = journal.state(with_checkpoints=True)
                self.assertEqual(state["position"], 0)
                self.assertEqual(unpack(state["pending"])["write"]["steps"], 1)
            while not execute_slice(resumed_root, config, condition, prefix, DEVICE, 2):
                pass
            extended = PairedData(resumed_root, config, 5)
            for seed in CONFIG["seeds"]:
                self.assertEqual(whole.data_hash(seed, 5), extended.data_hash(seed, 5))
                self.assertEqual(prefix.data_hash(seed, 2), extended.data_hash(seed, 2))
            while not execute_slice(resumed_root, config, condition, extended, DEVICE, 5):
                pass
            with (Journal.open(db_path(root, condition), readonly=True) as a,
                  Journal.open(db_path(resumed_root, condition), readonly=True) as b):
                for key in ("head", "optimizer", "updates"):
                    recurse_close(self, unpack(a.state(with_checkpoints=True)["successful"])[key],
                                  unpack(b.state(with_checkpoints=True)["successful"])[key])
                rows_a, rows_b = list(a.records(5)), list(b.records(5))
                self.assertEqual(len(rows_a), len(rows_b))
                for row_a, row_b in zip(rows_a, rows_b):
                    self.assertEqual(row_a["position"], row_b["position"])
                    self.assertEqual(row_a["history"], row_b["history"])
                    record_a, record_b = json.loads(row_a["record"]), json.loads(row_b["record"])
                    del record_a["elapsed_seconds"], record_b["elapsed_seconds"]
                    self.assertEqual(record_a, record_b)

    def test_forced_update_and_first_write_failure(self):
        config = {**CONFIG, "widths": [16], "seeds": [0]}
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = PairedData(root, config, 1)
            x, y = data.streams[0]
            x.zero_()
            x[0, 0] = 1
            y.fill_(0)
            q = torch.ones((64, 16)) / 2
            v = torch.zeros((64, 16))
            v[0, 0] = 100.0
            data.initial[0, 16] = (q, -q, v)
            failed = Condition(16, "relu", 0)
            self.assertTrue(execute_slice(root, config, failed, data, DEVICE, 1))
            with Journal.open(db_path(root, failed), readonly=True) as journal:
                state = journal.state()
                self.assertEqual(state["terminal"], "write_failure")
                self.assertEqual(state["position"], 0)
            data.initial[0, 16] = (q, q, v)
            passing = Condition(16, "softmax", 0)
            self.assertTrue(execute_slice(root, config, passing, data, DEVICE, 1))
            with Journal.open(db_path(root, passing), readonly=True) as journal:
                record = json.loads(next(journal.records(1))["record"])
                self.assertEqual(record["steps"], 1)
                self.assertGreater(record["pre_p_true"], 0.8)
                self.assertEqual(record["modes"]["causal"]["M"], 1)

    def test_tie_rule(self):
        head = new_head("softmax", [torch.zeros(64, 16)] * 3)
        x, labels = fixture()
        rows, _ = evaluate(head, x, labels, head.last_query(x)[0], TOL)
        for mode in rows.values():
            self.assertTrue(np.all(mode[0] == 0))
            self.assertTrue(np.all(mode[3]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    args, rest = parser.parse_known_args()
    DEVICE = torch.device(args.device)
    print(f"Testing on {DEVICE} with rtol={TOL['rtol']} and atol={TOL['atol']}", flush=True)
    unittest.main(argv=["test_experiment.py", *rest])
