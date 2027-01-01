"""Deterministic CPU/CUDA verification of the experimental protocol."""

import argparse
import copy
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from metrics import MODES, age_curve, capacity, decode, information, plateau, recall
from model import ARCHITECTURES, Head, configure, initial_weights
from storage import Condition, Journal, PairedData, db_path, unpack
from train import Trajectory, evaluate, immobile, succeeded


CONFIG = json.loads(Path(__file__).with_name("config.json").read_text())
DEVICE = torch.device("cpu")
TOLERANCE = {"rtol": 3e-5, "atol": 4e-6}


def fixture():
    rng = torch.Generator().manual_seed(431)
    x = torch.randn((6, 64), generator=rng).to(DEVICE)
    return x, torch.tensor([1, 6, 8, 1, 0, 14], device=DEVICE)


def direct_scores(head, x):
    p = head.weights()
    q, k, v = x @ p["Q"], x @ p["K"], x @ p["V"]
    name = head.architecture

    def residual(t, side):
        return t + F.gelu(t @ p[side + "U"], approximate="none") @ p[side + "D"]

    rows = []
    for qi in q:
        cells = []
        for kj in k:
            a = F.gelu(qi) if name in ("B1", "B3") else qi
            b = F.gelu(kj) if name in ("B2", "B3") else kj
            if name == "B4":
                a, b = qi + F.gelu(qi), kj + F.gelu(kj)
            if name in ("C1", "C3", "C4"):
                a = residual(qi, "s" if name == "C4" else "q")
            if name in ("C2", "C3", "C4"):
                b = residual(kj, "s" if name == "C4" else "k")
            score = (a * b).sum() / head.width ** 0.5
            if name.startswith("D"):
                pair = torch.cat((qi, kj)) if name in ("D1", "D3") else qi * kj
                learned = (F.gelu(pair @ p["U"], approximate="none") @ p["w"]).squeeze()
                score = learned if name in ("D1", "D2") else score + learned
            cells.append(score)
        rows.append(torch.stack(cells))
    return torch.stack(rows), v


def dense(head, x):
    q, k, v, p = head.projections(x, x)
    scores = head.scores(q, k, p)
    hide = torch.ones_like(scores, dtype=torch.bool).triu(1)
    return torch.softmax(scores.masked_fill(hide, -torch.inf), 1) @ v, torch.softmax(scores, 1) @ v


class ProtocolTests(unittest.TestCase):
    def test_architectures_pairing_and_gradient(self):
        x, labels = fixture()
        paired = {name: initial_weights(name, 0)[0] for name in ARCHITECTURES}
        for name, (width, count) in ARCHITECTURES.items():
            with self.subTest(architecture=name):
                weights = paired[name]
                head = Head(name, weights, DEVICE)
                self.assertEqual(head.parameters_flat.numel(), count)
                self.assertTrue(torch.equal(weights["V"], paired["A1"]["V"]))
                if width == 8:
                    for key in ("Q", "K"):
                        self.assertTrue(torch.equal(weights[key], paired["A1"][key]))
                if name == "C4":
                    self.assertEqual(set(weights), {"Q", "K", "V", "sU", "sD"})
                independent = Head(name, weights, DEVICE)
                self.assertNotEqual(head.parameters_flat.data_ptr(), independent.parameters_flat.data_ptr())
                q, k, _, p = head.projections(x, x)
                reference, values = direct_scores(head, x)
                scores = head.scores(q, k, p)
                torch.testing.assert_close(scores, reference, **TOLERANCE)
                causal, full = dense(head, x)
                orig, _ = dense(head, x[:-1])
                torch.testing.assert_close(causal[:-1], orig, **TOLERANCE)
                newest = head.newest(x)
                valid = (newest, causal[-1:], full[-1:], (reference[-1:].softmax(1) @ values))
                loss = [F.cross_entropy(logits, labels[-1:]) for logits in valid]
                grad = [torch.autograd.grad(value, head.parameters_flat, retain_graph=True)[0] for value in loss]
                for arrays in (valid, loss, grad):
                    for actual in arrays[1:]:
                        torch.testing.assert_close(arrays[0], actual, **TOLERANCE)
                errors = [float((arrays[0] - actual).abs().max().detach())
                          for arrays in (valid, loss, grad) for actual in arrays[1:]]
                score_error = float((scores - reference).abs().max().detach())
                print(f"{name} P={count} max_abs score={score_error:.2g} logits/loss/grad={max(errors):.2g}")
                chunked, chunked_diagnostics = evaluate(head, x, labels, 2, newest, TOLERANCE)
                unchunked, diagnostics = evaluate(head, x, labels, 64, newest, TOLERANCE)
                for mode in MODES:
                    np.testing.assert_allclose(chunked[mode], unchunked[mode], **TOLERANCE)
                    np.testing.assert_allclose(
                        list(chunked_diagnostics[mode].values()), list(diagnostics[mode].values()), **TOLERANCE,
                    )
        for key in ("Q", "K"):
            self.assertTrue(torch.equal(paired["A2"][key], paired["A3"][key][:, :9]))
        for t in ("U", "D"):
            self.assertTrue(torch.equal(paired["C1"]["q" + t], paired["C2"]["k" + t]))
            self.assertFalse(torch.equal(paired["C3"]["q" + t], paired["C3"]["k" + t]))
        for a, b in (("D1", "D3"), ("D2", "D4")):
            for key in paired[a]:
                self.assertTrue(torch.equal(paired[a][key], paired[b][key]))

    def test_metrics_boundaries(self):
        self.assertEqual(capacity(list(range(1, 20)) + [19, 19], 95), {
            "value": 20, "right_censored": False, "crossing": 21,
        })
        self.assertTrue(capacity([1, 2, 3], 100)["right_censored"])
        self.assertEqual(capacity([0, 2], 100)["value"], 0)
        for correct in (0, 16):
            metrics = information(16, correct, math.log(16), 2048)
            self.assertAlmostEqual(metrics["eta_CE"], 0.0)
            expected = 16 * (4 - (math.log2(15) if correct == 0 else 0)) / 2048
            self.assertAlmostEqual(metrics["eta_Fano"], expected)
        self.assertLess(information(16, 3, 10, 2048)["eta_CE"], 0)
        self.assertEqual(information(16, 1, 3, 2048)["M_adj"], 0)
        self.assertEqual(information(16, 16, 3, 2048)["M_adj"], 16)
        self.assertEqual(plateau([-100] * 64 + [-104] * 64)["plateau_status"], "candidate")
        self.assertEqual(plateau([1] * 64 + [3] * 64)["plateau_status"], "unresolved")
        history = np.zeros(3, dtype=[("correct", "?"), ("tie", "?"), ("log_p_true", "f4")])
        history["correct"] = [False, True, False]
        row = recall(history, np.array([True, False]), np.array([False, False]), 2048)
        self.assertEqual((row["M"], row["old_lost"], row["old_recovered"]), (1, 1, 1))
        self.assertIsNone(row["R_old_gate_passed"])
        self.assertEqual(age_curve([np.array([False]), np.array([True, True])], np.array([False, True])),
                         [(0, 1, 2, 1, 1), (1, 1, 1, 0, 0)])
        with torch.no_grad():
            head = Head("A1", initial_weights("A1", 0)[0], DEVICE)
            head.parameters_flat.zero_()
            x, labels = fixture()
            items, _ = evaluate(head, x, labels, 3, head.newest(x), TOLERANCE)
        self.assertTrue((items["causal"][:, 0] == 0).all())
        self.assertTrue((items["causal"][:, 2] == 1).all())
        self.assertAlmostEqual(float(items["causal"][0, 4]), -math.log(16), places=6)

    def test_gate_budget_and_continuation(self):
        self.assertFalse(succeeded({"prediction": 2, "p_true": .99}, 2, 0, .80))
        self.assertFalse(succeeded({"prediction": 2, "p_true": .79}, 2, 1, .80))
        self.assertTrue(succeeded({"prediction": 2, "p_true": .80}, 2, 512, .80))
        condition = Condition("A1", 0)
        config = {**CONFIG, "seeds": [0]}

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = PairedData(root, config, 3)
            data.streams[0][1][:] = 0
            with Journal.open(db_path(root, condition)) as journal:
                run = Trajectory(journal, condition, config, data, DEVICE)
                real_update = run.update

                def delayed_gate(x, target):
                    logits, next_loss, stats = real_update(x, target)
                    index = run.write["steps"] + 1
                    stats[0] = 1 if len(x) == 2 else 0
                    stats[3] = .80 if len(x) == 1 and index == 512 else .79
                    stats[1] = -math.log(stats[3])
                    return logits, next_loss, stats

                with patch.object(run, "update", delayed_gate):
                    run.run(3, lambda: False)
                records = [json.loads(row["record"]) for row in journal.records(3)]
                self.assertEqual([record["outcome"] for record in records], [
                    "success", "budget_exhausted", "budget_exhausted",
                ])
                self.assertFalse(records[1]["terminal"]["prediction"] == records[1]["target"])
                self.assertEqual(records[2]["terminal"]["prediction"], records[2]["target"])
                self.assertEqual(records[0]["steps"], 512)
                self.assertEqual(records[0]["cumulative_updates"], 512)
                self.assertEqual(records[2]["cumulative_updates"], 1536)
                self.assertEqual([s["step"] for s in records[0]["trace"]], [0] + [2**i for i in range(10)])
                print(f"Real checked CUDA/CPU fixture updates per second: "
                      f"{1536 / sum(r['train_seconds'] for r in records):.1f}")

    def test_initial_pass_still_updates_and_zero_gradient_with_momentum(self):
        condition = Condition("A1", 0)
        config = {**CONFIG, "seeds": [0], "updates_per_write": 3}
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            warm_root, momentum_root = root / "warm", root / "momentum"
            with Journal.open(db_path(warm_root, condition)) as journal:
                data = PairedData(warm_root, config, 1)
                x, labels = data.streams[0]
                x.zero_()
                x[0, 0], labels[0] = 1, 1
                run = Trajectory(journal, condition, config, data, DEVICE)
                with torch.no_grad():
                    run.head.weights()["V"][0, 1] = 10
                run.run(1, lambda: False)
                row, = (json.loads(row["record"]) for row in journal.records(1))
                self.assertGreater(row["trace"][0]["p_true"], .8)
                self.assertEqual((row["steps"], row["outcome"]), (1, "success"))
            with Journal.open(db_path(momentum_root, condition)) as journal:
                data = PairedData(momentum_root, config, 1)
                x, labels = data.streams[0]
                x.zero_()
                labels[0] = 1
                run = Trajectory(journal, condition, config, data, DEVICE)
                run.parameter.grad = torch.ones_like(run.parameter)
                run.optimizer.step()
                before = run.parameter.detach().clone()
                run.run(1, lambda: False)
                row, = (json.loads(row["record"]) for row in journal.records(1))
                self.assertEqual((row["steps"], row["outcome"]), (3, "budget_exhausted"))
                self.assertTrue(torch.equal(run.parameter.grad, torch.zeros_like(run.parameter.grad)))
                self.assertFalse(torch.equal(run.parameter, before))

    def test_proof_and_nonfinite_restore(self):
        self.assertTrue(immobile(0, 0))
        self.assertFalse(immobile(0, 0.1))
        self.assertFalse(immobile(1e-32, 0))
        condition = Condition("A1", 0)
        config = {**CONFIG, "seeds": [0], "updates_per_write": 3}
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = PairedData(root, config, 3)
            data.streams[0][0][0].zero_()
            data.streams[0][1][0] = 1
            with Journal.open(db_path(root, condition)) as journal:
                run = Trajectory(journal, condition, config, data, DEVICE)
                run.run(2, lambda: False)
                records = [json.loads(row["record"]) for row in journal.records(2)]
                self.assertEqual(records[0]["outcome"], "proven_unwritable")
                self.assertEqual(records[0]["proof"]["at_step"], 1)
                self.assertGreater(records[1]["cumulative_updates"], 1)
                self.assertGreater(float(run.optimizer.state[run.parameter]["exp_avg"].abs().max()), 0)
                before = run.parameter.detach().clone()
                hook = run.parameter.register_hook(lambda grad: grad * torch.nan)
                run.run(3, lambda: False)
                hook.remove()
                self.assertEqual(journal.state()["terminal"], "numerical_error")
                self.assertEqual(journal.state()["position"], 2)
                torch.testing.assert_close(run.parameter, before, rtol=0, atol=0)

    def test_resume_extension_and_independent_state(self):
        config = copy.deepcopy(CONFIG)
        config.update(seeds=[0], updates_per_write=5, checkpoint_interval=2, write_probability=1.0)
        condition = Condition("D2", 0)
        with TemporaryDirectory() as tmp:
            roots = [Path(tmp) / name for name in ("full", "resume")]
            final = []
            for root in roots:
                data = PairedData(root, config, 4 if root == roots[0] else 2)
                x, y = data.streams[0]
                if root == roots[1]:
                    with Journal.open(db_path(root, condition)) as journal:
                        run = Trajectory(journal, condition, config, data, DEVICE)
                        interrupted = False

                        def after_step(write):
                            nonlocal interrupted
                            interrupted = write["n"] == 2 and write["steps"] == 3

                        run.run(2, lambda: interrupted, after_step)
                        self.assertEqual(journal.state()["pending_steps"], 3)
                    with Journal.open(db_path(root, condition)) as journal:
                        run = Trajectory(journal, condition, config, data, DEVICE)
                        run.run(2, lambda: False)
                        self.assertEqual(journal.state()["position"], 2)
                    data = PairedData(root, config, 4)
                    torch.testing.assert_close(x, data.streams[0][0][:2], rtol=0, atol=0)
                    torch.testing.assert_close(y, data.streams[0][1][:2], rtol=0, atol=0)
                with Journal.open(db_path(root, condition)) as journal:
                    run = Trajectory(journal, condition, config, data, DEVICE)
                    run.run(4, lambda: False)
                    cp = unpack(journal.state(with_checkpoints=True)["committed"])
                    rows = list(journal.records(4))
                    self.assertEqual([row["position"] for row in rows], [1, 2, 3, 4])
                    traces = [json.loads(row["record"])["trace"] for row in rows]
                    self.assertEqual(cp["total_updates"], 20)
                    final.append((cp, traces, [decode(row["history"], row["position"]).tobytes() for row in rows]))
            first, second = final
            torch.testing.assert_close(first[0]["model"], second[0]["model"], rtol=0, atol=0)
            torch.testing.assert_close(first[0]["optimizer"], second[0]["optimizer"], rtol=0, atol=0)
            self.assertEqual(first[1:], second[1:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args, rest = parser.parse_known_args()
    DEVICE = torch.device(args.device)
    configure()
    print(f"Device={DEVICE}; verification tolerances {TOLERANCE}", flush=True)
    unittest.main(argv=[sys.argv[0], *rest])
