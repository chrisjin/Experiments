import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

from engine import Paused, Trajectory, outcome, stationary_candidate
from metrics import checkpoint_metrics, crossing, information, tail_summary
from model import Attention, NEWEST_EQUAL, SCALE, dense_reference
from storage import JOURNALS, MODES, array_id, canonical, data_for, generate, json_save, load_checkpoint
from sweep import environment, extension_copy


class Suite:
    def __init__(self, cfg, device):
        self.cfg, self.device = cfg, device
        self.dtype = torch.float64 if device.type == "cpu" else torch.float32
        self.atol = 2e-11 if self.dtype == torch.float64 else 2e-5
        self.rtol = 2e-10 if self.dtype == torch.float64 else 2e-4
        self.errors = {}
        self.counterexamples = {}

    def close(self, tag, actual, expected):
        delta = (actual.detach() - expected.detach()).abs().max().item()
        self.errors[tag] = max(self.errors.get(tag, 0), delta)
        torch.testing.assert_close(actual, expected, atol=self.atol, rtol=self.rtol, msg=tag)

    def tensor(self, value):
        return torch.as_tensor(value, device=self.device, dtype=self.dtype)

    def formulas(self):
        for seed in self.cfg["seeds"]:
            data, _ = generate(seed, 9)
            extended, _ = generate(seed, 13)
            np.testing.assert_array_equal(data["X"], extended["X"][:9])
            np.testing.assert_array_equal(data["y"], extended["y"][:9])
            spec = self.cfg["architectures"]
            models = {name: Attention(name, spec[name], data, self.device, self.dtype) for name in spec}
            assert len({model.weights.data_ptr() for model in models.values()}) == 16
            ref = models["Ref"]
            x = self.tensor(data["X"])
            mask = torch.ones((9, 9), device=self.device, dtype=torch.bool).tril()
            for name, model in models.items():
                assert sum(parameter.numel() for parameter in model.parameters()) == spec[name]["P"]
                self.close(f"{name}: paired projection parameters", model.weights[:2048], ref.weights)
                for coefficient, actual in model.coefficients().items():
                    assert actual.item() == spec[name]["scalars"][coefficient]
                if spec[name]["scalars"]:
                    self.close(f"{name}: learned initialization equals Ref", model(x, mask), ref(x, mask))
                if seed != 0:
                    continue
                for case, coefficients in (
                    ("initial", None), ("mixed signs", (1.2, -0.9, 0.7)), ("negative gain", (-1.1, 0.8, -0.5))
                ):
                    if coefficients is not None:
                        with torch.no_grad():
                            model.weights[2048:].copy_(self.tensor(coefficients[:len(model.scalar_names)]))
                    for n in (1, 3, 9):
                        prefix = x[:n]
                        visibility = mask[:n, :n]
                        for mode in MODES:
                            causal = mode == "Causal"
                            expected, b, terms = dense_reference(model, prefix, causal)
                            actual = model(prefix, visibility if causal else None)
                            self.close(f"{name} {mode}: evaluation logits", actual, expected)
                            assert b.masked_select(~visibility).count_nonzero().item() == 0 if causal else True
                            if causal:
                                newest = model(prefix, visibility, newest=True)
                                self.close(f"{name}: newest logits", newest, expected[-1:])
                                target = torch.tensor([7], device=self.device)
                                dense_loss = F.cross_entropy(expected[-1:], target)
                                new_loss = F.cross_entropy(newest, target)
                                self.close(f"{name}: newest loss", new_loss, dense_loss)
                                gradients = torch.autograd.grad(new_loss, model.weights)[0]
                                dense_gradients = torch.autograd.grad(dense_loss, model.weights)[0]
                                self.close(f"{name}: all gradients", gradients, dense_gradients)
                                if model.scalar_names:
                                    self.close(f"{name}: coefficient gradients", gradients[2048:], dense_gradients[2048:])
                            if n == 1:
                                self.close("one-row A²", terms["A"] @ terms["A"], self.tensor([[1]]))
                            if name == "Post2":
                                self.close("Post2 row sums", b.sum(1), self.tensor([1] * n))
                                if n == 1:
                                    self.close("one-row Post2 equals Ref", actual, ref(prefix, visibility))
                            if name in {"Gain", "Post3", "Post4"} and case == "negative gain":
                                assert (b.sum(1) < 0.99).all() and (b < 0).any()
                    causal_logits = model(x, mask)
                    full_logits = model(x, None)
                    self.close(f"{name}: prefix invariance", causal_logits[:4], model(x[:4], mask[:4, :4]))
                    perturbed = x.clone()
                    perturbed[4:] += 12
                    self.close(f"{name}: old outputs with future perturbation", model(perturbed, mask)[:4], causal_logits[:4])
                    if name in NEWEST_EQUAL:
                        self.close(f"{name}: newest Full/Causal equality", full_logits[-1], causal_logits[-1])
                    else:
                        gap = (full_logits[-1] - causal_logits[-1]).abs().max().item()
                        self.counterexamples[name] = max(self.counterexamples.get(name, 0), gap)
        assert set(self.counterexamples) == set(self.cfg["architectures"]) - NEWEST_EQUAL
        assert min(self.counterexamples.values()) > 1e-3

        data, _ = generate(0, 5)
        x = self.tensor(data["X"])
        model = Attention("Ref", self.cfg["architectures"]["Ref"], data, self.device, self.dtype)
        for causal in (True, False):
            _, _, terms = dense_reference(model, x, causal)
            values = terms["S"]
            explicit = torch.zeros_like(values)
            for i in range(len(x)):
                for j in range(len(x)):
                    for k in range(len(x)):
                        if not causal or j <= k <= i:
                            explicit[i, j] += values[i, k] * values[k, j]
            count = self.tensor(np.arange(1, 6)[:, None] if causal else [[5]])
            self.close("explicit visible paths H", terms["H"], explicit)
            self.close("explicit visible paths Hs", terms["Hs"], explicit / count.sqrt())
            self.close("explicit visible paths Hm", terms["Hm"], explicit / count)
            q, k, _ = model.project(x)
            a = terms["A"]
            self.close("J query-space identity", terms["J"], (a @ q) @ k.T / SCALE)
            self.close("J2 query-space identity", terms["J2"], (a @ (a @ q)) @ k.T / SCALE)
            self.close("D query-space identity", terms["D"], (a @ k) @ k.T / SCALE)

    def gates_and_metrics(self):
        correct_below = {"prediction": 3, "probability": 0.79}
        passing = {"prediction": 3, "probability": 0.80}
        wrong = {"prediction": 4, "probability": 0.03}
        assert outcome(correct_below, 3, 1, 512, 0.8) is None
        assert outcome(passing, 3, 512, 512, 0.8) == "success"
        assert outcome(wrong, 3, 512, 512, 0.8) == "budget_exhausted"
        assert outcome(wrong, 3, 1, 512, 0.8, True) == "proven_unwritable"
        assert stationary_candidate(self.tensor([0, 0]), self.tensor([0, 0])).item()
        assert not stationary_candidate(self.tensor([0, 0]), self.tensor([0, 0.01])).item()
        assert crossing([n for n in range(1, 20)] + [19], 95, 100) == (20, True)
        assert crossing([n for n in range(1, 20)] + [18], 95, 100) == (19, False)
        assert crossing([1, 1, 3], 1, 1) == (1, False)
        assert crossing([1, 2, 3], 1, 1) == (3, True)
        raw = information([1, 0], [-0.1, -50], 2048)
        assert raw["eta_CE"] < 0
        assert abs(raw["M_adj"] - (1 - 2 / 16) / (1 - 1 / 16)) < 1e-12
        assert abs(information([0], [-np.log(16)], 1)["eta_CE"]) < 1e-12
        assert information([1], [0], 1)["eta_Fano"] == 4
        assert abs(information([0], [-16], 1)["eta_Fano"] - (4 - np.log2(15))) < 1e-12
        first = checkpoint_metrics(np.array([False]), np.array([-2]), 2048, np.array([False]), np.empty(0, bool))
        assert first["R_old"] is None and first["R_old_passed"] is None and first["R"] == 0
        second = checkpoint_metrics(
            np.array([True, False, True]), np.array([-1, -3, -1]), 2048,
            np.array([False, True, False]), np.array([False, True])
        )
        assert second["lost"] == second["recovered"] == 1 and second["R_old_passed"] == 0
        matrix = [[False], [True, True], [True, False, True]]
        by_age = [[matrix[i + age][i] for i in range(3 - age)] for age in range(3)]
        assert by_age[0] == [False, True, True]
        assert sum(map(sum, matrix)) == sum(map(sum, by_age))
        assert tail_summary([10] * 128)["plateau"]
        assert not tail_summary([10] * 64 + [12] * 64)["plateau"]

    def execution(self, root):
        cfg = {**self.cfg, "max_updates": 4, "gate_probability": 1.0, "checkpoint_stride": 2}
        data, meta = data_for(root / "data", 0, 3)
        always_stop = threading.Event()
        fp = "fixture"
        baseline = Trajectory(root / "sequential", "Pre3", 0, cfg, fp, data, meta, self.device)
        for _ in range(3):
            record = baseline.run_key(always_stop)
            assert record["outcome"] == "budget_exhausted" and record["updates"] == 4
        assert baseline.summary["attempted"] == 3 and baseline.summary["updates"] == 12
        continued = Trajectory(root / "interruption", "Pre3", 0, cfg, fp, data, meta, self.device)

        def interrupt(write):
            if write.steps == 3:
                always_stop.set()

        try:
            continued.run_key(always_stop, after_step=interrupt)
        except Paused:
            pass
        else:
            raise AssertionError("Intentional pause did not fire")
        saved = load_checkpoint(continued.checkpoint_path)
        assert saved["pending"]["steps"] == 3
        assert saved["summary"]["attempted"] == 0
        for name in JOURNALS:
            with (continued.folder / name).open("ab") as file:
                file.write(b"uncommitted")
        always_stop.clear()
        resumed = Trajectory(continued.folder, "Pre3", 0, cfg, fp, data, meta, self.device)
        observed_steps = []
        resumed.run_key(always_stop, after_step=lambda write: observed_steps.append(write.steps))
        assert observed_steps == [4]
        for _ in range(2):
            resumed.run_key(always_stop)
        self.close("mid-key restart final weights", resumed.model.weights, baseline.model.weights)
        for mode in ("causal", "full"):
            assert (resumed.folder / f"{mode}.items").read_bytes() == (baseline.folder / f"{mode}.items").read_bytes()

        original = root / "base"
        extension = root / "extension"
        src_data, src_meta = data_for(original / "data", 0, 2)
        source = Trajectory(original / "reports/trajectories/Gain_s0", "Gain", 0, cfg, fp, src_data, src_meta, self.device)
        for _ in range(2):
            source.run_key(always_stop)
        original_bytes = (source.folder / "causal.items").read_bytes()
        ext_data, ext_meta = data_for(extension / "data", 0, 3, original / "data")
        extension_copy(original, extension, {0: ext_meta}, 2, [("Gain", 0)], fp)
        extra = Trajectory(extension / "reports/trajectories/Gain_s0", "Gain", 0, cfg, fp, ext_data, ext_meta, self.device)
        extra.run_key(always_stop)
        assert extra.summary["attempted"] == 3 and extra.summary["updates"] == 12
        assert (source.folder / "causal.items").read_bytes() == original_bytes
        assert (extra.folder / "causal.items").read_bytes().startswith(original_bytes)

        def independent(index, parent):
            # A label-free zero input fixes the first-index argmax and gives either immediate success
            # or a provable stationary miss. The third job uses regular inputs and spends the budget.
            cases = [(0, 0.0), (1, 0.8), (2, 1.0)]
            label, threshold = cases[index]
            fixture = {key: value.copy() for key, value in data.items()}
            if index != 2:
                fixture["X"][0] = 0
            fixture["y"][0] = label
            individual = {**cfg, "gate_probability": threshold}
            torch_stream = torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None

            def run():
                tr = Trajectory(
                    root / parent / str(index), "Mix3", 0, individual, fp,
                    fixture, {**meta, "arrays": array_id(fixture)}, self.device
                )
                initial = tr.model.weights.detach().clone()
                assert not tr.optimizer.state
                rec = tr.run_key(always_stop)
                if index == 1:
                    assert rec["proof"] is not None
                    self.close("stationary proof weights", initial, tr.model.weights)
                return rec["outcome"], rec["updates"], tr.model.weights.detach().cpu()

            if torch_stream is None:
                return run()
            with torch.cuda.device(self.device), torch.cuda.stream(torch_stream):
                return run()

        sequential = [independent(i, "serial") for i in range(3)]
        with ThreadPoolExecutor(max_workers=2) as executor:
            concurrent = list(executor.map(lambda i: independent(i, "concurrent"), range(3)))
        assert [job[:2] for job in sequential] == [
            ("success", 1), ("proven_unwritable", 1), ("budget_exhausted", 4),
        ]
        for serial, concurrent_job in zip(sequential, concurrent):
            assert serial[:2] == concurrent_job[:2]
            self.close("asynchronous workers and slot reassignment", serial[2], concurrent_job[2])


def correctness(cfg, device, output):
    suite = Suite(cfg, device)
    start = time.perf_counter()
    record = {"device": str(device), "dtype": str(suite.dtype), "atol": suite.atol, "rtol": suite.rtol}
    checks = record["checks"] = {}
    with TemporaryDirectory(prefix="correctness_", dir=output.parent) as folder:
        from pathlib import Path

        root = Path(folder)
        for name, test in (
            ("environment manifest serialization", lambda: canonical(environment(device))),
            ("dense formulas, pairing and gradients", suite.formulas),
            ("gates and metrics", suite.gates_and_metrics),
            ("production writes, resume, extension and independence", lambda: suite.execution(root)),
        ):
            check_start = time.perf_counter()
            try:
                test()
            except Exception:
                checks[name] = {"passed": False, "error": traceback.format_exc()}
            else:
                checks[name] = {"passed": True}
            checks[name]["seconds"] = time.perf_counter() - check_start
    record.update(
        seconds=time.perf_counter() - start, passed=all(check["passed"] for check in checks.values()),
        max_abs_errors=suite.errors, newest_mode_counterexamples=suite.counterexamples,
    )
    json_save(output, record)
    return record
