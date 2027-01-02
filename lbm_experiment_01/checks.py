"""Protocol smoke checks, including an interrupted CUDA worker restart."""
import itertools
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import torch

from data import PROVENANCE, Task, noise_sample, supervised_window
from metrics import loss_sum
from models import Model, belief, pair_reference
from pair_kernel import PairSum
from protocol import Cell, DATASETS, REPORTS, ROOT, manifest, read_json, save_json
from train import configure, make_optimizer, tensor_hash

DEVICE = torch.device("cuda")
OUTPUT = REPORTS / "preliminary" / "smoke"
TASKS = {}


def task(dataset):
    if dataset not in TASKS:
        TASKS[dataset] = Task(dataset)
    return TASKS[dataset]


def new_cell(dataset, mixer, tier=1, depth=1):
    return Cell(dataset, mixer, tier, depth, 101, tier, task(dataset).metadata["fingerprint"])


def check_math():
    u = torch.tensor([0., -1., 2., 1.5, 3.0], dtype=torch.float64, requires_grad=True)
    v = torch.tensor([0., 0.2, 2., 1.5, -2.0], dtype=torch.float64, requires_grad=True)
    torch.testing.assert_close(belief(u, v), torch.atanh(u.tanh() * v.tanh()))
    assert torch.autograd.gradcheck(belief, (u, v))
    for a, b in ((1000., 1000.), (1000., -1000.), (500., 600.), (500., -4.), (1000., 0.)):
        sa, sb = 2 * abs(a), 2 * abs(b)
        correction = math.log1p(math.exp(-(sa + sb))) - math.log1p(math.exp(-abs(sa - sb)))
        expected = math.copysign(0.5 * (min(sa, sb) + correction), a * b)
        value = belief(torch.tensor(a), torch.tensor(b))
        assert abs(float(value) - expected) < 8e-5
    messages = belief(torch.tensor([2., 8.], dtype=torch.float64),
                      torch.tensor([2., -0.5], dtype=torch.float64))
    answer = (1 + float(messages.sum().tanh())) / 2
    assert abs(answer - 0.90947) < 1e-5
    assert 2 * 2 + 8 * (-0.5) == 0
    return {"cancellation_example_posterior": answer}


def check_kernels():
    for kind, length, start in itertools.product("FGHIJ", (1, 9, 65), (0, -1)):
        start = start % length
        q, k, b = (torch.randn(2, length, 64, device=DEVICE, requires_grad=True) * 0.7 for _ in range(3))
        p = torch.randn(64, 64, device=DEVICE, requires_grad=True) * 0.6
        valid = torch.arange(length, device=DEVICE)[None, :] < torch.tensor([[length], [max(1, length - 3)]], device=DEVICE)
        expected = pair_reference(q, k, b, p, valid, kind, start)
        actual = PairSum.apply(q, k, b, p, valid, kind, start)
        torch.testing.assert_close(actual, expected, rtol=2e-4, atol=1.5e-5)
        upstream = torch.randn_like(expected)
        a = torch.autograd.grad(expected, (q, k, b, p), upstream, allow_unused=True)
        z = torch.autograd.grad(actual, (q, k, b, p), upstream, allow_unused=True)
        for left, right in zip(a, z):
            torch.testing.assert_close(left, right, rtol=2e-4, atol=2e-5)
    q = k = torch.zeros(1, 4, 64, device=DEVICE)
    b = torch.arange(1, 5, device=DEVICE).float()[None, :, None].expand_as(q).contiguous()
    p = torch.zeros((64, 64), device=DEVICE)
    p[0], p[1], p[2] = 2, 3, 5
    valid = torch.ones((1, 4), dtype=torch.bool, device=DEVICE)
    answer = PairSum.apply(q, k, b, p, valid, "F", 0)[0, :, 0]
    torch.testing.assert_close(answer, torch.tensor([0., 2., 7., 17.], device=DEVICE))
    return {"forward_backward_cases": 30, "checked_lags": [1, 2, 3, 64]}


def check_models():
    for kind, tier in itertools.product("ABCDEFGHIJ", (1, 2, 3)):
        model = Model(new_cell("shakespeare", kind, tier), task("shakespeare").vocab_size).to(DEVICE)
        inputs = torch.randint(1, task("shakespeare").vocab_size, (2, 8), device=DEVICE)
        longer = inputs.clone()
        longer[:, 4:] = torch.randint_like(longer[:, 4:], 1, task("shakespeare").vocab_size)
        valid = torch.ones_like(inputs, dtype=torch.bool)
        outputs, _, finite = model(inputs, valid)
        assert outputs.shape == (2, 8, 66) and bool(finite.item())
        other = model(longer, valid)[0]
        torch.testing.assert_close(outputs[:, :4], other[:, :4], rtol=2e-4, atol=2e-5)
        padded = valid.clone()
        padded[:, 4:] = False
        torch.testing.assert_close(model(inputs, padded)[0], model(longer, padded)[0])
        torch.testing.assert_close(outputs[:, :4], model(inputs[:, :4])[0], rtol=2e-4, atol=2e-5)
        outputs.square().mean().backward()
        assert all(bool(torch.isfinite(p.grad).all().item()) for p in model.parameters() if p.grad is not None)
        assert all(p.grad is not None for p in model.parameters())
    noise = task("noise")
    for kind in "ABCDEFGHIJ":
        model = Model(new_cell("noise", kind, 1), 1).to(DEVICE)
        inputs, labels, valid = [torch.as_tensor(a, device=DEVICE) for a in noise.sample(101, 11, 4)]
        scalar = model(inputs, valid)[0]
        sequence = model(inputs, valid, query_only=False)[0]
        assert scalar.shape == (4, 1, 1)
        torch.testing.assert_close(scalar, sequence[:, -1:], rtol=2e-4, atol=2e-5)
        torch.testing.assert_close(loss_sum(scalar, labels, valid, True), (scalar[:, 0, 0] - labels).square().sum())
    stories = task("stories")
    deep = Model(new_cell("stories", "J", 3, 8), stories.vocab_size).to(DEVICE)
    inputs, labels, valid = [torch.as_tensor(a, device=DEVICE) for a in stories.sample(101, 7, 4)]
    logits, _, finite = deep(inputs, valid)
    assert bool(finite.item())
    loss_sum(logits, labels, valid, False).backward()
    assert all(bool(torch.isfinite(p.grad).all().item()) for p in deep.parameters())
    assert len({id(block.mixer.q.weight) for block in deep.blocks}) == 8
    return {"mixer_tier_cases": 30, "query_only_cases": 10, "stress": "TinyStories J T3 depth 8"}


def check_data():
    versions = {dataset: task(dataset).metadata["fingerprint"] for dataset in DATASETS}
    planned = manifest("default", versions)
    assert len(manifest("full-grid", versions)) == 1200
    assert sum(cell.budget["updates"] for cell in planned) == 377_600
    shakespeare = task("shakespeare")
    stories = task("stories")
    example = np.arange(10)
    x, y, valid = supervised_window(example, 6, 6)
    np.testing.assert_equal(x[valid], [6, 7, 8])
    np.testing.assert_equal(y[valid], [7, 8, 9])
    for split in ("validation", "test"):
        window = next(shakespeare.eval_batches(split, 1))[0]
        np.testing.assert_equal(window[0][0], shakespeare.tokens[split][:64])
        np.testing.assert_equal(window[1][0], shakespeare.tokens[split][1:65])
        for story, start in stories.indices[split]:
            assert start % 64 == 0
            seq = stories.story(split, story)
            xx, yy, vv = supervised_window(seq, start)
            np.testing.assert_equal(xx[vv], seq[start:start + int(vv.sum())])
            np.testing.assert_equal(yy[vv], seq[start + 1:start + 1 + int(vv.sum())])
    ids = read_json(PROVENANCE / "story_split_ids.json")
    assert len(ids["train"]) == 50_000
    assert len(set(itertools.chain.from_iterable(ids.values()))) == sum(map(len, ids.values()))
    assert stories.metadata["vocab_size"] == 2048
    models = [Model(new_cell("noise", kind, 3), 1) for kind in "FGJ"]
    hashes = [tensor_hash(model.state_dict().items()) for model in models]
    assert len(set(hashes)) == 1
    shared = [Model(new_cell("noise", "J", tier), 1).blocks[0].mixer for tier in (1, 2, 3)]
    assert len({tensor_hash(mixer.state_dict().items()) for mixer in shared}) == 1
    batchhashes = [tensor_hash(enumerate(task(cell.dataset).sample(cell.seed, 0, cell.budget["batch"])))
                   for cell in planned if cell.dataset == "noise" and cell.tier == 1
                   and cell.mixer in "FGJ" and cell.seed == 101]
    assert len(set(batchhashes)) == 1
    for split in ("validation", "test"):
        assert task("noise").metadata["splits"][split]["0_4"]["inputs"] != task("noise").metadata["splits"][
            "test" if split == "validation" else "validation"]["0_4"]["inputs"]
    return {"default_runs": len(planned), "planned_updates": 377_600, "matched_initialization": hashes[0],
            "first_batch_hash": batchhashes[0]}


def check_oracle():
    draws = noise_sample(np.random.default_rng(929), 50000, 3)
    p, q, x = (draws[key] for key in ("p", "q", "observed"))
    assert abs((draws["first"] - p).mean()) < 0.004
    assert abs((draws["second"] - q).mean()) < 0.004
    assert (p < 0.5).any() and (p > 0.5).any()
    for example in range(64):
        probabilities = []
        for z in (-1, 1):
            likelihood = 0.0
            for intermediate in itertools.product((-1, 1), repeat=3):
                mass = 1.0
                for i, sign in enumerate(intermediate):
                    mass *= 1-p[example, i] if sign == z else p[example, i]
                    mass *= 1-q[example, i] if sign == x[example, i] else q[example, i]
                likelihood += mass
            probabilities.append(likelihood)
        posterior = (probabilities[1] - probabilities[0]) / sum(probabilities)
        assert abs(posterior - draws["posterior"][example]) < 2e-14
    direct = torch.from_numpy(0.5 * (np.log1p(-p) - np.log(p)))
    second = torch.from_numpy(0.5 * x * (np.log1p(-q) - np.log(q)))
    np.testing.assert_allclose(belief(direct, second).sum(1).tanh().numpy(), draws["posterior"], atol=2e-14)
    return {"enumerated_examples": 64, "flip_samples": 150000}


def check_learning():
    cell = new_cell("shakespeare", "J", 3)
    model = Model(cell, task("shakespeare").vocab_size).to(DEVICE)
    opt = make_optimizer(model, DEVICE)
    x, y, valid = (torch.as_tensor(a, device=DEVICE) for a in task("shakespeare").sample(101, 0, 4))
    history = []
    for _ in range(16):
        opt.zero_grad(set_to_none=True)
        loss = loss_sum(model(x, valid)[0], y, valid, False) / 256
        loss.backward()
        opt.step()
        history.append(float(loss.detach().item()))
    assert history[-1] < history[0] * 0.8, history
    return {"first_ce": history[0], "final_ce": history[-1]}


def check_resume():
    cell = new_cell("stories", "J", 3)
    smoke_checkpoints = ROOT / "checkpoints" / "smoke"
    trial = OUTPUT / str(time.time_ns())
    for label, stop in (("continuous", 4), ("resumed", 2), ("resumed", 4)):
        command = [
            sys.executable, "train.py", "--cell", json.dumps(cell.row()), "--microbatch", "16",
            "--report-root", str(trial / label), "--checkpoint-root", str(smoke_checkpoints / trial.name / label),
            "--overrides", json.dumps({"updates": 4, "stop_at": stop, "eval_limit": 8, "checkpoint_every": 1}),
        ]
        with (OUTPUT / "resume_worker.log").open("a") as stream:
            subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
    results = [read_json(trial / label / "runs" / cell.run_id / "result.json")
               for label in ("continuous", "resumed")]
    weights = [torch.load(ROOT / result["weights"], map_location="cpu", weights_only=True)["model"]
               for result in results]
    assert results[0]["actual_targets"] == results[1]["actual_targets"] == 8192
    assert results[0]["test"]["ce"] == results[1]["test"]["ce"]
    for key in weights[0]:
        torch.testing.assert_close(weights[0][key], weights[1][key], rtol=0, atol=0)
    return {"updates": 4, "interrupted_after": 2, "matched_weights": tensor_hash(weights[0].items())}


if __name__ == "__main__":
    configure(DEVICE, False)
    torch.manual_seed(777)
    results = {}
    for check in (check_math, check_kernels, check_models, check_data, check_oracle, check_learning, check_resume):
        started = time.monotonic()
        details = check()
        results[check.__name__] = {"status": "pass", "seconds": time.monotonic() - started, **details}
        save_json(OUTPUT / "checks.json", results)
        print(check.__name__, "pass", flush=True)
