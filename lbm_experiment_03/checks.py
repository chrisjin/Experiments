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

from data import PREP, PROVENANCE, Task, supervised_window
from metrics import loss_sum
from models import Model, belief, pair_reference
from diagnostics import ablated
from pair_kernel import PairSum
from protocol import Cell, CONFIG, LAYOUTS, REPORTS, ROOT, manifest, read_json, save_json
from train import configure, make_optimizer, tensor_hash

DEVICE = torch.device("cuda")
OUTPUT = REPORTS / "preliminary" / "smoke"
TASKS = {}


def task(dataset):
    if dataset not in TASKS:
        TASKS[dataset] = Task(dataset)
    return TASKS[dataset]


def new_cell(layout):
    return Cell("stories", layout, 3, 8, 101, task("stories").metadata["fingerprint"])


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
    for kind, length, start in itertools.product(("H", "J"), (1, 9, 64), (0, -1)):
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
    answer = PairSum.apply(q, k, b, p, valid, "H", 0)[0, :, 0]
    expected = torch.stack((b.new_tensor(0), belief(p[0, 0], b[0, 0, 0]),
                            belief(p[1, 0], b[0, 0, 0]) + belief(p[0, 0], b[0, 1, 0]),
                            belief(p[2, 0], b[0, 0, 0]) + belief(p[1, 0], b[0, 1, 0])
                            + belief(p[0, 0], b[0, 2, 0])))
    torch.testing.assert_close(answer, expected)
    return {"forward_backward_cases": 12, "max_valid_lag": 63}


def check_models():
    expected = CONFIG["expected_parameters"]
    for layout in LAYOUTS:
        model = Model(new_cell(layout), 2048).to(DEVICE)
        count = model.parameter_counts()["total"]
        assert count == expected[layout], (layout, count)
        assert len({parameter.data_ptr() for parameter in model.parameters()}) == len(list(model.parameters()))
        for code, block in zip(model.mixer_codes, model.blocks, strict=True):
            if code == "H":
                assert not hasattr(block.mixer, "q") and not hasattr(block.mixer, "k")
        inputs = torch.randint(4, 2048, (2, 8), device=DEVICE)
        changed = inputs.clone()
        changed[:, 4:] = torch.randint_like(changed[:, 4:], 4, 2048)
        valid = torch.ones_like(inputs, dtype=torch.bool)
        outputs, _, finite = model(inputs, valid)
        assert outputs.shape == (2, 8, 2048) and bool(finite.item())
        torch.testing.assert_close(outputs[:, :4], model(changed, valid)[0][:, :4], rtol=2e-4, atol=2e-5)
        padded = valid.clone()
        padded[:, 4:] = False
        torch.testing.assert_close(model(inputs, padded)[0], model(changed, padded)[0])
        torch.testing.assert_close(outputs[:, :4], model(inputs[:, :4])[0], rtol=3e-4, atol=5e-5)
        torch.testing.assert_close(outputs[:, -1:], model(inputs, query_only=True)[0], rtol=3e-4, atol=5e-5)
        outputs.square().mean().backward()
        assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters())
        assert len({id(block.mixer) for block in model.blocks}) == 8
        optimizer = make_optimizer(model, DEVICE)
        decay = {id(parameter) for parameter in optimizer.param_groups[0]["params"]}
        for name, parameter in model.named_parameters():
            qualifies = name.endswith(".weight") and not any(term in name for term in ("encoder", "absolute", "norm"))
            qualifies |= ".gru.weight" in name
            assert (id(parameter) in decay) == qualifies, name
        if "GR" in model.mixer_codes:
            torch.testing.assert_close(outputs[:1], model(inputs[:1], valid[:1])[0], rtol=3e-4, atol=5e-5)
    return {"model_cases": len(LAYOUTS), "parameters_by_layout": expected}


def check_gates():
    x = torch.randn(2, 7, 64, device=DEVICE)
    valid = torch.ones(2, 7, dtype=torch.bool, device=DEVICE)
    layouts = {layout: Model(new_cell(layout), 2048).to(DEVICE) for layout in LAYOUTS}
    shared = layouts["C"].state_dict()
    inputs = torch.randint(4, 2048, (2, 7), device=DEVICE)
    for layout, model in layouts.items():
        state = model.state_dict()
        for name, value in shared.items():
            if ".mixer." not in name or name in state:
                torch.testing.assert_close(value, state[name], rtol=0, atol=0)
        if layout in "CDEFG":
            torch.testing.assert_close(layouts["C"](inputs)[0], model(inputs)[0], atol=1e-6, rtol=1e-6)
    mixer = layouts["D"].blocks[0].mixer
    assert torch.count_nonzero(mixer.q.weight) and torch.count_nonzero(mixer.k.weight)
    assert not torch.count_nonzero(mixer.alpha)
    direct = mixer.a(x[:, :1])
    torch.testing.assert_close(mixer(x[:, :1], valid[:, :1], 0)[0], mixer.o(direct.tanh()))
    mixer.alpha.data.zero_()
    optimizer = make_optimizer(layouts["D"], DEVICE)
    target = torch.randn_like(x)
    (mixer(x, valid, 0)[0] * target).mean().backward()
    assert torch.count_nonzero(mixer.q.weight.grad) == torch.count_nonzero(mixer.k.weight.grad) == 0
    alpha_first = float(mixer.alpha.grad.norm())
    assert alpha_first > 0
    optimizer.step()
    assert torch.count_nonzero(mixer.alpha)
    optimizer.zero_grad(set_to_none=True)
    (mixer(x, valid, 0)[0] * target).mean().backward()
    q_norm, k_norm = float(mixer.q.weight.grad.norm()), float(mixer.k.weight.grad.norm())
    assert min(q_norm, k_norm) > 0
    return {"initial_alpha_gradient_l2": alpha_first, "later_q_gradient_l2": q_norm, "later_k_gradient_l2": k_norm,
            "matrix_weight_decay": 0.01, "gate_weight_decay": 0.0}


def check_data():
    from provenance import verify_data

    stories = task("stories")
    metadata = verify_data()
    versions = {"stories": metadata["data_version"]}
    planned = manifest(versions)
    assert sum(cell.budget["updates"] for cell in planned) == 245_760
    ids = read_json(PROVENANCE / "story_split_ids.json")
    assert len(ids["train"]) == 50_000
    assert len(set(itertools.chain.from_iterable(ids.values()))) == sum(map(len, ids.values()))
    counts = {}
    for split in ("validation", "test"):
        counts[split] = 0
        for story, start in stories.indices[split]:
            assert start % 64 == 0
            tokens = stories.story(split, story)
            x, y, valid = supervised_window(tokens, start)
            count = int(valid.sum())
            np.testing.assert_equal(x[valid], tokens[start:start + count])
            np.testing.assert_equal(y[valid], tokens[start + 1:start + 1 + count])
            counts[split] += count
    for seed in (101, 202, 303, 404, 505):
        for step in (0, 1, 255, 4095):
            chosen = stories.story_choices(seed, step, 32)
            np.testing.assert_equal(stories.ordered_choices(seed, step, 32), chosen)
            chosen_stories = np.searchsorted(stories.starts, chosen, side="right")
            offsets = chosen - stories.start_offsets[chosen_stories]
            expected = np.stack([supervised_window(stories.story("train", example), offset)[1]
                                 for example, offset in zip(chosen_stories, offsets)])
            np.testing.assert_equal(stories.sample(seed, step, 32)[1], expected)
    assert counts["test"] == 231715
    assert len(stories.indices["context"]) == 2048
    return {"default_runs": len(planned), "planned_updates": 245_760, "evaluation_targets": counts,
            "matched_historical_seeds": sum(row["historical_match"] for row in metadata["seeds"].values())}


def check_learning():
    cell = new_cell("D")
    model = Model(cell, task("stories").vocab_size).to(DEVICE)
    opt = make_optimizer(model, DEVICE)
    x, y, valid = (torch.as_tensor(a, device=DEVICE) for a in task("stories").sample(101, 0, 4))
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
    cell = new_cell("D")
    smoke_checkpoints = ROOT / "checkpoints" / "smoke"
    trial = OUTPUT / "work" / str(time.time_ns())
    trial.mkdir(parents=True)
    for label, stop in (("continuous", 4), ("resumed", 2), ("resumed", 4)):
        command = [
            sys.executable, "train.py", "--cell", json.dumps(cell.row()), "--microbatch", "16",
            "--report-root", str(trial / label), "--checkpoint-root", str(smoke_checkpoints / trial.name / label),
            "--overrides", json.dumps({"updates": 4, "stop_at": stop, "eval_limit": 8, "checkpoint_every": 1}),
        ]
        with (trial / "resume_worker.log").open("a") as stream:
            subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
    results = [read_json(trial / label / "runs" / cell.run_id / "result.json")
               for label in ("continuous", "resumed")]
    weights = [torch.load(ROOT / result["weights"], map_location="cpu", weights_only=True)["model"]
               for result in results]
    assert results[0]["actual_targets"] == results[1]["actual_targets"] == 8192
    assert results[0]["test"]["ce"] == results[1]["test"]["ce"]
    for key in weights[0]:
        torch.testing.assert_close(weights[0][key], weights[1][key], rtol=0, atol=0)
    for result in results:
        assert result["optimizer_counters"] == [4]
    from report import generate

    output = trial / "report"
    generated = generate(results[:1], output, package=True)
    assert generated["runs_verified"] == 1
    assert (output / "lbm_experiment_03_results.zip").is_file()
    return {"report_and_zip_verified": True, "updates": 4, "interrupted_after": 2, "matched_weights": tensor_hash(weights[0].items())}


def check_interventions():
    model = Model(new_cell("D"), 2048).to(DEVICE).eval()
    mixer = model.blocks[0].mixer
    with torch.no_grad():
        mixer.alpha.normal_(std=0.3)
        mixer.positions.normal_(std=0.3)
        inputs = torch.randn(2, 7, 64, device=DEVICE)
        valid = torch.ones(2, 7, device=DEVICE, dtype=torch.bool)
        x = torch.nn.functional.normalize(inputs, dim=-1)
        a, b, q, k = (getattr(mixer, name)(x) for name in ("a", "b", "q", "k"))
        state = tensor_hash(model.state_dict().items())
        for term, horizon in ((None, None), ("content", None), ("position", None),
                              ("atanh_bypass", None), ("message_horizon", 2), ("position_horizon", 2)):
            expected = []
            for t in range(7):
                total = torch.zeros_like(a[:, t])
                for index in range(t):
                    lag = t - index
                    if term == "message_horizon" and lag > horizon:
                        continue
                    include_position = term != "position" and (term != "position_horizon" or lag <= horizon)
                    pos = mixer.positions[lag - 1] if include_position else 0
                    gated = mixer.alpha * q[:, t] * k[:, index] if term != "content" else torch.zeros_like(total)
                    relation = pos + gated
                    bounded = relation.tanh() * b[:, index].tanh()
                    total = total + (bounded if term == "atanh_bypass" else bounded.atanh())
                expected.append(mixer.o((a[:, t] + total).tanh()))
            with ablated(model, (1,), term, horizon):
                torch.testing.assert_close(mixer(x, valid, 0)[0], torch.stack(expected, dim=1), atol=1e-5, rtol=1e-4)
        assert state == tensor_hash(model.state_dict().items())
        assert mixer.intervention is mixer.position_horizon is mixer.message_horizon is None
    return {"manual_modes": 6, "unchanged_weights": True}


def check_microbatch():
    cell = new_cell("E")
    x, y, valid = (torch.as_tensor(a, device=DEVICE) for a in task("stories").sample(101, 0, 4))
    models = [Model(cell, 2048).to(DEVICE) for _ in range(2)]
    for chunk, model in zip((4, 2), models, strict=True):
        for x_part, y_part, mask in zip(x.split(chunk), y.split(chunk), valid.split(chunk), strict=True):
            (loss_sum(model(x_part, mask, fully_valid=True)[0], y_part, mask, False) / valid.sum()).backward()
    for full, split in zip(models[0].parameters(), models[1].parameters(), strict=True):
        torch.testing.assert_close(full.grad, split.grad, rtol=5e-4, atol=2e-6)
    return {"effective_targets": 256, "microbatch_sizes": [4, 2]}


if __name__ == "__main__":
    configure(DEVICE, False)
    torch.manual_seed(777)
    results = {}
    for check in (check_math, check_kernels, check_models, check_gates, check_data, check_learning, check_interventions, check_microbatch, check_resume):
        started = time.monotonic()
        details = check()
        results[check.__name__] = {"status": "pass", "seconds": time.monotonic() - started, **details}
        save_json(OUTPUT / "checks.json", results)
        print(check.__name__, "pass", flush=True)
