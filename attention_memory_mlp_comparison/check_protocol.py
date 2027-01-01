import math
import tempfile
from pathlib import Path

import torch
from torch.nn import functional as F

from models import configure_cuda, generate_data, make_model, tensor_hash
from sweep import prepare_data
from worker import Writer, get_config


def check_attention(config, keys):
    model = make_model(config, "ATTN", 0).cuda()
    params = tuple(model.parameters())
    for n in (1, 5, 17):
        prefix = keys[:n]
        target = torch.tensor([3], device=keys.device)
        q, k, v = model.states(prefix)
        explicit = torch.cat([
            ((q[i:i + 1] @ k[:i + 1].T) / math.sqrt(8)).softmax(-1) @ v[:i + 1]
            for i in range(n)
        ])
        causal = model(prefix)
        torch.testing.assert_close(causal, explicit, atol=2e-6, rtol=2e-6)
        padded = torch.zeros_like(keys)
        padded[:n] = prefix
        latest = model.latest(padded, prefix[-1:], torch.arange(len(keys), device=keys.device) < n)
        torch.testing.assert_close(latest, causal[-1:], atol=2e-6, rtol=2e-6)
        gradients = torch.autograd.grad(F.cross_entropy(causal[-1:], target), params)
        latest_gradients = torch.autograd.grad(F.cross_entropy(latest, target), params)
        for actual, expected in zip(latest_gradients, gradients):
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(model(keys)[:n], causal, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(model(prefix, full=True)[-1], causal[-1], atol=2e-6, rtol=2e-6)


def check_mlp(config, keys):
    for name, spec in config["architectures"].items():
        model = make_model(config, name, 1).cuda()
        assert all(p.dtype == torch.float32 and p.requires_grad for p in model.parameters())
        if name == "ATTN":
            continue
        x = keys[:8]
        w = model.weights
        reference = x @ w[0]
        for layer in w[1:-1]:
            activated = torch.maximum(reference, torch.zeros_like(reference)) @ layer
            reference = (
                (reference + activated) / math.sqrt(2) if spec["family"] == "residual" else activated
            )
        torch.testing.assert_close(model(x), reference.clamp_min(0) @ w[-1])
        torch.testing.assert_close(model(x), torch.cat([model(row[None]) for row in x]))
        if spec["family"] == "residual":
            plain = make_model(config, name.replace("RES", "MLP"), 1).cuda()
            assert tensor_hash(*plain.parameters()) == tensor_hash(*model.parameters())
            assert all(a.data_ptr() != b.data_ptr() for a, b in zip(plain.parameters(), model.parameters()))


def check_writer(config, keys, labels, name):
    trained = make_model(config, name, 0).cuda()
    reference = make_model(config, name, 0).cuda()
    optimizer = torch.optim.Adam(trained.parameters(), capturable=True, foreach=False, **config["adam"])
    eager = torch.optim.Adam(reference.parameters(), capturable=True, foreach=False, **config["adam"])
    writer = Writer(trained, optimizer, keys)
    padded = torch.zeros_like(keys)
    indices = torch.arange(len(keys), device=keys.device)
    total = 0
    for n in range(1, 5):
        target = labels[n - 1:n]
        # Changing earlier labels cannot change a forward pass or the current target.
        other_labels = labels.clone()
        other_labels[:n - 1] = (other_labels[:n - 1] + 1) % config["classes"]
        assert torch.equal(other_labels[n - 1:n], target)
        writer.reveal(n - 1, keys[n - 1:n], target.item())
        padded[n - 1:n] = keys[n - 1:n]

        def current_logits():
            current = keys[n - 1:n]
            if name == "ATTN":
                return reference.latest(padded, current, indices < n)
            return reference(current)

        for _ in range(8):
            eager.zero_grad(set_to_none=True)
            F.cross_entropy(current_logits(), target).backward()
            eager.step()
            probability, prediction, *_ = writer.update()
            total += 1
            with torch.no_grad():
                logits = current_logits()[-1]
                assert abs(probability - logits.softmax(-1)[target].item()) < 2e-6
                assert prediction == logits.argmax().item()
            for a, b in zip(trained.parameters(), reference.parameters()):
                torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)
                assert optimizer.state[a]["step"].item() == total
        if n == 2:
            writer = Writer(trained, optimizer, keys, completed=n)


if __name__ == "__main__":
    config = get_config()
    configure_cuda(config["device"])
    with tempfile.TemporaryDirectory() as folder:
        prepare_data(Path(folder), config, config["seeds"])
        prepare_data(Path(folder), config, config["seeds"])
    keys, labels = generate_data(config, 0)
    keys, labels = keys.cuda(), labels.cuda()
    check_attention(config, keys)
    check_mlp(config, keys)
    for name in ("ATTN", "MLP1", "RES7"):
        check_writer(config, keys, labels, name)
    print("Passed CUDA causal, masked latest output/gradient, context isolation, MLP formula, "
          "parameter pairing, Adam post-update and graph resume checks.")
