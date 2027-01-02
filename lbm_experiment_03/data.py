"""Pinned corpus preparation, fixed evaluation banks, and paired training batches."""
import hashlib
import os
import shutil
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from protocol import CONFIG, DATA, REPORTS, file_hash, hash_bytes, read_json, save_json, stable_seed

PREP = DATA / "prepared"
PROVENANCE = REPORTS / "data"
VALID_SEED = CONFIG["validation_seed"]
TEST_SEED = CONFIG["test_seed"]
TRAIN_LENGTHS = (4, 8, 16, 32)
TEST_LENGTHS = (1, 2, 4, 8, 16, 32, 64)
SPECIALS = ("<pad>", "<unk>", "<bos>", "<eos>")
PAD, UNK, BOS, EOS = range(4)
BOUNDARY = "<|endoftext|>"


def array_hash(array):
    return hash_bytes(np.ascontiguousarray(array).tobytes())


def download(name, url):
    path = DATA / "raw" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        partial = path.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as stream:
            shutil.copyfileobj(response, stream, length=1 << 20)
        partial.replace(path)
    return path


def source_files(dataset):
    source = CONFIG["sources"][dataset]
    paths = {name: download(name, url) for name, url in source["urls"].items()}
    metadata = {"source": source, "files": {
        name: {"sha256": file_hash(path), "bytes": path.stat().st_size}
        for name, path in paths.items()
    }}
    return paths, metadata


def save_arrays(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.npz")
    np.savez(temporary, **arrays)
    temporary.replace(path)


def save_indices(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def noise_sample(rng, size, length, regime=None, oracle=True):
    if regime is None:
        regime = rng.integers(0, 2, size=size)
    else:
        regime = np.full(size, regime)
    low = np.where(regime[:, None] == 0, 0.01, 0.25)
    shape = (size, length)
    p = rng.uniform(low, 0.49, size=shape)
    q = rng.uniform(low, 0.49, size=shape)
    p = np.where(rng.random(shape) < 0.5, 1 - p, p)
    q = np.where(rng.random(shape) < 0.5, 1 - q, q)
    label = rng.choice([-1, 1], size=size)
    first = rng.random(shape) < p
    second = rng.random(shape) < q
    observed = label[:, None] * np.where(first, -1, 1) * np.where(second, -1, 1)
    inputs = np.zeros((size, length + 1, 3), dtype=np.float32)
    inputs[:, :-1, 0] = 0.5 * (np.log1p(-p) - np.log(p))
    inputs[:, :-1, 1] = 0.5 * observed * (np.log1p(-q) - np.log(q))
    inputs[:, -1, 2] = 1
    result = {"inputs": inputs, "labels": label.astype(np.float32)}
    if oracle:
        reliability = observed * (1 - 2 * p) * (1 - 2 * q)
        posterior = np.tanh(np.arctanh(reliability).sum(axis=1))
        conflicting = (reliability > 0).any(1) & (reliability < 0).any(1)
        result.update(posterior=posterior, conflicting=conflicting, p=p, q=q,
                      observed=observed, first=first, second=second)
    return result


def prepare_noise():
    metadata = {"features": ["j", "b", "query"], "vocab_size": 1, "splits": {}}
    for name, seed, count, lengths in (
        ("validation", VALID_SEED, 512, TRAIN_LENGTHS), ("test", TEST_SEED, 4096, TEST_LENGTHS),
    ):
        split = {}
        for regime in (0, 1):
            for length in lengths:
                rng = np.random.default_rng(stable_seed("noise", name, seed, regime, length))
                example = noise_sample(rng, count, length, regime)
                arrays = {key: example[key] for key in ("inputs", "labels", "posterior", "conflicting")}
                tag = f"{regime}_{length}"
                save_arrays(PREP / "noise" / f"{name}_{tag}.npz", **arrays)
                split[tag] = {"count": count, **{key: array_hash(arr) for key, arr in arrays.items()}}
        metadata["splits"][name] = split
    return metadata


def shakespeare_split(text):
    n = len(text)
    boundary = (0, 90 * n // 100, 95 * n // 100, n)
    return {name: text[boundary[i]:boundary[i + 1]]
            for i, name in enumerate(("train", "validation", "test"))}


def prepare_shakespeare():
    paths, metadata = source_files("shakespeare")
    text = paths["shakespeare.txt"].read_text(encoding="utf-8")
    splits = shakespeare_split(text)
    vocab = ["<unk>", *sorted(set(splits["train"]))]
    lookup = {character: i for i, character in enumerate(vocab)}
    metadata.update(vocabulary=vocab, vocab_size=len(vocab), specials=[0], splits={})
    arrays = {}
    for name, value in splits.items():
        tokens = np.fromiter((lookup.get(char, 0) for char in value), np.int16, count=len(value))
        arrays[name] = tokens
        windows = (len(tokens) - 1) // 64
        metadata["splits"][name] = {
            "characters": len(tokens), "sha256": hash_bytes(value.encode()), "tokens_sha256": array_hash(tokens),
            "unknown": int((tokens == 0).sum()), "evaluation_windows": windows if name != "train" else None,
            "dropped_targets": (len(tokens) - 1) % 64 if name != "train" else None,
        }
    save_arrays(PREP / "shakespeare" / "tokens.npz", **arrays)
    return metadata


def story_records(path: Path):
    lines = []
    with path.open(encoding="utf-8", newline=None) as stream:
        for line in stream:
            if line.strip() == BOUNDARY:
                story = "".join(lines).strip()
                if story:
                    yield story
                lines.clear()
            else:
                lines.append(line)
        story = "".join(lines).strip()
        if story:
            yield story


def select_stories(train, reserve):
    unique_reserve = {hash_bytes(text.encode()): text for text in story_records(reserve)}
    sorted_ids = sorted(unique_reserve)
    size = min(2000, len(sorted_ids) // 2)
    if size == 0:
        raise ValueError("Official reserve has fewer than two unique stories")
    validation = [(key, unique_reserve[key]) for key in sorted_ids[:size]]
    test = [(key, unique_reserve[key]) for key in sorted_ids[size:2 * size]]
    training = []
    seen = set(unique_reserve)
    for text in story_records(train):
        key = hash_bytes(text.encode())
        if key not in seen:
            training.append((key, text))
            seen.add(key)
        if len(training) == 50_000:
            break
    if len(training) != 50_000:
        raise ValueError(f"Expected 50,000 eligible training stories, found {len(training)}")
    return {"train": training, "validation": validation, "test": test}, sorted_ids


def fixed_indices(lengths, seed, max_windows, context=False):
    if context:
        counts = np.maximum(lengths - 64, 0)
        stride, first = 1, 64
    else:
        counts = (lengths - 1 + 63) // 64
        stride, first = 64, 0
    cumulative = counts.cumsum()
    total = int(cumulative[-1])
    rng = np.random.default_rng(seed)
    selection = np.sort(rng.choice(total, size=min(max_windows, total), replace=False))
    stories = np.searchsorted(cumulative, selection, side="right")
    offsets = selection - np.r_[0, cumulative][stories]
    return np.column_stack((stories, first + stride * offsets)).astype(np.int32)


def prepare_stories():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    paths, metadata = source_files("stories")
    splits, reserve_ids = select_stories(paths["TinyStories-train.txt"], paths["TinyStories-valid.txt"])
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    tokenizer = Tokenizer(models.BPE(unk_token=SPECIALS[UNK]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=2048, min_frequency=2, special_tokens=list(SPECIALS),
        initial_alphabet=sorted(pre_tokenizers.ByteLevel.alphabet()), show_progress=False,
    )
    tokenizer.train_from_iterator((story for _, story in splits["train"]), trainer, length=50_000)
    if tokenizer.get_vocab_size() != 2048:
        raise ValueError(f"Expected 2,048 tokenizer entries, got {tokenizer.get_vocab_size()}")
    PROVENANCE.mkdir(parents=True, exist_ok=True)
    tokenizer_path = PROVENANCE / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))
    metadata.update(vocab_size=2048, specials=list(range(len(SPECIALS))), splits={},
                    tokenizer_sha256=file_hash(tokenizer_path), story_boundary=BOUNDARY,
                    reserve_unique=len(reserve_ids),
                    reserve_sha256=hash_bytes(("\n".join(reserve_ids) + "\n").encode()))
    ids = {}
    indices = {}
    for name, records in splits.items():
        ids[name] = [story_id for story_id, _ in records]
        sequences = [
            np.array([BOS, *tokenizer.encode(text, add_special_tokens=False).ids, EOS], dtype=np.int16)
            for _, text in records
        ]
        offsets = np.r_[0, np.cumsum([len(seq) for seq in sequences])]
        lengths = np.diff(offsets)
        tokens = np.concatenate(sequences)
        if (tokens == UNK).any():
            raise ValueError("Byte-level BPE emitted an unknown token")
        save_arrays(PREP / "stories" / f"{name}.npz", tokens=tokens, offsets=offsets)
        metadata["splits"][name] = {
            "stories": len(records), "tokens_including_boundaries": len(tokens),
            "ids_sha256": hash_bytes(("\n".join(ids[name]) + "\n").encode()),
            "token_sha256": array_hash(tokens), "offset_sha256": array_hash(offsets),
            "min_tokens": int(lengths.min()), "median_tokens": float(np.median(lengths)),
            "max_tokens": int(lengths.max()),
            "inspected_records": [{"id": digest, "characters": len(text),
                                   "words": len(text.split()), "tokens": len(seq)}
                                  for (digest, text), seq in zip(records[:3], sequences[:3])],
        }
        if name != "train":
            seed, limit = (VALID_SEED, 1024) if name == "validation" else (TEST_SEED, 4096)
            indices[name] = fixed_indices(lengths, seed, limit)
            metadata["splits"][name]["window_count"] = len(indices[name])
            metadata["splits"][name]["window_sha256"] = array_hash(indices[name])
        if name == "test":
            indices["context"] = fixed_indices(lengths, stable_seed("context", TEST_SEED), 2048, context=True)
            metadata["splits"][name]["context_count"] = len(indices["context"])
            metadata["splits"][name]["context_sha256"] = array_hash(indices["context"])
    save_json(PROVENANCE / "story_split_ids.json", ids)
    save_indices(PROVENANCE / "story_windows.npz", **indices)
    return metadata


def prepare(dataset, force=False):
    path = PREP / dataset / "manifest.json"
    if path.exists() and not force:
        result = read_json(path)
        if result["version"] == CONFIG["preprocessing"]:
            save_json(PROVENANCE / f"{dataset}.json", result)
            return result
    prepare_task = {"noise": prepare_noise, "shakespeare": prepare_shakespeare, "stories": prepare_stories}
    result = prepare_task[dataset]()
    result.update(version=CONFIG["preprocessing"], validation_seed=VALID_SEED, test_seed=TEST_SEED,
                  training_seed_scheme="numpy.PCG64(sha256(JSON(dataset, seed, update)))")
    result["fingerprint"] = hash_bytes(__import__("json").dumps(result, sort_keys=True).encode())[:20]
    save_json(path, result)
    save_json(PROVENANCE / f"{dataset}.json", result)
    return result


def supervised_window(tokens, start, size=64, pad=PAD):
    window = np.full(size + 1, pad, dtype=np.int64)
    chunk = tokens[start:start + size + 1]
    window[:len(chunk)] = chunk
    return window[:-1], window[1:], np.arange(size) < len(chunk) - 1


def stack_windows(rows):
    return tuple(np.stack(column) for column in zip(*rows))


class Task:
    def __init__(self, dataset):
        self.dataset = dataset
        directory = PREP / dataset
        self.metadata = read_json(directory / "manifest.json")
        self.vocab_size = self.metadata["vocab_size"]
        self.specials = self.metadata.get("specials", [])
        if dataset == "shakespeare":
            with np.load(directory / "tokens.npz") as stream:
                self.tokens = dict(stream)
        if dataset == "stories":
            self.tokens, self.offsets = {}, {}
            for name in ("train", "validation", "test"):
                tokens = directory / f"{name}_tokens.npy"
                offsets = directory / f"{name}_offsets.npy"
                if tokens.exists() and offsets.exists():
                    self.tokens[name] = np.load(tokens, mmap_mode="r")
                    self.offsets[name] = np.load(offsets, mmap_mode="r")
                else:
                    with np.load(directory / f"{name}.npz") as stream:
                        self.tokens[name], self.offsets[name] = stream["tokens"], stream["offsets"]
            with np.load(PROVENANCE / "story_windows.npz") as stream:
                self.indices = dict(stream)
            self.starts = np.maximum(np.diff(self.offsets["train"]) - 64, 0).cumsum()
            self.start_offsets = np.r_[0, self.starts]
            self.frequencies = np.bincount(self.tokens["train"], minlength=self.vocab_size)
            self.stream_directory = directory
            self.streams = {}
            self.window_offsets = np.arange(65)
            self.training_valid = np.ones((CONFIG["tasks"]["stories"]["batch"], 64), dtype=bool)

    def story(self, split, index):
        offsets = self.offsets[split]
        return self.tokens[split][offsets[index]:offsets[index + 1]]

    def story_choices(self, seed, step, batch):
        rng = np.random.default_rng(stable_seed(self.dataset, seed, step))
        return rng.integers(0, self.starts[-1], size=batch)

    def ordered_choices(self, seed, step, batch):
        if seed not in self.streams:
            path = self.stream_directory / f"stream_{seed}.npy"
            self.streams[seed] = np.load(path, mmap_mode="r") if path.is_file() else None
        stream = self.streams[seed]
        if stream is not None and step < len(stream) and batch == stream.shape[1]:
            return stream[step]
        return self.story_choices(seed, step, batch)

    def sample(self, seed, step, batch, *, indices=None):
        if self.dataset == "noise":
            rng = np.random.default_rng(stable_seed(self.dataset, seed, step))
            length = int(rng.choice(TRAIN_LENGTHS))
            sample = noise_sample(rng, batch, length, oracle=False)
            return sample["inputs"], sample["labels"], np.ones((batch, length + 1), dtype=bool)
        if self.dataset == "shakespeare":
            rng = np.random.default_rng(stable_seed(self.dataset, seed, step))
            tokens = self.tokens["train"]
            starts = rng.integers(0, len(tokens) - 64, size=batch)
            return stack_windows(supervised_window(tokens, start) for start in starts)
        chosen = self.ordered_choices(seed, step, batch) if indices is None else indices
        stories = np.searchsorted(self.starts, chosen, side="right")
        offsets = chosen - self.start_offsets[stories] + self.offsets["train"][stories]
        windows = self.tokens["train"][offsets[:, None] + self.window_offsets].astype(np.int64)
        valid = self.training_valid if batch == len(self.training_valid) else np.ones((batch, 64), dtype=bool)
        return windows[:, :-1].copy(), windows[:, 1:].copy(), valid

    def eval_batches(self, split, batch, limit=None):
        if self.dataset == "noise":
            lengths = TRAIN_LENGTHS if split == "validation" else TEST_LENGTHS
            for regime in (0, 1):
                for length in lengths:
                    path = PREP / "noise" / f"{split}_{regime}_{length}.npz"
                    with np.load(path) as stream:
                        group = dict(stream)
                    count = len(group["labels"]) if limit is None else min(limit, len(group["labels"]))
                    for off in range(0, count, batch):
                        subset = {key: value[off:min(off + batch, count)] for key, value in group.items()}
                        x, y = subset["inputs"], subset["labels"]
                        meta = {key: subset[key] for key in ("posterior", "conflicting")}
                        meta.update(regime=regime, length=length, offset=off)
                        yield (x, y, np.ones(x.shape[:2], dtype=bool)), meta
            return
        if self.dataset == "shakespeare":
            tokens = self.tokens[split]
            starts = np.arange((len(tokens) - 1) // 64) * 64
            if limit is not None:
                starts = starts[:limit]
            for off in range(0, len(starts), batch):
                yield stack_windows(supervised_window(tokens, start) for start in starts[off:off + batch]), {}
            return
        selection = self.indices[split]
        if limit is not None:
            selection = selection[:limit]
        for off in range(0, len(selection), batch):
            yield stack_windows(supervised_window(self.story(split, story), start)
                                for story, start in selection[off:off + batch]), {}

    def context_batches(self, context, batch, limit=None):
        selected = self.indices["context"]
        if limit is not None:
            selected = selected[:limit]
        for off in range(0, len(selected), batch):
            rows = [self.story("test", story)[target - context:target + 1]
                    for story, target in selected[off:off + batch]]
            tokens = np.stack(rows).astype(np.int64)
            yield tokens[:, :-1], tokens[:, -1]


def to_device(batch, device):
    return tuple(torch.as_tensor(value, device=device) for value in batch)
