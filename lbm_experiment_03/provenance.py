"""Validate TinyStories artifacts and record paired, memory-mapped streams."""
import json

import numpy as np

from data import PREP, PROVENANCE, Task, array_hash
from protocol import CONFIG, file_hash, hash_bytes, read_json, save_json

DIRECTORY = PREP / "stories"
STREAMS = PROVENANCE / "streams.json"


def save_array(path, data):
    temporary = path.with_suffix(".new")
    with temporary.open("wb") as stream:
        np.save(stream, data, allow_pickle=False)
    temporary.replace(path)


def verify_data():
    from train import tensor_hash

    metadata = read_json(DIRECTORY / "manifest.json")
    fingerprint = metadata.pop("fingerprint")
    assert hash_bytes(json.dumps(metadata, sort_keys=True).encode())[:20] == fingerprint
    assert file_hash(PROVENANCE / "tokenizer.json") == metadata["tokenizer_sha256"]
    split_ids = read_json(PROVENANCE / "story_split_ids.json")
    for name, summary in metadata["splits"].items():
        assert hash_bytes(("\n".join(split_ids[name]) + "\n").encode()) == summary["ids_sha256"]
        with np.load(DIRECTORY / f"{name}.npz") as data:
            for key, digest in (("tokens", "token_sha256"), ("offsets", "offset_sha256")):
                values = data[key]
                assert array_hash(values) == summary[digest], (name, key)
                mapped = DIRECTORY / f"{name}_{key}.npy"
                if not mapped.exists() or array_hash(np.load(mapped, mmap_mode="r")) != summary[digest]:
                    save_array(mapped, values)
    with np.load(PROVENANCE / "story_windows.npz") as indices:
        for split in ("validation", "test"):
            assert array_hash(indices[split]) == metadata["splits"][split]["window_sha256"]
        assert array_hash(indices["context"]) == metadata["splits"]["test"]["context_sha256"]
    task = Task("stories")
    expected = read_json(PROVENANCE / "historical_batches.json")
    budgets = (CONFIG["tasks"]["stories"]["updates"], CONFIG["long_updates"])
    batch = CONFIG["tasks"]["stories"]["batch"]
    streams = {}
    for seed in CONFIG["seeds"]:
        ordered = np.stack([task.story_choices(seed, step, batch) for step in range(max(budgets))])
        path = DIRECTORY / f"stream_{seed}.npy"
        if not path.is_file() or not np.array_equal(np.load(path, mmap_mode="r"), ordered):
            save_array(path, ordered)
        first_batch = tensor_hash(enumerate(task.sample(seed, 0, batch)))
        previous = expected["first_batch_sha256"].get(str(seed))
        if fingerprint == expected["data_version"] and previous and previous != first_batch:
            raise ValueError(f"Historical first batch mismatch for seed {seed}")
        streams[str(seed)] = {"first_batch_sha256": first_batch, "historical_match": first_batch == previous,
                             "ordered_index_sha256": {str(size): array_hash(ordered[:size]) for size in budgets}}
    result = {"data_version": fingerprint, "historical_data_version": expected["data_version"],
              "same_data_version": fingerprint == expected["data_version"], "batch": batch, "seeds": streams,
              "index_definition": "Row-major int64 flat valid training starts by update and example",
              "probe_windows": CONFIG["mechanism_probe_windows"],
              "probe_window_sha256": array_hash(task.indices["validation"][:CONFIG["mechanism_probe_windows"]])}
    save_json(STREAMS, result)
    return result


def stream_hashes(seed, updates):
    return read_json(STREAMS)["seeds"][str(seed)]["ordered_index_sha256"].get(str(updates))
