import argparse
import csv
import datetime as dt
import io
import json
import math
import sqlite3
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from figures import make_figures
from models import generate_data, init_seed, make_model, tensor_hash
from worker import ROOT, get_config, unpack

RECALL_METRICS = ("m", "m_adj", "recall", "ce", "eta_m", "eta_ce")
DEPTH_PAIRS = [(f"RES{n}", f"MLP{n}") for n in (2, 3, 4, 7)]
PRIMARY = "causal_or_independent"
FULL = "full_visibility"


def save_csv(path, rows):
    rows = list(rows)
    with path.open("w", newline="") as stream:
        if rows:
            columns = list(dict.fromkeys(key for row in rows for key in row))
            writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def stat_fields(name, values):
    return {
        f"{name}_mean": statistics.mean(values) if values else None,
        f"{name}_sd": statistics.stdev(values) if len(values) > 1 else None,
    }


def audit_metric(metrics, packed, previous, n, params):
    history = unpack(packed, n)
    count = int(history.sum())
    adjusted = (16 * count - n) / 15
    expected = {
        "m": count, "m_adj": adjusted, "recall": count / n,
        "eta_m": 1000 * adjusted / params,
        "eta_ce": n * (4 - metrics["ce"] / math.log(2)) / params,
        "forgotten": int((previous & ~history[:-1]).sum()),
        "recovered": int((~previous & history[:-1]).sum()),
    }
    if n > 1:
        expected["old_recall"] = float(history[:-1].mean())
    else:
        assert metrics["old_recall"] is None
    assert all(math.isclose(metrics[k], value) for k, value in expected.items())
    assert 0 <= metrics["ties"] <= n and metrics["ce"] >= 0
    return history


def read_trajectory(path, config, architecture, seed, data_hash, labels, limit):
    if not path.exists():
        return [], [], [], {}
    model = make_model(config, architecture, seed)
    spec = config["architectures"][architecture]
    params = spec["parameters"]
    expected_init = tensor_hash(*model.parameters())
    has_full = architecture == "ATTN" and config["full_visibility"]
    metrics, writes, age = [], [], []
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        assert db.execute("PRAGMA quick_check").fetchone()[0] == "ok"
        meta = {key: json.loads(value) for key, value in db.execute("SELECT key, value FROM metadata")}
        assert (meta["architecture"], meta["seed"], meta["data_hash"], meta["init_hash"]) == (
            architecture, seed, data_hash, expected_init
        )
        assert meta["config"] == config and meta["limit"] == limit
        assert meta["init_seed"] == init_seed(config, spec, seed)
        cumulative = 0
        previous = {PRIMARY: np.zeros(0, dtype=bool), FULL: np.zeros(0, dtype=bool)}
        counts = defaultdict(lambda: [0, 0])
        key_fields = {"architecture": architecture, "seed": seed, "parameters": params}
        edges = config["age_edges"]
        threshold = float(np.float32(config["gate_probability"]))
        for index, record in enumerate(db.execute("SELECT * FROM writes ORDER BY n"), 1):
            n = record["n"]
            assert n == index
            item = json.loads(record["metrics"])
            cumulative += item["updates"]
            assert item["cumulative_updates"] == cumulative
            assert 1 <= item["updates"] <= config["max_updates_per_write"]
            assert item["target"] == labels[n - 1].item()
            passed = item["post_prediction"] == item["target"] and item["post_probability"] >= threshold
            assert passed == item["gate_passed"]
            if passed:
                assert item["gate_probability"] == item["post_probability"]
            else:
                assert item["gate_probability"] is None and item["updates"] == config["max_updates_per_write"]
            writes.append(key_fields | {"n": n} | {key: val for key, val in item.items() if key not in ("primary", "full")})
            modes = [(PRIMARY, item["primary"], record["correct"])]
            if has_full:
                modes.append((FULL, item["full"], record["full_correct"]))
            else:
                assert item["full"] is None and record["full_correct"] is None
            for mode, detail, packed in modes:
                history = audit_metric(detail, packed, previous[mode], n, params)
                previous[mode] = history
                metrics.append(key_fields | {"mode": mode, "n": n} | detail)
                if mode == PRIMARY and passed and not item["post_tie"]:
                    assert history[-1], (architecture, seed, n)
                by_age = history[::-1]
                for low, high in zip(edges, edges[1:]):
                    values = by_age[low:high]
                    counts[mode, low, high][0] += int(values.sum())
                    counts[mode, low, high][1] += len(values)
        if writes:
            n, state = db.execute("SELECT n, state FROM checkpoint").fetchone()
            checkpoint = torch.load(io.BytesIO(state), weights_only=True, map_location="cpu")
            steps = [entry["step"].item() for entry in checkpoint["optimizer"]["state"].values()]
            assert n == len(writes) and checkpoint["updates"] == cumulative
            assert len(steps) == len(list(model.parameters())) and set(steps) == {cumulative}
            assert all(t.isfinite().all() for t in checkpoint["model"].values())
        meta["errors"] = [dict(row) for row in db.execute("SELECT * FROM errors")]
        for mode in {row["mode"] for row in metrics}:
            assert sum(v[1] for key, v in counts.items() if key[0] == mode) == len(writes) * (len(writes) + 1) // 2
        for (mode, low, high), (correct, total) in counts.items():
            if total:
                age.append(key_fields | {
                    "mode": mode, "age_start": low, "age_end_exclusive": high, "correct": correct,
                    "observations": total, "recall": correct / total,
                })
    return metrics, writes, age, meta


def make_summaries(config, trajectories, write_groups):
    checkpoint_groups, result_groups = defaultdict(list), defaultdict(list)
    endpoints = []
    for (architecture, seed, mode), rows in trajectories.items():
        for row in rows:
            checkpoint_groups[architecture, mode, row["n"]].append(row)
        if not rows:
            continue
        writes = write_groups[architecture, seed]
        total = len(rows)
        tail = rows[config["tail_start"] - 1:] if total == config["max_items"] else []
        endpoint = {
            "architecture": architecture, "seed": seed, "mode": mode, "checkpoints": total,
            "gate_success": statistics.mean(row["gate_passed"] for row in writes),
            "mean_updates": statistics.mean(row["updates"] for row in writes),
        }
        for label, threshold in (("c100", 1), ("c95", .95)):
            first = next((row["n"] - 1 for row in rows if row["recall"] < threshold), None)
            endpoint[label] = total if first is None else first
            endpoint[f"{label}_right_censored"] = first is None
        if tail:
            for metric in RECALL_METRICS:
                endpoint[f"tail_{metric}"] = statistics.mean(row[metric] for row in tail)
                endpoint[f"final_{metric}"] = rows[-1][metric]
            wrong = sum(row["n"] - row["m"] for row in tail)
            endpoint["tail_wrong_prediction_confidence"] = (
                sum(row["wrong_confidence_sum"] for row in tail) / wrong if wrong else None
            )
            for metric in ("m", "m_adj"):
                before, after = partition_late_interval(tail, config["tail_second_half_start"])
                first = statistics.mean(row[metric] for row in before)
                second = statistics.mean(row[metric] for row in after)
                endpoint[f"late_first_{metric}"] = first
                endpoint[f"late_second_{metric}"] = second
                endpoint[f"plateau_{metric}"] = abs(first - second) <= max(1, .05 * abs(endpoint[f"tail_{metric}"]))
            result_groups[architecture, mode].append(endpoint)
        endpoints.append(endpoint)
    summary = []
    for (architecture, mode, n), group in sorted(checkpoint_groups.items()):
        record = {"architecture": architecture, "mode": mode, "summary_type": "checkpoint", "n": n, "seeds": len(group)}
        for metric in RECALL_METRICS:
            record.update(stat_fields(metric, [row[metric] for row in group]))
        summary.append(record)
    for (architecture, mode), group in sorted(result_groups.items()):
        for kind in ("tail", "final"):
            record = {"architecture": architecture, "mode": mode, "summary_type": kind,
                      "n": config["max_items"] if kind == "final" else None, "seeds": len(group)}
            for metric in RECALL_METRICS:
                record.update(stat_fields(metric, [row[f"{kind}_{metric}"] for row in group]))
            summary.append(record)
    return endpoints, summary


def partition_late_interval(tail, boundary):
    return [row for row in tail if row["n"] < boundary], [row for row in tail if row["n"] >= boundary]


def make_contrasts(config, endpoints):
    eligible = {
        (row["architecture"], row["seed"]): row for row in endpoints if row["mode"] == PRIMARY and "tail_eta_m" in row
    }
    plain = ["MLP1", "MLP2", "MLP3", "MLP4", "MLP7"]
    residual = ["RES2", "RES3", "RES4", "RES7"]
    comparisons = [(name, "ATTN") for name in config["architectures"] if name != "ATTN"] + DEPTH_PAIRS
    for sequence in (plain, residual):
        comparisons.extend(zip(sequence[1:], sequence))
    rows = []
    for left, right in comparisons:
        for metric in ("tail_eta_m", "tail_eta_ce", "final_eta_m", "final_eta_ce"):
            pairs = {
                seed: eligible[left, seed][metric] - eligible[right, seed][metric]
                for seed in config["seeds"] if (left, seed) in eligible and (right, seed) in eligible
            }
            differences = list(pairs.values())
            rows.append({"left": left, "right": right, "metric": metric, "pairs": len(differences),
                         "wins": sum(value > 0 for value in differences),
                         "ties": sum(value == 0 for value in differences),
                         "losses": sum(value < 0 for value in differences)}
                        | stat_fields("difference", differences)
                        | {f"seed_{seed}": value for seed, value in pairs.items()})
    return rows


def make_writes(config, groups):
    rows = []
    for arch in config["architectures"]:
        pooled = []
        for seed in config["seeds"]:
            items = groups.get((arch, seed), [])
            if items:
                rows.append(summarize_writes(arch, seed, items))
                pooled.extend(items)
        if pooled:
            rows.append(summarize_writes(arch, "all", pooled))
    return rows


def summarize_writes(architecture, seed, rows):
    successes = sum(row["gate_passed"] for row in rows)
    return {
        "architecture": architecture, "seed": seed, "attempts": len(rows),
        "successes": successes, "exhaustions": len(rows) - successes,
        "success_rate": successes / len(rows), "total_updates": sum(row["updates"] for row in rows),
        "median_updates": statistics.median(row["updates"] for row in rows),
        "mean_updates": statistics.mean(row["updates"] for row in rows),
        "train_seconds": sum(row["train_seconds"] for row in rows),
        "eval_seconds": sum(row["eval_seconds"] for row in rows),
        "post_ties": sum(row["post_tie"] for row in rows),
    }


def run(output, smoke_items=None):
    torch.set_num_threads(1)
    config = get_config()
    destination = output / ("analysis" if smoke_items else "final")
    destination.mkdir(parents=True, exist_ok=True)
    design = config
    if smoke_items:
        design = config | {"max_items": smoke_items, "seeds": config["seeds"][:1],
                           "tail_start": smoke_items - 15, "tail_second_half_start": smoke_items - 7}
    limit = design["max_items"]
    trajectory_groups, writes, age, diagnostics, incomplete, errors = {}, {}, [], [], [], []
    hashes = {}
    for seed in design["seeds"]:
        path = output / "data" / f"seed_{seed}.pt"
        expected = generate_data(config, seed)
        expected_hash = tensor_hash(*expected)
        if path.exists():
            assert tensor_hash(*torch.load(path, weights_only=True)) == expected_hash
        for name in config["architectures"]:
            db = output / "trajectories" / f"{name.lower()}_seed_{seed}" / "trajectory.sqlite"
            metrics, worker_writes, worker_age, meta = read_trajectory(
                db, config, name, seed, expected_hash, expected[1], limit
            )
            for mode in (PRIMARY, FULL):
                rows = [row for row in metrics if row["mode"] == mode]
                if rows:
                    trajectory_groups[name, seed, mode] = rows
            writes[name, seed] = worker_writes
            age.extend(worker_age)
            if meta:
                hashes[name, seed] = meta["init_hash"]
                diagnostics.append({k: v for k, v in meta.items() if k not in ("config", "errors")})
                errors.extend({"architecture": name, "seed": seed} | entry for entry in meta["errors"])
            if len(worker_writes) < limit:
                incomplete.append({
                    "architecture": name, "seed": seed, "attempts": len(worker_writes),
                    "missing_from": len(worker_writes) + 1, "missing_to": limit,
                })
    for left, right in DEPTH_PAIRS:
        for seed in design["seeds"]:
            if (left, seed) in hashes and (right, seed) in hashes:
                assert hashes[left, seed] == hashes[right, seed]
    endpoints, summary = make_summaries(design, trajectory_groups, writes)
    write_summary = make_writes(design, writes)
    contrasts = make_contrasts(design, endpoints)
    raw_rows = [row for group in trajectory_groups.values() for row in group]
    write_rows = [row for group in writes.values() for row in group]
    for name, rows in (
        ("per_seed", raw_rows), ("recall_summary", summary), ("seed_endpoints", endpoints),
        ("per_write", write_rows), ("write_summary", write_summary), ("contrasts", contrasts),
        ("age_summary", age),
    ):
        save_csv(destination / f"{name}.csv", rows)
    (destination / "initial_diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n")
    accounting = account(output, design, raw_rows, write_rows, incomplete, errors)
    (destination / "accounting.json").write_text(json.dumps(accounting, indent=2) + "\n")
    figure_names = make_figures(destination, design, summary, endpoints, write_summary, age)
    make_report(destination, design, accounting, summary, endpoints, write_summary, contrasts, figure_names, smoke_items)
    return int(bool(incomplete))


def account(output, config, raw_rows, write_rows, incomplete, errors):
    events_path = output / "events.jsonl"
    events = [json.loads(line) for line in events_path.read_text().splitlines()] if events_path.exists() else []
    starts = [row for row in events if row["event"] == "sweep_started"]
    ends = [row for row in events if row["event"] == "sweep_finished"]
    samples = [row for row in events if row["event"] == "gpu_sample"]
    failures = [row for row in events if row["event"] == "worker_exited" and row["status"]]
    intended_trajectories = len(config["seeds"]) * len(config["architectures"])
    limit = config["max_items"]
    primary_predictions = sum(row["n"] for row in raw_rows if row["mode"] == PRIMARY)
    assert primary_predictions == sum(row["n"] for row in write_rows)
    ties_by_architecture = dict.fromkeys(config["architectures"], 0)
    for row in raw_rows:
        if row["mode"] == PRIMARY:
            ties_by_architecture[row["architecture"]] += row["ties"]
    total_successes = sum(row["gate_passed"] for row in write_rows)
    time_span = None
    if starts and ends:
        time_span = (dt.datetime.fromisoformat(ends[-1]["time_utc"]) -
                     dt.datetime.fromisoformat(starts[0]["time_utc"])).total_seconds()
    return {
        "device": config["device"], "runs": starts, "completed_run_wall_seconds": sum(r["wall_seconds"] for r in ends),
        "elapsed_calendar_seconds": time_span, "peak_active_workers": max((r["peak_workers"] for r in ends), default=None),
        "peak_sampled_gpu_mib": max((r["used_mib"] for r in samples), default=None),
        "device_total_mib": samples[-1]["total_mib"] if samples else None,
        "trajectories_intended": intended_trajectories, "trajectories_complete": intended_trajectories - len(incomplete),
        "attempts_intended": intended_trajectories * limit, "attempts_committed": len(write_rows),
        "updates_committed": sum(row["updates"] for row in write_rows), "gate_successes": total_successes,
        "budget_exhaustions": len(write_rows) - total_successes,
        "primary_predictions_intended": intended_trajectories * limit * (limit + 1) // 2,
        "primary_predictions": primary_predictions,
        "full_predictions": sum(row["n"] for row in raw_rows if row["mode"] == FULL),
        "numeric_argmax_ties": sum(ties_by_architecture.values()),
        "primary_argmax_ties_by_architecture": ties_by_architecture,
        "nonfinite_errors": sum("FloatingPointError" in error["error"] for error in errors),
        "worker_error_records": errors, "failed_worker_exits": failures, "incomplete": incomplete,
        "audit": "passed on all available committed checkpoints",
    }


def make_report(destination, config, accounting, summary, endpoints, writes, contrasts, figures, smoke_items):
    primary = [row for row in summary if row["mode"] == PRIMARY and row["summary_type"] == "tail"]
    by_m = sorted(primary, key=lambda row: -row["eta_m_mean"])
    by_ce = sorted(primary, key=lambda row: -row["eta_ce_mean"])
    final = {row["architecture"]: row for row in summary if row["mode"] == PRIMARY and row["summary_type"] == "final"}
    cost = {row["architecture"]: row for row in writes if row["seed"] == "all"}
    seed_rows = defaultdict(list)
    for row in endpoints:
        if row["mode"] == PRIMARY and "tail_eta_m" in row:
            seed_rows[row["architecture"]].append(row)
    start, end = config["tail_start"], config["max_items"]

    def val(number):
        return f"{number:.4f}" if number is not None else "—"

    lines = ["# Online associative memory under matched parameter budgets", ""]
    if smoke_items:
        lines += ["**Smoke test output for pipeline validation. The full sweep is reported separately.**", ""]
    lines += [
        f"{accounting['trajectories_complete']} of {accounting['trajectories_intended']} trajectories completed. "
        f"The run committed {accounting['attempts_committed']:,} attempts and "
        f"{accounting['updates_committed']:,} Adam updates in {accounting['completed_run_wall_seconds']:.1f} "
        "seconds of completed scheduler time.",
        "",
        f"The post-update gate passed on {accounting['gate_successes']:,} writes and "
        f"{accounting['budget_exhaustions']:,} writes exhausted the budget. The primary audit covered "
        f"{accounting['primary_predictions']:,} item predictions and recorded "
        f"{accounting['numeric_argmax_ties']:,} numerical argmax ties and {accounting['nonfinite_errors']} "
        "nonfinite errors. See [accounting.json](accounting.json) for any missing attempts and worker errors.",
        "",
        f"## Primary retention over attempts {start}–{end}",
        "",
        "Means and sample SDs use seed-level averages over all late checkpoints. A late endpoint requires a "
        "complete trajectory. Checkpoint curves include available committed writes and list their seed counts.",
        "",
        "| Rank | Architecture | Seeds | Equivalent keys / 1,000 params | Sample SD | Count M | Adjusted count | Recall | CE (nats) | Coding gain (bits/param) |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, row in enumerate(by_m, 1):
        lines.append(f"| {rank} | {row['architecture']} | {row['seeds']} | {val(row['eta_m_mean'])} | "
                     f"{val(row['eta_m_sd'])} | {val(row['m_mean'])} | {val(row['m_adj_mean'])} | "
                     f"{val(row['recall_mean'])} | {val(row['ce_mean'])} | {val(row['eta_ce_mean'])} |")
    if by_m:
        lines += ["", "Late coding-gain ranking, highest first.",
                  "", ", ".join(f"{r['architecture']} ({val(r['eta_ce_mean'])})" for r in by_ce) + "."]
    lines += [
        "", f"## Final checkpoint at attempt {end}", "",
        "| Architecture | Count M | Adjusted count | Recall | CE (nats) | Equivalent keys / 1,000 params | Bits/param |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in by_m:
        name = row["architecture"]
        last = final[name]
        metrics = " | ".join(val(last[f"{metric}_mean"]) for metric in RECALL_METRICS)
        lines.append(f"| {name} | {metrics} |")
    lines += [
        "", "## Paired comparisons", "",
        "The values below are left-architecture minus right-architecture late retention in equivalent keys per "
        "1,000 parameters. Wins, ties and losses count exact seed-level signs. The contrast CSV includes the "
        "late coding gain and both final metrics, plus each paired difference.",
        "",
        "| Left | Right | Mean difference | Sample SD | Paired seeds | Wins / ties / losses |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in contrasts:
        if row["metric"] == "tail_eta_m" and row["pairs"]:
            lines.append(f"| {row['left']} | {row['right']} | {val(row['difference_mean'])} | "
                         f"{val(row['difference_sd'])} | {row['pairs']} | {row['wins']} / {row['ties']} / {row['losses']} |")
    matched = [r for r in contrasts if (r["left"], r["right"]) in DEPTH_PAIRS
               and r["metric"] == "tail_eta_m" and r["pairs"]]
    if matched:
        better = [r["left"] for r in matched if r["difference_mean"] > 0]
        lines += ["", f"Higher mean paired retention occurred in {len(better)} of {len(matched)} residual "
                  "comparisons" + (f" ({', '.join(better)})." if better else ".")]
    attention = [r for r in contrasts if r["right"] == "ATTN" and r["metric"] == "tail_eta_m" and r["pairs"]]
    if attention:
        better = [r["left"] for r in attention if r["difference_mean"] > 0]
        lines += ["", f"{len(better)} of {len(attention)} MLP variants had higher mean paired retention than "
                  "causal attention" + (f" ({', '.join(better)})." if better else ".")]
    full = next((r for r in summary if r["mode"] == FULL and r["summary_type"] == "tail"), None)
    if full:
        full_rank_m = 1 + sum(r["eta_m_mean"] > full["eta_m_mean"] for r in by_m if r["architecture"] != "ATTN")
        full_rank_ce = 1 + sum(r["eta_ce_mean"] > full["eta_ce_mean"] for r in by_ce if r["architecture"] != "ATTN")
        lines += ["", "Full-visibility evaluation used the causal-trained attention weights. "
                  "MLP full-visibility values equal their primary values. "
                  f"Attention scored {val(full['eta_m_mean'])} equivalent keys per 1,000 parameters "
                  f"(rank {full_rank_m}) and {val(full['eta_ce_mean'])} bits per parameter (rank {full_rank_ce})."]
    lines += [
        "", "## Writing cost and late-interval behavior", "",
        "| Architecture | Attempts | Gate failures | Gate success | Mean updates | C100 by seed | C95 by seed | Candidate plateaus M / adjusted M | Wrong prediction confidence |",
        "| --- | ---: | ---: | ---: | ---: | --- | --- | --- | ---: |",
    ]
    for name, row in sorted(cost.items()):
        seeds = sorted(seed_rows[name], key=lambda r: r["seed"])
        eligible = len(seeds)
        plateaus = [sum(r[f"plateau_{metric}"] for r in seeds) for metric in ("m", "m_adj")]
        confidence = [r["tail_wrong_prediction_confidence"] for r in seeds if r["tail_wrong_prediction_confidence"] is not None]
        censoring = []
        for key in ("c100", "c95"):
            censoring.append(", ".join(f"{r[key]}" + ("+" if r[f"{key}_right_censored"] else "") for r in seeds))
        lines.append(f"| {name} | {row['attempts']} | {row['exhaustions']} | {row['success_rate']:.2%} | "
                     f"{row['mean_updates']:.2f} | {censoring[0]} | {censoring[1]} | {plateaus[0]}/{eligible} "
                     f"and {plateaus[1]}/{eligible} | {val(statistics.mean(confidence) if confidence else None)} |")
    if cost:
        fastest = min(cost.values(), key=lambda r: r["mean_updates"])
        slowest = max(cost.values(), key=lambda r: r["mean_updates"])
        lines += ["", f"{fastest['architecture']} used the fewest updates per attempt "
                  f"({fastest['mean_updates']:.2f}) and {slowest['architecture']} the most "
                  f"({slowest['mean_updates']:.2f})."]
    lines += [
        "", "A plus sign marks right censoring. Candidate plateau counts use the prespecified tolerance "
        f"on the means for {start}–{config['tail_second_half_start'] - 1} and "
        f"{config['tail_second_half_start']}–{end}. Values and seed-level initial logit and hidden norms "
        "are available in [seed_endpoints.csv](seed_endpoints.csv) and "
        "[initial_diagnostics.json](initial_diagnostics.json). Wrong prediction confidence is the mean "
        "predicted-class probability on misclassified key exposures in the late interval, averaged across seeds.",
        "", "## Figures", "",
    ]
    for filename, caption in figures:
        lines.append(f"- [{caption}]({filename})")
    lines += [
        "", "Curves are unsmoothed. Recall by age bins use inclusive lower bounds and exclusive upper bounds. "
        "Each seed's denominator counts all item-checkpoint exposures in the bin. The curve gives equal weight "
        "to each available seed. Bin counts are in [age_summary.csv](age_summary.csv).",
        "", "## Interpretation", "",
        "Each architecture was evaluated for online retention of independent random associations. Attention "
        "received the available key prefix as features. An MLP received the query key alone. Gate success and "
        "update counts measure new-item fitting, while the recall curves measure retention of all attempted "
        "items. Coding gain also depends on probability calibration and can be negative when recall exceeds chance.",
    ]
    if not smoke_items and not accounting["incomplete"]:
        lines.extend(interpret_results(by_m, by_ce, cost, contrasts, accounting))
        lines.extend(checkpoint_comparison(summary))
    lines += [
        "", "The comparisons use one Adam configuration, one ReLU activation for MLPs, "
        "variance-scaled residual blocks and architecture-specific initialization. Width and depth co-vary "
        "at this parameter budget. The seed count and multiple descriptive contrasts limit generalization. "
        "Plateau counts describe the measured interval. The results apply to this finite online protocol "
        "and these random labels.",
    ]
    (destination / "report.md").write_text("\n".join(lines) + "\n")
    (destination / "figures.md").write_text("# Figure index\n\n" + "\n".join(
        f"- [{caption}]({filename})" for filename, caption in figures
    ) + "\n")


def interpret_results(by_m, by_ce, cost, contrasts, accounting):
    leader = by_m[0]
    name = leader["architecture"]
    attention = next(row for row in by_m if row["architecture"] == "ATTN")
    advantage = next((row for row in contrasts if row["left"] == name and row["right"] == "ATTN"
                      and row["metric"] == "tail_eta_m"), None)
    retention = (
        f"{name} averaged {leader['eta_m_mean']:.2f} equivalent keys per 1,000 parameters. "
        f"Causal attention averaged {attention['eta_m_mean']:.2f}. Their gate success rates were "
        f"{cost[name]['success_rate']:.2%} and {cost['ATTN']['success_rate']:.2%}, and they averaged "
        f"{cost[name]['mean_updates']:.2f} and {cost['ATTN']['mean_updates']:.2f} updates per write."
    )
    if advantage is not None and cost[name]["exhaustions"] == cost["ATTN"]["exhaustions"] == 0:
        retention += (
            f" {name} led on {advantage['wins']} of {advantage['pairs']} paired seeds, "
            "with every attempted write reaching the gate in both models."
        )
    residual_ce = [
        row for row in contrasts if (row["left"], row["right"]) in DEPTH_PAIRS
        and row["metric"] == "tail_eta_ce" and row["difference_mean"] > 0
    ]
    adjusted_rank = [row["architecture"] for row in by_m].index("ATTN") + 1
    coding_rank = [row["architecture"] for row in by_ce].index("ATTN") + 1
    coding = (
        f"Causal attention ranked {adjusted_rank} on adjusted retention and {coding_rank} on coding gain. "
        f"Residual variants improved mean coding gain in {len(residual_ce)} of the four matched comparisons."
    )
    if all(row["eta_ce_mean"] < 0 for row in by_ce):
        coding += (
            " All architectures had negative late coding gain. Over these checkpoints the assigned "
            "probabilities incurred a higher average log loss than a uniform 16-class predictor."
        )
    ties = accounting["primary_argmax_ties_by_architecture"]
    tied = sorted(((model, count) for model, count in ties.items() if count), key=lambda item: -item[1])
    notes = ["", retention, "", coding]
    if tied:
        ranking = ", ".join(f"{model} ({count:,})" for model, count in tied)
        notes += [
            "", f"Primary evaluation recorded exact ties in the maximum logit for {ranking}. "
            "These are item-checkpoint exposures. Every architecture uses the lowest class index on "
            "a tie. The counts help contextualize near-chance recall.",
        ]
    return notes


def checkpoint_comparison(summary):
    milestones = (32, 128, 256)
    lookup = {
        (row["architecture"], row["n"]): row["m_mean"] for row in summary
        if row["mode"] == PRIMARY and row["summary_type"] == "checkpoint" and row["n"] in milestones
    }
    lines = [
        "", "Mean correct-item counts at selected early and middle checkpoints.", "",
        "| Architecture | Write 32 | Write 128 | Write 256 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name in sorted({name for name, _ in lookup}):
        values = " | ".join(f"{lookup[name, n]:.1f}" for n in milestones)
        lines.append(f"| {name} | {values} |")
    return lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-items", type=int, choices=range(16, 513), metavar="16..512")
    args = parser.parse_args()
    smoke_data = ROOT / "reports" / "preliminary" / "smoke"
    raise SystemExit(run(smoke_data if args.smoke_items else ROOT / "reports", args.smoke_items))
