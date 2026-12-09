import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def bootstrap_mean(values, n_bootstrap=2000, seed=42):
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    if n == 0:
        return {"mean": None, "low": None, "high": None, "n": 0}
    indices = np.random.default_rng(seed).integers(0, n, size=(n_bootstrap, n))
    means = values[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975], axis=0)
    return {"mean": values.mean(axis=0).tolist(), "low": low.tolist(), "high": high.tolist(), "n": n}


def latent_errors(predicted, oracle):
    predicted, oracle = predicted.float(), oracle.float()
    cosine = 1 - F.cosine_similarity(predicted, oracle, dim=-1)
    nmse = (predicted - oracle).square().sum(-1) / oracle.square().sum(-1).clamp_min(1e-8)
    return cosine, nmse


def retrieval_ranks(queries, gallery, target_indices):
    queries, gallery = F.normalize(queries.float(), dim=-1), F.normalize(gallery.float(), dim=-1)
    ranks = []
    for slot in range(queries.shape[1]):
        similarity = queries[:, slot] @ gallery[:, slot].T
        order = torch.argsort(similarity, dim=-1, descending=True, stable=True)
        ranks.append(order.argsort(dim=-1)[torch.arange(len(queries)), target_indices] + 1)
    return torch.stack(ranks, dim=1)


def plot_summary(summary, output_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def curve(ax, x, stat, label):
        ax.plot(x, stat["mean"], marker="o", label=label)
        ax.fill_between(x, stat["low"], stat["high"], alpha=0.15)

    figures = output_dir / "figures"
    figures.mkdir(exist_ok=True)
    slots = np.arange(1, 9)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for col, metric in enumerate(("cosine", "nmse")):
        for group in ("fr", "tf"):
            curve(axes[0, col], slots, summary["prediction"][metric][group], group.upper())
        curve(axes[1, col], slots, summary["prediction"][metric]["fr_minus_tf"], "FR - TF")
        axes[0, col].set_ylabel(metric)
        axes[0, col].legend()
        axes[1, col].set_ylabel(f"{metric}: FR - TF")
        axes[1, col].axhline(0, color="gray", linewidth=0.8)
        axes[1, col].set_xlabel("Latent position")
    fig.tight_layout()
    fig.savefig(figures / "prediction_error.png", dpi=180)
    plt.close(fig)

    ks = summary["prefix_lengths"]
    fig, ax = plt.subplots(figsize=(6, 4))
    for group in ("fresh", "cached"):
        stats = [summary["accuracy"][f"{group}_{k}"]["all_samples"] for k in ks]
        curve(ax, ks, {key: [s[key] for s in stats] for key in ("mean", "low", "high")}, group)
    ax.set(xlabel="Oracle prefix length", ylabel="Answer accuracy", ylim=(0, 1), xticks=ks)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "prefix_accuracy.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    groups = ("fr", "tf", "oracle")
    stats = [summary["accuracy"][group]["all_samples"] for group in groups]
    means = np.array([s["mean"] for s in stats])
    errors = np.maximum(0, np.array([
        means - [s["low"] for s in stats], [s["high"] for s in stats] - means,
    ]))
    ax.bar([group.upper() for group in groups], means, yerr=errors, capsize=4)
    ax.set(ylabel="Replay answer accuracy", ylim=(0, 1))
    fig.tight_layout()
    fig.savefig(figures / "replay_accuracy.png", dpi=180)
    plt.close(fig)


def analyze(output_dir, n_bootstrap=None):
    output_dir = Path(output_dir)
    manifest = json.loads((output_dir / "manifest.json").read_text())
    records = [json.loads(line) for line in (output_dir / "results.jsonl").read_text().splitlines() if line.strip()]
    if [r["sample_id"] for r in records] != manifest["sample_ids"]:
        raise ValueError("Incomplete run: result IDs do not match the manifest")
    if any(r.get("error", "").startswith(("AssertionError:", "RuntimeError:")) for r in records):
        raise ValueError("Resolve the failed consistency/runtime check before analyzing this run")
    config = manifest["config"]
    repeats = config["bootstrap_samples"] if n_bootstrap is None else n_bootstrap
    if repeats <= 0:
        raise ValueError("bootstrap_samples must be positive")

    def interval(values):
        return bootstrap_mean(values, repeats, config["seed"])

    ks = sorted(set(config["prefix_lengths"]))
    groups = ["fr_original", "fr", "tf", "oracle"] + [f"{g}_{k}" for k in ks for g in ("fresh", "cached")]
    valid = np.array([r["checks_passed"] for r in records], dtype=bool)
    correctness = {
        group: np.array([bool(r["groups"].get(group, {}).get("correct", False)) for r in records])
        for group in groups
    }
    summary = {
        "n_requested": len(records), "n_paired_valid": int(valid.sum()),
        "subset": manifest["subset"], "prefix_lengths": ks,
        "bootstrap": {"samples": repeats, "seed": config["seed"], "confidence": 0.95, "unit": "sample"},
        "failures": [{"sample_id": r["sample_id"], "error": r.get("error")} for r in records if r["status"] != "ok"],
        "accuracy": {},
    }
    for group in groups:
        outputs = [r["groups"][group] for r in records if group in r["groups"]]
        summary["accuracy"][group] = {
            "all_samples": interval(correctness[group]), "paired_valid": interval(correctness[group][valid]),
            "n_generated": len(outputs), "n_missing": len(records) - len(outputs),
            "n_parse_failed": sum(o["parse_failed"] for o in outputs),
            "n_truncated": sum(o["truncated"] for o in outputs),
        }
    fr, tf = correctness["fr"][valid], correctness["tf"][valid]
    summary["replay"] = {
        "tf_minus_fr": interval(tf.astype(float) - fr.astype(float)),
        "recovery": interval(tf[~fr]), "damage": interval(~tf[fr]),
    }
    summary["prefix"] = {
        str(k): {"fresh_minus_cached_accuracy": interval(
            correctness[f"fresh_{k}"][valid].astype(float) - correctness[f"cached_{k}"][valid].astype(float),
        )} for k in ks
    }
    tensors = {
        r["sample_id"]: torch.load(output_dir / "samples" / f"{r['sample_id']}.pt", map_location="cpu", weights_only=True)
        for r in records
    }
    valid_records = [r for r in records if r["checks_passed"]]
    metrics = {r["sample_id"]: {"sample_id": r["sample_id"], "status": r["status"]} for r in records}
    if valid_records:
        stacked = {name: torch.stack([tensors[r["sample_id"]][name] for r in valid_records])
                   for name in ("oracle", "fr", "tf")}
        errors = {name: latent_errors(stacked[name], stacked["oracle"]) for name in ("fr", "tf")}
        summary["prediction"] = {}
        for index, metric in enumerate(("cosine", "nmse")):
            summary["prediction"][metric] = {
                "fr": interval(errors["fr"][index].numpy()), "tf": interval(errors["tf"][index].numpy()),
                "fr_minus_tf": interval((errors["fr"][index] - errors["tf"][index]).numpy()),
            }
            for row, record in enumerate(valid_records):
                metrics[record["sample_id"]][metric] = {name: errors[name][index][row].tolist() for name in ("fr", "tf")}

        gallery_ids = sorted(manifest["sample_ids"])
        missing_oracle = [i for i in gallery_ids if "oracle" not in tensors[i]]
        summary["retrieval"] = {"gallery_size": len(gallery_ids), "missing_oracle_ids": missing_oracle,
                                "tie_rule": manifest["retrieval_tie_rule"]}
        if not missing_oracle:
            gallery = torch.stack([tensors[i]["oracle"] for i in gallery_ids])
            targets = torch.tensor([gallery_ids.index(r["sample_id"]) for r in valid_records])
            summary["retrieval"]["duplicate_fraction_by_slot"] = [
                1 - len(torch.unique(gallery[:, slot].float(), dim=0)) / len(gallery) for slot in range(8)
            ]
            for group in ("fr", "tf", "oracle"):
                ranks = retrieval_ranks(stacked[group], gallery, targets)
                summary["retrieval"][group] = {"r_at_1": interval((ranks == 1).float().numpy())}
                for row, record in enumerate(valid_records):
                    metrics[record["sample_id"]][f"{group}_retrieval_rank"] = ranks[row].tolist()

        for k in ks:
            if k in (0, 8):
                continue
            fresh = torch.stack([tensors[r["sample_id"]][f"fresh_{k}"] for r in valid_records])
            cached = torch.cat([stacked["oracle"][:, :k], stacked["fr"][:, k:]], dim=1)
            fresh_errors, cached_errors = latent_errors(fresh[:, k:], stacked["oracle"][:, k:]), latent_errors(cached[:, k:], stacked["oracle"][:, k:])
            for index, metric in enumerate(("cosine", "nmse")):
                summary["prefix"][str(k)][metric] = {
                    "slots": list(range(k + 1, 9)),
                    "fresh": interval(fresh_errors[index].numpy()), "cached": interval(cached_errors[index].numpy()),
                    "cached_minus_fresh": interval((cached_errors[index] - fresh_errors[index]).numpy()),
                }
                for row, record in enumerate(valid_records):
                    metrics[record["sample_id"]][f"prefix_{k}_{metric}"] = {
                        "fresh": fresh_errors[index][row].tolist(), "cached": cached_errors[index][row].tolist(),
                    }
        plot_summary(summary, output_dir)

    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    with (output_dir / "metrics.jsonl").open("w") as output:
        for record in records:
            output.write(json.dumps(metrics[record["sample_id"]], allow_nan=False) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Analyze saved preliminary results without loading a model.")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--bootstrap-samples", type=int)
    args = parser.parse_args()
    summary = analyze(args.output_dir, args.bootstrap_samples)
    print(f"Analyzed {summary['n_requested']} samples; {summary['n_paired_valid']} passed all paired checks.")
    print(f"Summary: {args.output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
