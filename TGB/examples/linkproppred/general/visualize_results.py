import argparse
import csv
import glob
import json
import os
import re
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def maybe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def pick_from_curve(record, key, prefer="max"):
    value = record.get(key)
    if not isinstance(value, list):
        return maybe_float(value)
    if len(value) == 0:
        return None

    val_curve = record.get("val mrr") or record.get("val MRR")
    if isinstance(val_curve, list) and len(val_curve) == len(value):
        idx = max(range(len(val_curve)), key=lambda i: val_curve[i])
        return maybe_float(value[idx])

    if prefer == "min":
        return maybe_float(min(value))
    if prefer == "last":
        return maybe_float(value[-1])
    return maybe_float(max(value))


def get_metric(record, metric):
    aliases = {
        "mrr": ["test mrr", "test MRR"],
        "rmse": ["test RMSE", "test rmse"],
    }
    for key in aliases[metric]:
        if key in record:
            return pick_from_curve(record, key, prefer="min" if metric == "rmse" else "max")
    return None


def infer_from_filename(path, token, default=None):
    name = os.path.basename(path).lower()
    if token in name:
        return token
    return default


def method_label(record, path):
    model = str(record.get("model", "")).upper()
    decoder = record.get("decoder_name") or infer_from_filename(path, "role_gated")
    if decoder is None:
        decoder = infer_from_filename(path, "role_aware", "mlp")
    message = record.get("message_name") or infer_from_filename(path, "product_aware", "tgnpl")
    memory = record.get("memory_name") or ("static" if "static" in os.path.basename(path).lower() else "tgnpl")
    emb = record.get("emb_name") or ("id" if "_id_" in os.path.basename(path).lower() else "attn")
    rank_weight = maybe_float(record.get("rank_loss_weight"))
    if rank_weight is None:
        match = re.search(r"rank([0-9]+p[0-9]+|[0-9]+)", os.path.basename(path).lower())
        rank_weight = float(match.group(1).replace("p", ".")) if match else 0.0

    use_inventory = bool(record.get("use_inventory", False))
    lower_name = os.path.basename(path).lower()
    if "_true_" in lower_name:
        use_inventory = True

    if model == "GRAPHMIXER":
        label = "SC-GraphMixer"
    elif memory == "static":
        label = "Static Memory"
    elif emb == "id":
        label = "SC-TGN-ID"
    else:
        label = "SC-TGN"

    if decoder == "role_aware":
        label += " + Role-Aware"
    elif decoder == "role_gated":
        label += " + Role-Gated"
    if message == "product_aware":
        label += " + ProductMsg"
    if rank_weight and rank_weight > 0:
        label += " + BPR"
    if use_inventory:
        label += " + Inventory"

    # Check for role memory and TSC (from JSON fields or filename)
    if record.get("use_role_memory") is True:
        label += " + RDM"
    elif "rolemem-True" in os.path.basename(path) and "rolemem-False" not in os.path.basename(path):
        label += " + RDM"
    if record.get("use_tsc") is True:
        label += " + TSC"
    elif "tsc-True" in os.path.basename(path):
        label += " + TSC"
    return label


def collect_result_paths(input_dirs):
    paths = []
    seen = set()
    for input_dir in input_dirs:
        if not input_dir or not os.path.exists(input_dir):
            continue
        for path in glob.glob(os.path.join(input_dir, "**", "*results.json"), recursive=True):
            full_path = os.path.abspath(path)
            if full_path not in seen:
                seen.add(full_path)
                paths.append(full_path)
    return sorted(paths)


def mean_std(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    mean = sum(values) / len(values)
    if len(values) == 1:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return mean, var ** 0.5


def write_csv(rows, out_dir):
    long_path = os.path.join(out_dir, "all_results_long.csv")
    with open(long_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["method", "dataset", "run", "seed", "test_mrr", "test_rmse", "path"],
        )
        writer.writeheader()
        writer.writerows(rows)

    grouped = defaultdict(list)
    for row in rows:
        grouped[row["method"]].append(row)

    summary_rows = []
    for method, items in grouped.items():
        mrr_mean, mrr_std = mean_std([item["test_mrr"] for item in items])
        rmse_mean, rmse_std = mean_std([item["test_rmse"] for item in items])
        summary_rows.append({
            "method": method,
            "num_runs": len(items),
            "mrr_mean": mrr_mean,
            "mrr_std": mrr_std,
            "rmse_mean": rmse_mean,
            "rmse_std": rmse_std,
        })

    summary_rows.sort(key=lambda row: (row["mrr_mean"] is None, -(row["mrr_mean"] or 0)))
    summary_path = os.path.join(out_dir, "summary_metrics.csv")
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["method", "num_runs", "mrr_mean", "mrr_std", "rmse_mean", "rmse_std"],
        )
        writer.writeheader()
        writer.writerows(summary_rows)
    return summary_rows


def style_axes(ax):
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_metric_bars(summary_rows, out_dir):
    methods = [row["method"] for row in summary_rows]
    if not methods:
        return
    x = list(range(len(methods)))
    mrr = [row["mrr_mean"] or 0 for row in summary_rows]
    mrr_std = [row["mrr_std"] or 0 for row in summary_rows]
    rmse = [row["rmse_mean"] or 0 for row in summary_rows]
    rmse_std = [row["rmse_std"] or 0 for row in summary_rows]

    fig, axes = plt.subplots(1, 2, figsize=(max(10, len(methods) * 1.8), 4.8))
    axes[0].bar(x, mrr, yerr=mrr_std, color="#4C78A8", capsize=4)
    axes[0].set_title("Test MRR comparison")
    axes[0].set_ylabel("MRR higher is better")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(methods, rotation=35, ha="right")
    style_axes(axes[0])

    axes[1].bar(x, rmse, yerr=rmse_std, color="#F58518", capsize=4)
    axes[1].set_title("Test RMSE comparison")
    axes[1].set_ylabel("RMSE lower is better")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(methods, rotation=35, ha="right")
    style_axes(axes[1])

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "metric_bar_comparison.png"), dpi=240)
    plt.close(fig)


def plot_delta(summary_rows, out_dir, baseline_name):
    if not summary_rows:
        return
    baseline = None
    for row in summary_rows:
        if row["method"] == baseline_name:
            baseline = row
            break
    if baseline is None:
        baseline = summary_rows[-1]

    base_mrr = baseline["mrr_mean"]
    base_rmse = baseline["rmse_mean"]
    if base_mrr is None or base_rmse is None:
        return

    methods = [row["method"] for row in summary_rows]
    x = list(range(len(methods)))
    mrr_delta = [(row["mrr_mean"] or 0) - base_mrr for row in summary_rows]
    rmse_delta = [base_rmse - (row["rmse_mean"] or base_rmse) for row in summary_rows]

    fig, ax = plt.subplots(figsize=(max(9, len(methods) * 1.4), 4.8))
    width = 0.38
    ax.bar([i - width / 2 for i in x], mrr_delta, width=width, label="MRR gain", color="#54A24B")
    ax.bar([i + width / 2 for i in x], rmse_delta, width=width, label="RMSE reduction", color="#E45756")
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_title(f"Improvement over baseline: {baseline['method']}")
    ax.set_ylabel("Delta")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=35, ha="right")
    ax.legend(frameon=False)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "baseline_delta_comparison.png"), dpi=240)
    plt.close(fig)


def plot_scatter(rows, out_dir):
    points = [row for row in rows if row["test_mrr"] is not None and row["test_rmse"] is not None]
    if not points:
        return
    fig, ax = plt.subplots(figsize=(7, 5.2))
    for row in points:
        ax.scatter(row["test_rmse"], row["test_mrr"], s=65, alpha=0.82)
        ax.text(row["test_rmse"], row["test_mrr"], row["method"], fontsize=8, alpha=0.85)
    ax.set_title("MRR-RMSE trade-off")
    ax.set_xlabel("Test RMSE lower is better")
    ax.set_ylabel("Test MRR higher is better")
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "mrr_rmse_scatter.png"), dpi=240)
    plt.close(fig)


def plot_learning_curves(records, out_dir, max_methods=8):
    selected = []
    used = set()
    for record in sorted(records, key=lambda item: get_metric(item["record"], "mrr") or 0, reverse=True):
        method = record["method"]
        if method in used:
            continue
        used.add(method)
        selected.append(record)
        if len(selected) >= max_methods:
            break
    if not selected:
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    curve_specs = [
        ("train loss", "Train loss", "Loss", False),
        ("val mrr", "Validation MRR", "MRR", True),
        ("val RMSE", "Validation RMSE", "RMSE", False),
    ]
    for ax, (key, title, ylabel, higher_better) in zip(axes, curve_specs):
        for item in selected:
            curve = item["record"].get(key)
            if isinstance(curve, list) and curve:
                ax.plot(range(1, len(curve) + 1), curve, label=item["method"], linewidth=1.8)
                if key == "val mrr":
                    best_idx = max(range(len(curve)), key=lambda i: curve[i])
                    ax.scatter(best_idx + 1, curve[best_idx], s=35, zorder=5)
                    ax.axvline(best_idx + 1, linestyle="--", linewidth=0.9, alpha=0.35)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        style_axes(ax)
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "training_validation_curves.png"), dpi=240)
    plt.close(fig)


def plot_boxplot(rows, out_dir):
    grouped = defaultdict(list)
    for row in rows:
        if row["test_mrr"] is not None:
            grouped[row["method"]].append(row["test_mrr"])
    grouped = {k: v for k, v in grouped.items() if len(v) >= 2}
    if not grouped:
        return
    methods = list(grouped.keys())
    fig, ax = plt.subplots(figsize=(max(8, len(methods) * 1.2), 4.8))
    ax.boxplot([grouped[m] for m in methods], labels=methods, showmeans=True)
    ax.set_title("Per-run MRR distribution")
    ax.set_ylabel("Test MRR")
    ax.tick_params(axis="x", rotation=35)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "per_run_mrr_boxplot.png"), dpi=240)
    plt.close(fig)


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(script_dir, "..", "..", "..", ".."))
    default_results = os.path.join(script_dir, "saved_results")

    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", action="append", default=None, help="Directory containing result JSON files. Can be repeated.")
    parser.add_argument("--out_dir", default=os.path.join(script_dir, "result_figures"), help="Directory for generated figures and CSV files.")
    parser.add_argument("--baseline", default="SC-TGN", help="Method name used as baseline for delta plots.")
    args = parser.parse_args()

    input_dirs = args.input_dir if args.input_dir else [default_results, repo_root]
    os.makedirs(args.out_dir, exist_ok=True)

    paths = collect_result_paths(input_dirs)
    records = []
    rows = []
    for path in paths:
        record = load_json(path)
        method = method_label(record, path)
        test_mrr = get_metric(record, "mrr")
        test_rmse = get_metric(record, "rmse")
        records.append({"record": record, "method": method, "path": path})
        rows.append({
            "method": method,
            "dataset": record.get("data"),
            "run": record.get("run"),
            "seed": record.get("seed"),
            "test_mrr": test_mrr,
            "test_rmse": test_rmse,
            "path": path,
        })

    if not rows:
        raise FileNotFoundError(f"No *results.json files found in: {input_dirs}")

    summary_rows = write_csv(rows, args.out_dir)
    plot_metric_bars(summary_rows, args.out_dir)
    plot_delta(summary_rows, args.out_dir, args.baseline)
    plot_scatter(rows, args.out_dir)
    plot_learning_curves(records, args.out_dir)
    plot_boxplot(rows, args.out_dir)

    print(f"Loaded {len(rows)} result files.")
    print(f"Saved figures and CSV files to: {args.out_dir}")


if __name__ == "__main__":
    main()
