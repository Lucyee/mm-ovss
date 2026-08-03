#!/usr/bin/env python
import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


SCORE_KEYS = ("x_reliability", "x_utility", "confidence")
BINS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


def parse_args():
    parser = argparse.ArgumentParser(description="Inspect Qwen region-policy label distributions.")
    parser.add_argument("--label-root", required=True, help="Directory containing generated Qwen JSON labels.")
    parser.add_argument("--class-json", default="", help="Optional class-name JSON, e.g. datasets/FMB.json.")
    parser.add_argument("--output", default="", help="Optional txt output path. Prints to stdout if omitted.")
    parser.add_argument("--top-k", type=int, default=8, help="Number of highest/lowest classes to show.")
    parser.add_argument("--recursive", action="store_true", help="Search JSON files recursively.")
    return parser.parse_args()


def load_classes(path):
    if not path:
        return []
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return [str(x) for x in data]
    if isinstance(data, dict):
        for key in ("classes", "stuff_classes", "class_names"):
            if key in data:
                return [str(x) for x in data[key]]
    raise ValueError(f"Unsupported class JSON format: {path}")


def iter_policy_files(root, recursive):
    pattern = "**/*.json" if recursive else "*.json"
    for path in sorted(Path(root).glob(pattern)):
        if path.is_file():
            yield path


def clamp_score(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        value = 0.0
    if not math.isfinite(value):
        value = 0.0
    return max(0.0, min(1.0, value))


def percentile(values, q):
    if not values:
        return None
    values = sorted(values)
    if len(values) == 1:
        return values[0]
    pos = (len(values) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return values[lo]
    return values[lo] * (hi - pos) + values[hi] * (pos - lo)


def summarize_values(values):
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p90": None}
    return {
        "count": len(values),
        "mean": sum(values) / len(values),
        "p50": percentile(values, 0.5),
        "p90": percentile(values, 0.9),
    }


def fmt(value):
    return "" if value is None else f"{value:.4f}"


def bin_name(idx):
    lo = BINS[idx]
    hi = BINS[idx + 1]
    return f"[{lo:.1f},{hi:.1f}]" if idx == 0 else f"({lo:.1f},{hi:.1f}]"


def score_bin(value):
    for idx in range(len(BINS) - 1):
        lo = BINS[idx]
        hi = BINS[idx + 1]
        if idx == 0 and lo <= value <= hi:
            return idx
        if lo < value <= hi:
            return idx
    return len(BINS) - 2


def class_name(class_id, names, fallback):
    if 0 <= class_id < len(names):
        return names[class_id]
    return fallback or f"class_{class_id}"


def weighted_mean(total, weight):
    return None if weight <= 0 else total / weight


def main():
    args = parse_args()
    names = load_classes(args.class_json)
    paths = list(iter_policy_files(args.label_root, args.recursive))
    if not paths:
        raise FileNotFoundError(f"No JSON files found under {args.label_root}")

    file_count = 0
    empty_files = 0
    region_count = 0
    token_count = 0
    modality_counts = Counter()
    missing_keys = Counter()
    score_values = {key: [] for key in SCORE_KEYS}
    token_score_values = {key: [] for key in SCORE_KEYS}
    product_values = []
    token_product_values = []
    hist_region = {key: Counter() for key in SCORE_KEYS}
    hist_token = {key: Counter() for key in SCORE_KEYS}
    per_class = defaultdict(lambda: {
        "regions": 0,
        "tokens": 0,
        "token_conf": 0.0,
        "sum": defaultdict(float),
        "token_sum": defaultdict(float),
        "score_values": defaultdict(list),
        "token_score_values": defaultdict(list),
    })

    malformed = []
    for path in paths:
        file_count += 1
        try:
            with open(path, "r", encoding="utf-8") as f:
                policy = json.load(f)
        except Exception as exc:
            malformed.append((str(path), str(exc)))
            continue

        modality_counts[str(policy.get("modality", ""))] += 1
        regions = policy.get("regions", [])
        if not regions:
            empty_files += 1
            continue

        for region in regions:
            region_count += 1
            tokens = region.get("token_indices", [])
            n_tokens = len(tokens)
            token_count += n_tokens
            class_id = int(region.get("dataset_class_id", region.get("class_id", -1)))
            cname = class_name(class_id, names, str(region.get("class_name", "")))
            scores = {}
            for key in SCORE_KEYS:
                if key not in region:
                    missing_keys[key] += 1
                scores[key] = clamp_score(region.get(key, 0.0))
                score_values[key].append(scores[key])
                token_score_values[key].extend([scores[key]] * n_tokens)
                hist_region[key][score_bin(scores[key])] += 1
                hist_token[key][score_bin(scores[key])] += n_tokens

            product = scores["x_reliability"] * scores["x_utility"]
            product_values.append(product)
            token_product_values.extend([product] * n_tokens)

            item = per_class[(class_id, cname)]
            item["regions"] += 1
            item["tokens"] += n_tokens
            item["token_conf"] += scores["confidence"] * n_tokens
            item["score_values"]["rel_util"].append(product)
            item["token_score_values"]["rel_util"].extend([product] * n_tokens)
            for key in SCORE_KEYS:
                item["sum"][key] += scores[key]
                item["token_sum"][key] += scores[key] * n_tokens
                item["score_values"][key].append(scores[key])
                item["token_score_values"][key].extend([scores[key]] * n_tokens)

    lines = []
    lines.append(f"label_root: {args.label_root}")
    lines.append(f"files: {file_count}")
    lines.append(f"empty_files: {empty_files}")
    lines.append(f"malformed_files: {len(malformed)}")
    lines.append(f"regions: {region_count}")
    lines.append(f"tokens: {token_count}")
    lines.append(f"avg_regions_per_file: {region_count / max(file_count, 1):.4f}")
    lines.append(f"avg_tokens_per_file: {token_count / max(file_count, 1):.4f}")
    if modality_counts:
        lines.append("modalities: " + ", ".join(f"{k or '<empty>'}={v}" for k, v in sorted(modality_counts.items())))
    if missing_keys:
        lines.append("missing_keys: " + ", ".join(f"{k}={v}" for k, v in sorted(missing_keys.items())))

    lines.append("")
    lines.append("overall_region_weighted")
    for key in SCORE_KEYS:
        stats = summarize_values(score_values[key])
        lines.append(f"{key}: count={stats['count']} mean={fmt(stats['mean'])} p50={fmt(stats['p50'])} p90={fmt(stats['p90'])}")
    stats = summarize_values(product_values)
    lines.append(f"rel_x_util: count={stats['count']} mean={fmt(stats['mean'])} p50={fmt(stats['p50'])} p90={fmt(stats['p90'])}")

    lines.append("")
    lines.append("overall_token_weighted")
    for key in SCORE_KEYS:
        stats = summarize_values(token_score_values[key])
        lines.append(f"{key}: count={stats['count']} mean={fmt(stats['mean'])} p50={fmt(stats['p50'])} p90={fmt(stats['p90'])}")
    stats = summarize_values(token_product_values)
    lines.append(f"rel_x_util: count={stats['count']} mean={fmt(stats['mean'])} p50={fmt(stats['p50'])} p90={fmt(stats['p90'])}")

    lines.append("")
    lines.append("token_weighted_histograms")
    for key in SCORE_KEYS:
        parts = [f"{bin_name(idx)}={hist_token[key][idx]}" for idx in range(len(BINS) - 1)]
        lines.append(f"{key}: " + " ".join(parts))

    rows = []
    for (class_id, cname), item in per_class.items():
        tokens = item["tokens"]
        regions = item["regions"]
        rows.append({
            "class_id": class_id,
            "class_name": cname,
            "regions": regions,
            "tokens": tokens,
            "rel_mean": weighted_mean(item["token_sum"]["x_reliability"], tokens),
            "util_mean": weighted_mean(item["token_sum"]["x_utility"], tokens),
            "conf_mean": weighted_mean(item["token_sum"]["confidence"], tokens),
            "rel_util_mean": summarize_values(item["token_score_values"]["rel_util"])["mean"],
            "conf_weight": weighted_mean(item["token_conf"], token_count),
        })

    header = ["class_id", "class_name", "regions", "tokens", "rel_mean", "util_mean", "conf_mean", "rel_util_mean", "conf_token_share"]
    table = []
    for row in sorted(rows, key=lambda x: x["class_id"]):
        table.append([
            row["class_id"],
            row["class_name"],
            row["regions"],
            row["tokens"],
            fmt(row["rel_mean"]),
            fmt(row["util_mean"]),
            fmt(row["conf_mean"]),
            fmt(row["rel_util_mean"]),
            fmt(row["conf_weight"]),
        ])

    lines.append("")
    lines.append("per_class_token_weighted")
    widths = [len(x) for x in header]
    for row in table:
        for idx, value in enumerate(row):
            widths[idx] = max(widths[idx], len(str(value)))
    lines.append("  ".join(str(value).ljust(widths[idx]) for idx, value in enumerate(header)).rstrip())
    lines.append("  ".join("-" * width for width in widths).rstrip())
    for row in table:
        lines.append("  ".join(str(value).ljust(widths[idx]) for idx, value in enumerate(row)).rstrip())

    lines.append("")
    lines.append(f"top_{args.top_k}_classes_by_rel_util")
    for row in sorted(rows, key=lambda x: (x["rel_util_mean"] or -1), reverse=True)[: args.top_k]:
        lines.append(f"{row['class_id']:>3} {row['class_name']}: rel_util={fmt(row['rel_util_mean'])} rel={fmt(row['rel_mean'])} util={fmt(row['util_mean'])} conf={fmt(row['conf_mean'])} tokens={row['tokens']}")

    lines.append("")
    lines.append(f"bottom_{args.top_k}_classes_by_rel_util")
    for row in sorted(rows, key=lambda x: (x["rel_util_mean"] if x["rel_util_mean"] is not None else 2.0))[: args.top_k]:
        lines.append(f"{row['class_id']:>3} {row['class_name']}: rel_util={fmt(row['rel_util_mean'])} rel={fmt(row['rel_mean'])} util={fmt(row['util_mean'])} conf={fmt(row['conf_mean'])} tokens={row['tokens']}")

    if malformed:
        lines.append("")
        lines.append("malformed_files")
        for path, error in malformed[:20]:
            lines.append(f"{path}: {error}")

    text = "\n".join(lines) + "\n"
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
