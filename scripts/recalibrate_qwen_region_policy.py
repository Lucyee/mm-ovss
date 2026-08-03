#!/usr/bin/env python
import argparse
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path


SCORE_KEYS = ("x_reliability", "x_utility", "confidence")

FOREGROUND_RULES = {
    "person": {"utility_mul": 1.30, "utility_floor": 0.35, "utility_cap": 0.85, "conf_mul": 1.05},
    "car": {"utility_mul": 1.15, "utility_floor": 0.30, "utility_cap": 0.80, "conf_mul": 1.00},
    "truck": {"utility_mul": 1.15, "utility_floor": 0.30, "utility_cap": 0.80, "conf_mul": 1.00},
    "bus": {"utility_mul": 1.15, "utility_floor": 0.30, "utility_cap": 0.80, "conf_mul": 1.00},
    "motorcycle": {"utility_mul": 1.15, "utility_floor": 0.30, "utility_cap": 0.80, "conf_mul": 1.00},
    "bicycle": {"utility_mul": 1.15, "utility_floor": 0.30, "utility_cap": 0.75, "conf_mul": 1.00},
}

BACKGROUND_RULES = {
    "road": {"utility_mul": 0.35, "utility_cap": 0.20, "conf_mul": 0.65, "rel_mul": 0.95},
    "sidewalk": {"utility_mul": 0.35, "utility_cap": 0.20, "conf_mul": 0.65, "rel_mul": 0.95},
    "building": {"utility_mul": 0.35, "utility_cap": 0.20, "conf_mul": 0.60, "rel_mul": 0.95},
    "vegetation": {"utility_mul": 0.40, "utility_cap": 0.20, "conf_mul": 0.60, "rel_mul": 0.95},
    "sky": {"utility_mul": 0.10, "utility_cap": 0.05, "conf_mul": 0.45, "rel_mul": 0.90},
    "pole": {"utility_mul": 0.45, "utility_cap": 0.25, "conf_mul": 0.70, "rel_mul": 0.95},
    "traffic sign": {"utility_mul": 0.45, "utility_cap": 0.25, "conf_mul": 0.70, "rel_mul": 0.95},
    "traffic light": {"utility_mul": 0.45, "utility_cap": 0.25, "conf_mul": 0.70, "rel_mul": 0.95},
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Post-process Qwen RGB-T region policy labels with a conservative FMB thermal prior."
    )
    parser.add_argument("--input-root", required=True, help="Original Qwen JSON directory.")
    parser.add_argument("--output-root", required=True, help="Output directory for recalibrated JSON files.")
    parser.add_argument("--class-json", default="datasets/FMB.json", help="Class-name JSON used for class ids.")
    parser.add_argument("--summary", default="", help="Summary txt path. Default: <output-root>/recalibration_summary.txt")
    parser.add_argument("--recursive", action="store_true", help="Read JSON files recursively.")
    parser.add_argument("--keep-original-scores", action="store_true", help="Store original scores in each region for audit.")
    parser.add_argument("--copy-non-json", action="store_true", help="Copy non-JSON files from input root to output root.")
    return parser.parse_args()


def load_classes(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return [str(x) for x in data]
    if isinstance(data, dict):
        for key in ("classes", "stuff_classes", "class_names"):
            if key in data:
                return [str(x) for x in data[key]]
    raise ValueError(f"Unsupported class JSON format: {path}")


def iter_json_files(root, recursive):
    pattern = "**/*.json" if recursive else "*.json"
    yield from sorted(Path(root).glob(pattern))


def clean_name(name):
    return str(name).strip().lower().replace("_", " ")


def clamp(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        value = 0.0
    if not math.isfinite(value):
        value = 0.0
    return max(0.0, min(1.0, value))


def class_name(region, classes):
    class_id = int(region.get("dataset_class_id", region.get("class_id", -1)))
    if 0 <= class_id < len(classes):
        return classes[class_id]
    return str(region.get("class_name", f"class_{class_id}"))


def token_count(region):
    return len(region.get("token_indices", []) or [])


def large_region_factor(name, n_tokens):
    if name not in BACKGROUND_RULES:
        return 1.0, 1.0
    if n_tokens >= 120:
        return 0.70, 0.50
    if n_tokens >= 80:
        return 0.80, 0.60
    if n_tokens >= 40:
        return 0.90, 0.75
    return 1.0, 1.0


def recalibrate_region(region, classes, keep_original):
    name = clean_name(class_name(region, classes))
    n_tokens = token_count(region)
    rel = clamp(region.get("x_reliability", 0.0))
    util = clamp(region.get("x_utility", 0.0))
    conf = clamp(region.get("confidence", 0.0))
    old = {"x_reliability": rel, "x_utility": util, "confidence": conf}

    if name in FOREGROUND_RULES:
        rule = FOREGROUND_RULES[name]
        util = util * rule["utility_mul"]
        if rel >= 0.50 and util > 0:
            util = max(util, rule["utility_floor"])
        util = min(util, rule["utility_cap"], max(rel + 0.10, rel))
        conf = min(1.0, conf * rule["conf_mul"])
        group = "foreground"
    elif name in BACKGROUND_RULES:
        rule = BACKGROUND_RULES[name]
        util_factor, conf_factor = large_region_factor(name, n_tokens)
        rel = rel * rule["rel_mul"]
        util = min(util * rule["utility_mul"] * util_factor, rule["utility_cap"])
        conf = conf * rule["conf_mul"] * conf_factor
        group = "background"
    else:
        group = "neutral"

    region["x_reliability"] = round(clamp(rel), 4)
    region["x_utility"] = round(clamp(util), 4)
    region["confidence"] = round(clamp(conf), 4)
    if keep_original:
        region["original_scores"] = old
        region["recalibration_group"] = group
    return old, {
        "x_reliability": region["x_reliability"],
        "x_utility": region["x_utility"],
        "confidence": region["confidence"],
    }, group


def add_stats(stats, region, classes, scores):
    name = class_name(region, classes)
    class_id = int(region.get("dataset_class_id", region.get("class_id", -1)))
    n_tokens = token_count(region)
    item = stats[(class_id, name)]
    item["regions"] += 1
    item["tokens"] += n_tokens
    for key in SCORE_KEYS:
        item[key] += scores[key] * n_tokens
    item["rel_util"] += scores["x_reliability"] * scores["x_utility"] * n_tokens


def fmt(value):
    return f"{value:.4f}"


def render_summary(before, after, group_counts, files_written, input_root, output_root):
    lines = []
    lines.append(f"input_root: {input_root}")
    lines.append(f"output_root: {output_root}")
    lines.append(f"files_written: {files_written}")
    lines.append(
        "region_groups: "
        + ", ".join(f"{key}={value}" for key, value in sorted(group_counts.items()))
    )
    lines.append("")
    header = [
        "class_id",
        "class_name",
        "regions",
        "tokens",
        "rel_before",
        "rel_after",
        "util_before",
        "util_after",
        "conf_before",
        "conf_after",
        "rel_util_before",
        "rel_util_after",
    ]
    rows = []
    keys = sorted(set(before.keys()) | set(after.keys()), key=lambda x: x[0])
    for key in keys:
        b = before.get(key, defaultdict(float))
        a = after.get(key, defaultdict(float))
        tokens = max(int(b.get("tokens", 0)), int(a.get("tokens", 0)), 1)
        regions = max(int(b.get("regions", 0)), int(a.get("regions", 0)))
        rows.append([
            key[0],
            key[1],
            regions,
            tokens,
            fmt(b.get("x_reliability", 0.0) / tokens),
            fmt(a.get("x_reliability", 0.0) / tokens),
            fmt(b.get("x_utility", 0.0) / tokens),
            fmt(a.get("x_utility", 0.0) / tokens),
            fmt(b.get("confidence", 0.0) / tokens),
            fmt(a.get("confidence", 0.0) / tokens),
            fmt(b.get("rel_util", 0.0) / tokens),
            fmt(a.get("rel_util", 0.0) / tokens),
        ])

    widths = [len(x) for x in header]
    for row in rows:
        for idx, value in enumerate(row):
            widths[idx] = max(widths[idx], len(str(value)))
    lines.append("  ".join(str(value).ljust(widths[idx]) for idx, value in enumerate(header)).rstrip())
    lines.append("  ".join("-" * width for width in widths).rstrip())
    for row in rows:
        lines.append("  ".join(str(value).ljust(widths[idx]) for idx, value in enumerate(row)).rstrip())

    lines.append("")
    lines.append("top_after_rel_util")
    sortable = []
    for key, item in after.items():
        tokens = max(int(item.get("tokens", 0)), 1)
        sortable.append((item.get("rel_util", 0.0) / tokens, key, item))
    for value, key, item in sorted(sortable, reverse=True)[:8]:
        tokens = max(int(item.get("tokens", 0)), 1)
        lines.append(
            f"{key[0]:>2} {key[1]}: rel_util={fmt(value)} "
            f"rel={fmt(item.get('x_reliability', 0.0) / tokens)} "
            f"util={fmt(item.get('x_utility', 0.0) / tokens)} "
            f"conf={fmt(item.get('confidence', 0.0) / tokens)} tokens={tokens}"
        )
    return "\n".join(lines) + "\n"


def main():
    args = parse_args()
    input_root = Path(args.input_root)
    output_root = Path(args.output_root)
    classes = load_classes(args.class_json)
    paths = [path for path in iter_json_files(input_root, args.recursive) if path.is_file()]
    if not paths:
        raise FileNotFoundError(f"No JSON files found under {input_root}")

    before = defaultdict(lambda: defaultdict(float))
    after = defaultdict(lambda: defaultdict(float))
    group_counts = defaultdict(int)
    files_written = 0
    output_root.mkdir(parents=True, exist_ok=True)

    for path in paths:
        rel_path = path.relative_to(input_root)
        output_path = output_root / rel_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "r", encoding="utf-8") as f:
            policy = json.load(f)
        for region in policy.get("regions", []):
            old, new, group = recalibrate_region(region, classes, args.keep_original_scores)
            add_stats(before, region, classes, old)
            add_stats(after, region, classes, new)
            group_counts[group] += 1
        policy["recalibration"] = {
            "profile": "fmb_thermal_v1",
            "source_root": str(input_root),
            "note": "Soft class-and-size prior to reduce unstable thermal utility supervision on large background regions.",
        }
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(policy, f, ensure_ascii=False, indent=2)
        files_written += 1

    if args.copy_non_json:
        for path in input_root.rglob("*"):
            if not path.is_file() or path.suffix.lower() == ".json":
                continue
            output_path = output_root / path.relative_to(input_root)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, output_path)

    summary_path = Path(args.summary) if args.summary else output_root / "recalibration_summary.txt"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        render_summary(before, after, group_counts, files_written, input_root, output_root),
        encoding="utf-8",
    )
    print(f"wrote {files_written} files to {output_root}")
    print(f"wrote summary to {summary_path}")


if __name__ == "__main__":
    main()
