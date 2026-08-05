#!/usr/bin/env python
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
SCORE_KEYS = ("x_reliability", "x_utility")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Visualize Qwen token-grid policy scores as heatmaps over FMB source images."
    )
    parser.add_argument(
        "--label-root",
        default="qwen_label/fmb_train_thermal_qwen25vl7b_recalibrated_v1",
        help="Directory containing per-image Qwen policy JSON files.",
    )
    parser.add_argument(
        "--dataset-root",
        default="/data/LuxiLi/FMB",
        help="FMB dataset root. The default expects <root>/train/Visible.",
    )
    parser.add_argument("--split", default="train", help="FMB split, usually train or test.")
    parser.add_argument(
        "--image-subdir",
        default="Visible",
        help="Image subdirectory under <dataset-root>/<split>. Use Infrared to overlay on thermal images.",
    )
    parser.add_argument(
        "--image-root",
        default="",
        help="Optional explicit image directory. Overrides --dataset-root/--split/--image-subdir.",
    )
    parser.add_argument(
        "--output-dir",
        default="visualizations/fmb_qwen_token_heatmaps",
        help="Output directory for heatmap visualizations.",
    )
    parser.add_argument(
        "--keys",
        nargs="+",
        default=list(SCORE_KEYS),
        choices=SCORE_KEYS,
        help="Score fields to visualize.",
    )
    parser.add_argument("--token-height", type=int, default=24, help="Fallback token-grid height.")
    parser.add_argument("--token-width", type=int, default=24, help="Fallback token-grid width.")
    parser.add_argument("--alpha", type=float, default=0.55, help="Heatmap opacity over the source image.")
    parser.add_argument("--max-samples", type=int, default=0, help="Visualize only the first N JSON files.")
    parser.add_argument("--recursive", action="store_true", help="Read JSON files recursively under --label-root.")
    parser.add_argument("--no-grid", action="store_true", help="Do not draw token-grid lines.")
    parser.add_argument("--no-comparison", action="store_true", help="Do not write side-by-side comparison images.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output PNGs.")
    return parser.parse_args()


def readable_font(size):
    for font_name in ("DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(font_name, size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def load_rgb_image(path):
    image = Image.open(path)
    if image.mode in ("RGB", "RGBA"):
        return image.convert("RGB")
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = arr.astype(np.float32)
        if arr.size:
            lo, hi = np.percentile(arr, [1, 99])
        else:
            lo, hi = 0.0, 1.0
        arr = ((arr - lo) / max(float(hi - lo), 1e-6) * 255.0).clip(0, 255).astype(np.uint8)
        return Image.fromarray(arr, mode="L").convert("RGB")
    return image.convert("RGB")


def iter_policy_files(label_root, recursive):
    pattern = "**/*.json" if recursive else "*.json"
    for path in sorted(label_root.glob(pattern)):
        if path.is_file():
            yield path


def build_image_index(image_root):
    index = {}
    for ext in IMAGE_EXTS:
        for path in image_root.rglob(f"*{ext}"):
            index.setdefault(path.stem, path)
    return index


def resolve_image_path(policy_path, policy, image_index):
    candidates = [
        str(policy.get("image_id", "")).strip(),
        policy_path.stem,
    ]
    for item in candidates:
        if not item:
            continue
        stem = Path(item).stem
        if stem in image_index:
            return image_index[stem]
    return None


def clamp01(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(value):
        return 0.0
    return max(0.0, min(1.0, value))


def infer_grid_size(policy, fallback_h, fallback_w):
    height = max(int(fallback_h), 0)
    width = max(int(fallback_w), 0)
    for region in policy.get("regions", []):
        for y, x in region.get("token_indices", []) or []:
            height = max(height, int(y) + 1)
            width = max(width, int(x) + 1)
    if height <= 0 or width <= 0:
        raise ValueError("Cannot infer token-grid size from policy JSON.")
    return height, width


def score_grid(policy, key, grid_h, grid_w):
    values = np.zeros((grid_h, grid_w), dtype=np.float32)
    valid = np.zeros((grid_h, grid_w), dtype=np.float32)
    for region in policy.get("regions", []):
        score = clamp01(region.get(key, 0.0))
        for y, x in region.get("token_indices", []) or []:
            y = int(y)
            x = int(x)
            if 0 <= y < grid_h and 0 <= x < grid_w:
                values[y, x] = score
                valid[y, x] = 1.0
    return values, valid


def heat_colormap(values):
    values = np.asarray(values, dtype=np.float32).clip(0.0, 1.0)
    anchors_x = np.asarray([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)
    anchors_rgb = np.asarray(
        [
            [37, 52, 148],
            [44, 127, 184],
            [65, 182, 196],
            [255, 210, 64],
            [215, 25, 28],
        ],
        dtype=np.float32,
    )
    flat = values.reshape(-1)
    channels = [np.interp(flat, anchors_x, anchors_rgb[:, idx]) for idx in range(3)]
    rgb = np.stack(channels, axis=1).reshape(values.shape + (3,))
    return rgb.clip(0, 255).astype(np.uint8)


def resize_nearest(array, size, mode=None):
    image = Image.fromarray(array, mode=mode) if mode else Image.fromarray(array)
    return np.asarray(image.resize(size, resample=Image.NEAREST))


def draw_grid(draw, width, height, grid_w, grid_h):
    line = (255, 255, 255, 58)
    for x in range(1, grid_w):
        px = round(x * width / grid_w)
        draw.line([(px, 0), (px, height)], fill=line, width=1)
    for y in range(1, grid_h):
        py = round(y * height / grid_h)
        draw.line([(0, py), (width, py)], fill=line, width=1)


def draw_colorbar(draw, x0, y0, width, height, font):
    bar = heat_colormap(np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :])
    for offset, color in enumerate(bar[0]):
        rgb = tuple(int(v) for v in color)
        draw.line([(x0 + offset, y0), (x0 + offset, y0 + height)], fill=rgb, width=1)
    draw.rectangle([x0, y0, x0 + width, y0 + height], outline=(40, 40, 40), width=1)
    for value in (0.0, 0.25, 0.5, 0.75, 1.0):
        px = x0 + int(round(value * width))
        draw.line([(px, y0 + height), (px, y0 + height + 4)], fill=(40, 40, 40), width=1)
        label = f"{value:.2g}" if value not in (0.0, 1.0) else f"{value:.0f}"
        draw.text((px - 8, y0 + height + 6), label, fill=(40, 40, 40), font=font)


def render_overlay(base, values, valid, key, image_id, alpha, draw_token_grid):
    grid_h, grid_w = values.shape
    width, height = base.size
    heat = resize_nearest(heat_colormap(values), (width, height))
    valid_resized = resize_nearest((valid * 255).astype(np.uint8), (width, height), mode="L")

    base_arr = np.asarray(base).astype(np.float32)
    heat_arr = heat.astype(np.float32)
    alpha_map = (valid_resized.astype(np.float32) / 255.0 * float(alpha)).clip(0.0, 1.0)
    blended = base_arr * (1.0 - alpha_map[..., None]) + heat_arr * alpha_map[..., None]
    overlay = Image.fromarray(blended.clip(0, 255).astype(np.uint8), mode="RGB").convert("RGBA")

    draw = ImageDraw.Draw(overlay, "RGBA")
    if draw_token_grid:
        draw_grid(draw, width, height, grid_w, grid_h)

    title_font = readable_font(max(14, min(width, height) // 32))
    legend_font = readable_font(max(10, min(width, height) // 56))
    title = f"{image_id}  {key}  grid={grid_h}x{grid_w}"
    text_bbox = draw.textbbox((0, 0), title, font=title_font) if hasattr(draw, "textbbox") else (0, 0, len(title) * 8, 16)
    pad = max(5, min(width, height) // 100)
    draw.rectangle(
        [0, 0, text_bbox[2] + pad * 2, text_bbox[3] + pad * 2],
        fill=(0, 0, 0, 118),
    )
    draw.text((pad, pad), title, fill=(255, 255, 255, 255), font=title_font)

    bar_w = min(260, max(120, width // 3))
    bar_h = max(10, height // 80)
    bar_x = width - bar_w - pad
    bar_y = height - bar_h - max(24, pad * 5)
    draw.rectangle([bar_x - pad, bar_y - pad, width, height], fill=(255, 255, 255, 205))
    draw_colorbar(draw, bar_x, bar_y, bar_w, bar_h, legend_font)
    return overlay.convert("RGB")


def make_comparison(base, overlays, keys):
    width, height = base.size
    header = max(34, height // 18)
    canvas = Image.new("RGB", (width * (len(overlays) + 1), height + header), "white")
    font = readable_font(max(14, min(width, height) // 34))
    draw = ImageDraw.Draw(canvas)
    panels = [("original", base)] + list(zip(keys, overlays))
    for idx, (title, image) in enumerate(panels):
        x = idx * width
        canvas.paste(image, (x, header))
        draw.text((x + 8, max(6, header // 4)), title, fill=(20, 20, 20), font=font)
    return canvas


def main():
    args = parse_args()
    label_root = Path(args.label_root)
    if not label_root.exists():
        raise FileNotFoundError(f"Label root does not exist: {label_root}")

    image_root = Path(args.image_root) if args.image_root else Path(args.dataset_root) / args.split / args.image_subdir
    if not image_root.exists():
        raise FileNotFoundError(f"Image root does not exist: {image_root}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for key in args.keys:
        (output_dir / key).mkdir(parents=True, exist_ok=True)
    if not args.no_comparison:
        (output_dir / "comparison").mkdir(parents=True, exist_ok=True)

    policy_files = list(iter_policy_files(label_root, args.recursive))
    if args.max_samples > 0:
        policy_files = policy_files[: args.max_samples]
    if not policy_files:
        raise FileNotFoundError(f"No JSON files found under {label_root}")

    image_index = build_image_index(image_root)
    if not image_index:
        raise FileNotFoundError(f"No source images found under {image_root}")

    written = 0
    skipped_missing_image = 0
    skipped_existing = 0
    for idx, policy_path in enumerate(policy_files, start=1):
        with open(policy_path, "r", encoding="utf-8") as f:
            policy = json.load(f)

        image_path = resolve_image_path(policy_path, policy, image_index)
        if image_path is None:
            skipped_missing_image += 1
            print(f"[skip] missing source image for {policy_path.name}", flush=True)
            continue

        image_id = Path(str(policy.get("image_id") or policy_path.stem)).stem
        base = load_rgb_image(image_path)
        grid_h, grid_w = infer_grid_size(policy, args.token_height, args.token_width)

        overlays = []
        rendered_keys = []
        for key in args.keys:
            output_path = output_dir / key / f"{image_id}_{key}.png"
            if output_path.exists() and not args.overwrite:
                skipped_existing += 1
                if not args.no_comparison:
                    overlays.append(load_rgb_image(output_path))
                    rendered_keys.append(key)
                continue
            values, valid = score_grid(policy, key, grid_h, grid_w)
            overlay = render_overlay(
                base,
                values,
                valid,
                key,
                image_id,
                alpha=args.alpha,
                draw_token_grid=not args.no_grid,
            )
            overlay.save(output_path)
            overlays.append(overlay)
            rendered_keys.append(key)
            written += 1

        if not args.no_comparison and overlays:
            comparison_path = output_dir / "comparison" / f"{image_id}_comparison.png"
            if args.overwrite or not comparison_path.exists():
                make_comparison(base, overlays, rendered_keys).save(comparison_path)
                written += 1

        if idx % 50 == 0 or idx == len(policy_files):
            print(f"[{idx}/{len(policy_files)}] processed", flush=True)

    print(
        f"done: wrote={written}, skipped_existing={skipped_existing}, "
        f"skipped_missing_image={skipped_missing_image}, output_dir={output_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
