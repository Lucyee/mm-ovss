#!/usr/bin/env python
import argparse
import json
import math
import os
import re
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


REPO_ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
IGNORE_LABEL = 255


QWEN_PROMPT = """You are labeling a region-level thermal utility heatmap for RGB-T semantic segmentation.

The input image has three panels with shared coordinates:
1. Left: RGB image.
2. Middle: thermal image visualization. Brighter pixels mean stronger relative thermal response.
3. Right: ground-truth token-region overlay. Each box/text shows region_id:class_id:class_name.

For every listed region, score how useful the thermal image is as extra evidence over RGB for semantic segmentation of that exact region.

Score definition:
- thermal_utility must be a number in [0, 1].
- 0.00 means thermal provides no useful extra evidence over RGB, or is missing/saturated/ambiguous for that region.
- 0.25 means thermal provides weak or mostly redundant evidence.
- 0.50 means thermal provides moderate evidence, such as a clearer local boundary but RGB is already mostly sufficient.
- 0.75 means thermal provides strong additional evidence, such as separating the region from a confusing RGB background.
- 1.00 means thermal is critical and clearly resolves the semantic region much better than RGB alone.

Important rules:
- Judge utility, not thermal visibility alone. A region may have a clear thermal pattern but low utility if it only shows generic background temperature.
- Do not give high scores to large background regions just because they occupy many tokens.
- Use RGB and thermal together: the score is the incremental help from thermal compared with RGB alone.
- Person, vehicle, bicycle, and motorcycle regions may receive high scores only when thermal clearly improves boundary or foreground/background separation.
- Road, sky, building, vegetation, sidewalk, pole, sign, and other scene-layout regions should stay low unless thermal clearly resolves an RGB ambiguity.
- Return one score per listed region. Do not invent regions.

Return only compact valid JSON, without markdown, extra text, or reason strings.
Schema:
{"image_id":"...","regions":[{"region_id":1,"thermal_utility":0.0,"confidence":0.0}]}
"""


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate FMB thermal-over-RGB utility heatmaps with local Qwen3-VL."
    )
    parser.add_argument("--dataset-root", default="/data/LuxiLi/FMB", help="FMB root with train/test folders.")
    parser.add_argument("--split", default="train", help="FMB split to process.")
    parser.add_argument(
        "--model-path",
        default="/data/LuxiLi/models/Qwen3-VL-8B-Instruct-HF",
        help="Local Qwen3-VL Hugging Face model directory.",
    )
    parser.add_argument(
        "--output-dir",
        default="qwen_label/fmb_train_thermal_qwen3vl8b_utility_heatmap",
        help="Output root for JSON labels, heatmap arrays, overlays, and Qwen input visualizations.",
    )
    parser.add_argument("--class-json", default=str(REPO_ROOT / "datasets" / "FMB.json"))
    parser.add_argument("--token-height", type=int, default=24)
    parser.add_argument("--token-width", type=int, default=24)
    parser.add_argument("--min-region-tokens", type=int, default=2)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--save-qwen-input", action="store_true", help="Save the three-panel image sent to Qwen.")
    parser.add_argument("--reuse-qwen-input", action="store_true", help="Reuse existing saved Qwen input images.")
    parser.add_argument("--alpha", type=float, default=0.55, help="Overlay opacity for output heatmaps.")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument(
        "--regions-per-call",
        type=int,
        default=24,
        help="Score at most this many regions per Qwen call. Use 0 to score all regions in one call.",
    )
    parser.add_argument(
        "--use-cache",
        action="store_true",
        help="Enable generation KV cache. Disabled by default to avoid native CUDA crashes on some Qwen3-VL setups.",
    )
    parser.add_argument(
        "--device-map",
        default="auto",
        help="Accelerate device_map. Set to none and use --device cuda:0 to bypass device_map=auto.",
    )
    parser.add_argument(
        "--device",
        default="",
        help="Optional manual device, e.g. cuda:0. Used after CPU load when --device-map none.",
    )
    parser.add_argument("--torch-dtype", default="auto", help="auto, float16, bfloat16, or float32.")
    parser.add_argument(
        "--attn-implementation",
        default="eager",
        help="Use eager by default because sdpa/flash kernels can crash with native floating point exceptions on some GPUs.",
    )
    parser.add_argument(
        "--qwen-panel-long-side",
        type=int,
        default=448,
        help="Resize each RGB/Thermal/GT panel so its long side is at most this value before sending to Qwen.",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument("--dry-run", action="store_true", help="Build regions/visualizations without loading Qwen.")
    parser.add_argument("--debug", action="store_true", help="Print model/processor/inference stage logs.")
    return parser.parse_args()


def load_classes(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list) or not data:
        raise ValueError(f"Expected non-empty class-name list: {path}")
    return [str(x) for x in data]


def readable_font(size):
    for font_name in ("DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(font_name, size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def resolve_file(root, stem):
    for ext in IMAGE_EXTS:
        path = root / f"{stem}{ext}"
        if path.exists():
            return path
    matches = []
    for ext in IMAGE_EXTS:
        matches.extend(root.rglob(f"{stem}{ext}"))
    return sorted(matches)[0] if matches else None


def iter_fmb_records(dataset_root, split):
    base = Path(dataset_root) / split
    rgb_root = base / "Visible"
    thermal_root = base / "Infrared"
    label_root = base / "Label"
    if not rgb_root.exists():
        raise FileNotFoundError(f"Missing RGB directory: {rgb_root}")
    if not thermal_root.exists():
        raise FileNotFoundError(f"Missing thermal directory: {thermal_root}")
    if not label_root.exists():
        raise FileNotFoundError(f"Missing GT directory: {label_root}")

    rgb_files = []
    for ext in IMAGE_EXTS:
        rgb_files.extend(rgb_root.glob(f"*{ext}"))
    for rgb_path in sorted(rgb_files):
        stem = rgb_path.stem
        thermal_path = resolve_file(thermal_root, stem)
        label_path = resolve_file(label_root, stem)
        if thermal_path is None or label_path is None:
            print(f"[skip] missing thermal or label for {stem}", flush=True)
            continue
        yield {
            "image_id": stem,
            "rgb_path": rgb_path,
            "thermal_path": thermal_path,
            "label_path": label_path,
        }


def image_to_rgb(path):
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


def read_fmb_label(path, num_classes):
    label = np.asarray(Image.open(path))
    if label.ndim == 3:
        label = label[:, :, 0]
    label = label.astype(np.int64)
    converted = np.full(label.shape, IGNORE_LABEL, dtype=np.int64)
    for raw_id in range(1, num_classes + 1):
        converted[label == raw_id] = raw_id - 1
    return converted


def downsample_label(label, size):
    image = Image.fromarray(label.astype(np.int32))
    image = image.resize((size[1], size[0]), resample=Image.NEAREST)
    return np.asarray(image, dtype=np.int64)


def connected_regions(token_label, ignore_label, min_tokens):
    height, width = token_label.shape
    seen = np.zeros((height, width), dtype=bool)
    regions = []
    region_id = 1
    for y in range(height):
        for x in range(width):
            if seen[y, x] or token_label[y, x] == ignore_label:
                continue
            class_id = int(token_label[y, x])
            queue = deque([(y, x)])
            seen[y, x] = True
            tokens = []
            while queue:
                cy, cx = queue.popleft()
                tokens.append([cy, cx])
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if (
                        0 <= ny < height
                        and 0 <= nx < width
                        and not seen[ny, nx]
                        and token_label[ny, nx] == class_id
                    ):
                        seen[ny, nx] = True
                        queue.append((ny, nx))
            if len(tokens) >= min_tokens:
                regions.append({"region_id": region_id, "class_id": class_id, "token_indices": tokens})
                region_id += 1
    return regions


def region_prompt_items(regions, class_names, token_size):
    token_h, token_w = token_size
    items = []
    for region in regions:
        tokens = region["token_indices"]
        ys = [int(t[0]) for t in tokens]
        xs = [int(t[1]) for t in tokens]
        top, left, bottom, right = min(ys), min(xs), max(ys) + 1, max(xs) + 1
        class_id = int(region["class_id"])
        items.append(
            {
                "region_id": int(region["region_id"]),
                "class_id": class_id,
                "class_name": class_names[class_id] if 0 <= class_id < len(class_names) else f"class_{class_id}",
                "num_tokens": len(tokens),
                "grid_bbox_yx": [top, left, bottom, right],
                "norm_bbox_xyxy": [
                    round(left / max(token_w, 1), 4),
                    round(top / max(token_h, 1), 4),
                    round(right / max(token_w, 1), 4),
                    round(bottom / max(token_h, 1), 4),
                ],
            }
        )
    return items


def build_prompt(image_id, regions, class_names, token_size):
    items = region_prompt_items(regions, class_names, token_size)
    return (
        QWEN_PROMPT
        + "\n"
        + f"Image id: {image_id}\n"
        + "Regions to score:\n"
        + json.dumps(items, ensure_ascii=False, separators=(",", ":"))
    )


def resize_for_qwen(image, long_side):
    if long_side <= 0:
        return image
    width, height = image.size
    scale = min(1.0, float(long_side) / float(max(width, height)))
    if scale >= 1.0:
        return image
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return image.resize(new_size, resample=Image.BILINEAR)


def render_qwen_input(rgb_path, thermal_path, regions, class_names, token_size, panel_long_side):
    rgb = image_to_rgb(rgb_path)
    rgb = resize_for_qwen(rgb, panel_long_side)
    thermal = image_to_rgb(thermal_path).resize(rgb.size)
    overlay = rgb.copy().convert("RGBA")
    draw = ImageDraw.Draw(overlay, "RGBA")
    width, height = rgb.size
    token_h, token_w = token_size
    font = readable_font(max(11, min(width, height) // 36))
    line_width = max(2, min(width, height) // 260)
    for region in regions:
        ys = [int(t[0]) for t in region["token_indices"]]
        xs = [int(t[1]) for t in region["token_indices"]]
        left = min(xs) * width / token_w
        top = min(ys) * height / token_h
        right = (max(xs) + 1) * width / token_w
        bottom = (max(ys) + 1) * height / token_h
        rid = int(region["region_id"])
        color = ((rid * 53) % 255, (rid * 97) % 255, (rid * 193) % 255)
        draw.rectangle([left, top, right, bottom], outline=color + (255,), fill=color + (80,), width=line_width)
        class_id = int(region["class_id"])
        class_name = class_names[class_id] if 0 <= class_id < len(class_names) else f"class_{class_id}"
        draw.text((left + 3, top + 3), f"{rid}:{class_id}:{class_name}", fill=(255, 255, 255, 255), font=font)

    header = max(38, min(width, height) // 10)
    canvas = Image.new("RGB", (width * 3, height + header), "white")
    canvas.paste(rgb, (0, header))
    canvas.paste(thermal, (width, header))
    canvas.paste(overlay.convert("RGB"), (width * 2, header))
    draw = ImageDraw.Draw(canvas)
    title_font = readable_font(max(14, min(width, height) // 30))
    y = max(6, header // 4)
    draw.text((8, y), "RGB", fill=(20, 20, 20), font=title_font)
    draw.text((width + 8, y), "Thermal", fill=(20, 20, 20), font=title_font)
    draw.text((width * 2 + 8, y), "GT token regions", fill=(20, 20, 20), font=title_font)
    return canvas


def clamp01(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(value):
        return 0.0
    return max(0.0, min(1.0, value))


def extract_json_text(text):
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.S)
    if fenced:
        text = fenced.group(1).strip()
    start = text.find("{")
    if start < 0:
        return text
    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == "\"":
                in_string = False
            continue
        if ch == "\"":
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return text[start:]


def repair_json_text(text):
    repaired = re.sub(r"}\s*(?=\{)", "},", text)
    repaired = re.sub(r"(\]|\}|\d|true|false|null)\s*\n\s*(\")", r"\1,\n\2", repaired)
    repaired = re.sub(r",\s*([\]}])", r"\1", repaired)
    return repaired


def parse_json_response(text):
    text = extract_json_text(text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        try:
            return json.loads(repair_json_text(text))
        except json.JSONDecodeError:
            loose = parse_region_scores_loose(text)
            if loose:
                return {"regions": loose}
            raise


def parse_region_scores_loose(text):
    regions = []
    seen = set()
    patterns = [
        r'"region_id"\s*:\s*(\d+)[^{}]*?"(?:thermal_utility|x_utility)"\s*:\s*([-+]?\d*\.?\d+)',
        r'"(?:thermal_utility|x_utility)"\s*:\s*([-+]?\d*\.?\d+)[^{}]*?"region_id"\s*:\s*(\d+)',
    ]
    for pattern_idx, pattern in enumerate(patterns):
        for match in re.finditer(pattern, text, flags=re.S):
            if pattern_idx == 0:
                region_id, score = match.groups()
            else:
                score, region_id = match.groups()
            region_id = int(region_id)
            if region_id in seen:
                continue
            seen.add(region_id)
            regions.append({"region_id": region_id, "thermal_utility": clamp01(score), "confidence": 0.0})
    return regions


def load_qwen3(args):
    try:
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    except Exception as exc:
        raise RuntimeError(
            "Qwen3-VL local inference requires torch and a transformers version with Qwen3VLForConditionalGeneration."
        ) from exc

    if torch.cuda.is_available():
        try:
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
        except Exception:
            pass

    dtype = args.torch_dtype
    model_kwargs = {
        "attn_implementation": args.attn_implementation,
        "local_files_only": True,
        "low_cpu_mem_usage": True,
        "weights_only": False,
    }
    if args.device_map.lower() not in ("", "none", "null", "false"):
        model_kwargs["device_map"] = args.device_map
    if dtype == "auto":
        model_kwargs["dtype"] = "auto"
    else:
        model_kwargs["dtype"] = getattr(torch, dtype)
    if args.debug:
        print(f"[debug] torch={torch.__version__} cuda={torch.version.cuda}", flush=True)
        print(f"[debug] cuda_available={torch.cuda.is_available()}", flush=True)
        if torch.cuda.is_available():
            print(f"[debug] gpu0={torch.cuda.get_device_name(0)}", flush=True)
        safe_kwargs = {k: str(v) for k, v in model_kwargs.items()}
        print(f"[debug] loading model from {args.model_path} with {safe_kwargs}", flush=True)
    try:
        model = Qwen3VLForConditionalGeneration.from_pretrained(args.model_path, **model_kwargs)
    except TypeError:
        model_kwargs["torch_dtype"] = model_kwargs.pop("dtype")
        if args.debug:
            print("[debug] retry loading model with torch_dtype kwarg", flush=True)
        model = Qwen3VLForConditionalGeneration.from_pretrained(args.model_path, **model_kwargs)
    if args.device and args.device_map.lower() in ("", "none", "null", "false"):
        if args.debug:
            print(f"[debug] moving model to {args.device}", flush=True)
        model = model.to(args.device)
    model.eval()
    if args.debug:
        first_device = next(model.parameters()).device
        print(f"[debug] model loaded on {first_device}", flush=True)
        print(f"[debug] loading processor from {args.model_path}", flush=True)
    processor = AutoProcessor.from_pretrained(args.model_path)
    if args.debug:
        print("[debug] processor loaded", flush=True)
    return model, processor


def move_inputs_to_device(inputs, model):
    device = getattr(model, "device", None)
    if device is None:
        device = next(model.parameters()).device
    model_dtype = next((p.dtype for p in model.parameters() if p.is_floating_point()), None)
    moved = {}
    for key, value in inputs.items():
        if hasattr(value, "to"):
            if getattr(value, "is_floating_point", lambda: False)() and model_dtype is not None:
                moved[key] = value.to(device=device, dtype=model_dtype)
            else:
                moved[key] = value.to(device=device)
        else:
            moved[key] = value
    return type(inputs)(moved)


def call_qwen3(model, processor, prompt, image_path, max_new_tokens, temperature, use_cache, debug):
    image_path = Path(image_path).resolve()
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": str(image_path)},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    print(f"[infer] processing {image_path.name}", flush=True)
    try:
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
    except Exception:
        from qwen_vl_utils import process_vision_info

        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, videos = process_vision_info(messages)
        inputs = processor(text=[text], images=images, videos=videos, padding=True, return_tensors="pt")

    inputs.pop("token_type_ids", None)
    inputs = move_inputs_to_device(inputs, model)
    if debug:
        for key, value in inputs.items():
            if hasattr(value, "shape"):
                print(
                    f"[debug] input {key}: shape={tuple(value.shape)} dtype={value.dtype} device={value.device}",
                    flush=True,
                )
    print("[infer] generating", flush=True)
    generate_kwargs = {"max_new_tokens": max_new_tokens, "use_cache": bool(use_cache)}
    if temperature > 0:
        generate_kwargs.update({"do_sample": True, "temperature": temperature})
    else:
        generate_kwargs.update({"do_sample": False})
    import torch

    with torch.inference_mode():
        generated_ids = model.generate(**inputs, **generate_kwargs)
    generated_ids = [
        output_ids[len(input_ids) :]
        for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
    ]
    return processor.batch_decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]


def merge_response(image_id, regions, class_names, response):
    by_id = {}
    for item in response.get("regions", []):
        if "region_id" in item:
            by_id[int(item["region_id"])] = item
    merged = {
        "image_id": image_id,
        "modality": "thermal",
        "score_name": "x_utility",
        "prompt": QWEN_PROMPT,
        "regions": [],
    }
    for region in regions:
        rid = int(region["region_id"])
        pred = by_id.get(rid, {})
        class_id = int(region["class_id"])
        score = clamp01(pred.get("thermal_utility", pred.get("x_utility", 0.0)))
        merged["regions"].append(
            {
                "region_id": rid,
                "dataset_class_id": class_id,
                "class_name": class_names[class_id] if 0 <= class_id < len(class_names) else f"class_{class_id}",
                "token_indices": region["token_indices"],
                "x_utility": round(score, 4),
                "thermal_utility": round(score, 4),
                "confidence": round(clamp01(pred.get("confidence", 0.0)), 4),
                "reason": str(pred.get("reason", "")),
            }
        )
    return merged


def chunk_regions(regions, regions_per_call):
    if regions_per_call <= 0 or len(regions) <= regions_per_call:
        return [regions]
    return [regions[idx : idx + regions_per_call] for idx in range(0, len(regions), regions_per_call)]


def policy_to_grid(policy, token_size):
    grid = np.zeros(token_size, dtype=np.float32)
    valid = np.zeros(token_size, dtype=np.float32)
    for region in policy.get("regions", []):
        score = clamp01(region.get("x_utility", region.get("thermal_utility", 0.0)))
        for y, x in region.get("token_indices", []) or []:
            y, x = int(y), int(x)
            if 0 <= y < token_size[0] and 0 <= x < token_size[1]:
                grid[y, x] = score
                valid[y, x] = 1.0
    return grid, valid


def heat_colormap(values):
    values = np.asarray(values, dtype=np.float32).clip(0.0, 1.0)
    anchors_x = np.asarray([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)
    anchors_rgb = np.asarray(
        [[37, 52, 148], [44, 127, 184], [65, 182, 196], [255, 210, 64], [215, 25, 28]],
        dtype=np.float32,
    )
    flat = values.reshape(-1)
    channels = [np.interp(flat, anchors_x, anchors_rgb[:, idx]) for idx in range(3)]
    return np.stack(channels, axis=1).reshape(values.shape + (3,)).clip(0, 255).astype(np.uint8)


def render_heatmap_overlay(rgb_path, grid, valid, alpha):
    rgb = image_to_rgb(rgb_path)
    width, height = rgb.size
    heat = Image.fromarray(heat_colormap(grid), mode="RGB").resize((width, height), resample=Image.NEAREST)
    mask = Image.fromarray((valid * 255).astype(np.uint8), mode="L").resize((width, height), resample=Image.NEAREST)
    rgb_arr = np.asarray(rgb).astype(np.float32)
    heat_arr = np.asarray(heat).astype(np.float32)
    alpha_map = np.asarray(mask).astype(np.float32) / 255.0 * float(alpha)
    out = rgb_arr * (1.0 - alpha_map[..., None]) + heat_arr * alpha_map[..., None]
    overlay = Image.fromarray(out.clip(0, 255).astype(np.uint8), mode="RGB").convert("RGBA")
    draw = ImageDraw.Draw(overlay, "RGBA")
    for x in range(1, grid.shape[1]):
        px = round(x * width / grid.shape[1])
        draw.line([(px, 0), (px, height)], fill=(255, 255, 255, 55), width=1)
    for y in range(1, grid.shape[0]):
        py = round(y * height / grid.shape[0])
        draw.line([(0, py), (width, py)], fill=(255, 255, 255, 55), width=1)
    return overlay.convert("RGB")


def ensure_dirs(output_root):
    dirs = {
        "json": output_root / "json",
        "heatmap_npy": output_root / "heatmap_npy",
        "heatmap_png": output_root / "heatmap_png",
        "qwen_input": output_root / "qwen_input",
        "raw_response": output_root / "raw_response",
        "parse_errors": output_root / "parse_errors",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def main():
    args = parse_args()
    if args.num_shards < 1:
        raise ValueError("--num-shards must be >= 1")
    if not (0 <= args.shard_index < args.num_shards):
        raise ValueError("--shard-index must be in [0, num_shards)")

    class_names = load_classes(args.class_json)
    records = list(iter_fmb_records(args.dataset_root, args.split))
    if args.max_samples > 0:
        records = records[: args.max_samples]
    if args.num_shards > 1:
        total = len(records)
        records = [record for idx, record in enumerate(records) if idx % args.num_shards == args.shard_index]
        print(f"[shard] {args.shard_index}/{args.num_shards}: {len(records)} of {total} records", flush=True)
    if not records:
        raise RuntimeError("No FMB records found.")

    output_root = Path(args.output_dir)
    dirs = ensure_dirs(output_root)
    token_size = (args.token_height, args.token_width)
    model = processor = None
    if not args.dry_run:
        model, processor = load_qwen3(args)

    for idx, record in enumerate(records, start=1):
        image_id = record["image_id"]
        json_path = dirs["json"] / f"{image_id}.json"
        if args.skip_existing and json_path.exists():
            print(f"[{idx}/{len(records)}] skip existing {image_id}", flush=True)
            continue

        label = read_fmb_label(record["label_path"], len(class_names))
        token_label = downsample_label(label, token_size)
        regions = connected_regions(token_label, IGNORE_LABEL, args.min_region_tokens)
        if not regions:
            print(f"[{idx}/{len(records)}] skip no regions {image_id}", flush=True)
            continue

        qwen_input_path = dirs["qwen_input"] / f"{image_id}.png"
        if args.reuse_qwen_input and qwen_input_path.exists():
            pass
        else:
            qwen_image = render_qwen_input(
                record["rgb_path"],
                record["thermal_path"],
                regions,
                class_names,
                token_size,
                args.qwen_panel_long_side,
            )
            if args.save_qwen_input or not args.dry_run:
                qwen_image.save(qwen_input_path)

        prompt = build_prompt(image_id, regions, class_names, token_size)
        if args.dry_run:
            policy = merge_response(image_id, regions, class_names, {"regions": []})
        else:
            combined = {"regions": []}
            region_chunks = chunk_regions(regions, args.regions_per_call)
            for chunk_idx, region_chunk in enumerate(region_chunks):
                prompt = build_prompt(image_id, region_chunk, class_names, token_size)
                response_text = call_qwen3(
                    model,
                    processor,
                    prompt,
                    qwen_input_path,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    use_cache=args.use_cache,
                    debug=args.debug,
                )
                suffix = f"_chunk{chunk_idx:03d}" if len(region_chunks) > 1 else ""
                (dirs["raw_response"] / f"{image_id}{suffix}.txt").write_text(response_text, encoding="utf-8")
                try:
                    response = parse_json_response(response_text)
                except json.JSONDecodeError as exc:
                    (dirs["parse_errors"] / f"{image_id}{suffix}.txt").write_text(response_text, encoding="utf-8")
                    raise ValueError(
                        f"Failed to parse Qwen JSON for {image_id} chunk {chunk_idx + 1}/{len(region_chunks)}. "
                        "Try a larger --max-new-tokens or smaller --regions-per-call."
                    ) from exc
                combined["regions"].extend(response.get("regions", []))
                if args.sleep > 0:
                    time.sleep(args.sleep)
            policy = merge_response(image_id, regions, class_names, combined)

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(policy, f, ensure_ascii=False, indent=2)

        grid, valid = policy_to_grid(policy, token_size)
        np.save(dirs["heatmap_npy"] / f"{image_id}.npy", grid.astype(np.float32))
        render_heatmap_overlay(record["rgb_path"], grid, valid, args.alpha).save(
            dirs["heatmap_png"] / f"{image_id}.png"
        )

        if args.sleep > 0 and args.dry_run:
            time.sleep(args.sleep)
        print(f"[{idx}/{len(records)}] wrote {image_id}", flush=True)

    print(f"done: output_dir={output_root}", flush=True)


if __name__ == "__main__":
    main()
