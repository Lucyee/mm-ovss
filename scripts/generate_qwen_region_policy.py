import argparse
import base64
import importlib.util
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import deque

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def parse_args():
    parser = argparse.ArgumentParser(description="Generate Qwen region policy cache for RGB-X datasets.")
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--dataset-root", default="/data/LuxiLi")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--visualization-dir", default="")
    parser.add_argument("--modality", default="thermal")
    parser.add_argument("--prompt-profile", choices=("auto", "generic", "thermal", "depth", "sar"), default="auto")
    parser.add_argument("--model", default="qwen-vl-max")
    parser.add_argument("--backend", choices=("dashscope", "local"), default="dashscope")
    parser.add_argument("--api-base", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    parser.add_argument("--api-key-env", default="DASHSCOPE_API_KEY")
    parser.add_argument("--local-model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--local-device-map", default="auto")
    parser.add_argument("--local-torch-dtype", default="auto")
    parser.add_argument("--attn-implementation", default="eager")
    parser.add_argument("--min-pixels", type=int, default=256 * 28 * 28)
    parser.add_argument("--max-pixels", type=int, default=1280 * 28 * 28)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--token-height", type=int, default=24)
    parser.add_argument("--token-width", type=int, default=24)
    parser.add_argument("--min-region-tokens", type=int, default=2)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1, help="Split dataset into this many disjoint shards.")
    parser.add_argument("--shard-index", type=int, default=0, help="Current shard index in [0, num_shards).")
    parser.add_argument("--reuse-visualizations", action="store_true", help="Use existing visualization PNGs when available.")
    parser.add_argument("--use-source-images", action="store_true", help="Build the Qwen input from source-resolution RGB, X visualization, and GT-region overlay.")
    parser.add_argument("--region-overlay-dir", default="", help="Directory for GT-region overlay images used by --use-source-images.")
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Only write visualizations and region skeleton JSON.")
    return parser.parse_args()


def import_dataset(dataset_root):
    os.environ["DETECTRON2_DATASETS"] = dataset_root
    from detectron2.data import DatasetCatalog, MetadataCatalog

    register_path = os.path.join(REPO_ROOT, "cat_seg", "data", "datasets", "register_rgbx_sem_seg.py")
    spec = importlib.util.spec_from_file_location("register_rgbx_sem_seg", register_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return DatasetCatalog, MetadataCatalog


def read_sem_seg(record, ignore_label):
    sem_seg = np.asarray(Image.open(record["sem_seg_file_name"]))
    color_to_id = record.get("sem_seg_color_to_id")
    used_color_map = False
    if sem_seg.ndim == 3:
        if color_to_id:
            converted = np.full(sem_seg.shape[:2], ignore_label, dtype=np.int64)
            for color, class_id in color_to_id.items():
                rgb = np.asarray([int(v) for v in color.split(",")], dtype=sem_seg.dtype)
                converted[np.all(sem_seg[:, :, :3] == rgb, axis=-1)] = int(class_id)
            sem_seg = converted
            used_color_map = True
        else:
            channel = int(record.get("sem_seg_channel", 0))
            sem_seg = sem_seg[:, :, channel]
    sem_seg = sem_seg.astype(np.int64)
    id_map = record.get("sem_seg_id_map")
    if id_map and not used_color_map:
        default_id = int(record.get("sem_seg_id_map_default", ignore_label))
        converted = np.full(sem_seg.shape, default_id, dtype=np.int64)
        for raw_id, train_id in id_map.items():
            converted[sem_seg == int(raw_id)] = int(train_id)
        sem_seg = converted
    elif record.get("label_shift"):
        valid = sem_seg != ignore_label
        sem_seg[valid] = sem_seg[valid] + int(record["label_shift"])
        sem_seg[sem_seg < 0] = ignore_label
    return sem_seg


def downsample_label(label, size):
    img = Image.fromarray(label.astype(np.int32), mode="I")
    img = img.resize((size[1], size[0]), resample=Image.NEAREST)
    return np.asarray(img, dtype=np.int64)


def connected_regions(token_label, ignore_label, min_tokens):
    h, w = token_label.shape
    seen = np.zeros((h, w), dtype=bool)
    regions = []
    region_id = 1
    for y in range(h):
        for x in range(w):
            if seen[y, x] or token_label[y, x] == ignore_label:
                continue
            cls = int(token_label[y, x])
            queue = deque([(y, x)])
            seen[y, x] = True
            tokens = []
            while queue:
                cy, cx = queue.popleft()
                tokens.append([cy, cx])
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < h and 0 <= nx < w and not seen[ny, nx] and token_label[ny, nx] == cls:
                        seen[ny, nx] = True
                        queue.append((ny, nx))
            if len(tokens) >= min_tokens:
                regions.append({"region_id": region_id, "class_id": cls, "token_indices": tokens})
                region_id += 1
    return regions


def image_to_rgb(path):
    img = Image.open(path)
    if img.mode not in ("RGB", "RGBA"):
        arr = np.asarray(img).astype(np.float32)
        if arr.ndim == 2:
            lo, hi = np.percentile(arr, [1, 99]) if arr.size else (0, 1)
            arr = ((arr - lo) / max(hi - lo, 1e-6) * 255).clip(0, 255).astype(np.uint8)
            return Image.fromarray(arr, mode="L").convert("RGB")
    return img.convert("RGB")


def readable_font(size):
    for font_name in ("DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(font_name, size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def resolve_x_path(record, modality):
    if record.get("thermal_file_name"):
        return record["thermal_file_name"]
    modal_paths = record.get("modal_file_names", {})
    return modal_paths.get(modality) or modal_paths.get("thermal") or modal_paths.get("sar")


def render_visualization(record, x_path, regions, class_names, token_size):
    rgb = image_to_rgb(record["file_name"]).resize((384, 384))
    x_img = image_to_rgb(x_path).resize((384, 384))
    overlay = rgb.copy()
    draw = ImageDraw.Draw(overlay, "RGBA")
    scale_y = overlay.height / token_size[0]
    scale_x = overlay.width / token_size[1]
    font = readable_font(12)
    for region in regions:
        color = (
            (region["region_id"] * 53) % 255,
            (region["region_id"] * 97) % 255,
            (region["region_id"] * 193) % 255,
            95,
        )
        ys = [t[0] for t in region["token_indices"]]
        xs = [t[1] for t in region["token_indices"]]
        box = [min(xs) * scale_x, min(ys) * scale_y, (max(xs) + 1) * scale_x, (max(ys) + 1) * scale_y]
        draw.rectangle(box, outline=color[:3] + (255,), fill=color, width=2)
        cls_name = class_names[region["class_id"]] if 0 <= region["class_id"] < len(class_names) else f"class_{region['class_id']}"
        draw.text((box[0] + 3, box[1] + 3), f"{region['region_id']}:{region['class_id']}:{cls_name}", fill=(255, 255, 255, 255), font=font)

    canvas = Image.new("RGB", (384 * 3, 420), "white")
    canvas.paste(rgb, (0, 36))
    canvas.paste(x_img, (384, 36))
    canvas.paste(overlay.convert("RGB"), (768, 36))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 10), "RGB", fill=(0, 0, 0), font=font)
    draw.text((392, 10), "X modality", fill=(0, 0, 0), font=font)
    draw.text((776, 10), "GT token regions", fill=(0, 0, 0), font=font)
    return canvas


def render_region_overlay(record, regions, class_names, token_size):
    overlay = image_to_rgb(record["file_name"])
    draw = ImageDraw.Draw(overlay, "RGBA")
    scale_y = overlay.height / token_size[0]
    scale_x = overlay.width / token_size[1]
    font = readable_font(max(12, int(round(min(overlay.size) / 32))))
    line_width = max(2, int(round(min(overlay.size) / 320)))
    for region in regions:
        color = (
            (region["region_id"] * 53) % 255,
            (region["region_id"] * 97) % 255,
            (region["region_id"] * 193) % 255,
            80,
        )
        ys = [t[0] for t in region["token_indices"]]
        xs = [t[1] for t in region["token_indices"]]
        box = [min(xs) * scale_x, min(ys) * scale_y, (max(xs) + 1) * scale_x, (max(ys) + 1) * scale_y]
        draw.rectangle(box, outline=color[:3] + (255,), fill=color, width=line_width)
        cls_name = class_names[region["class_id"]] if 0 <= region["class_id"] < len(class_names) else f"class_{region['class_id']}"
        draw.text((box[0] + 4, box[1] + 4), f"{region['region_id']}:{region['class_id']}:{cls_name}", fill=(255, 255, 255, 255), font=font)
    return overlay


def save_x_visualization(x_path, output_path):
    image_to_rgb(x_path).save(output_path)


def render_source_visualization(record, x_path, regions, class_names, token_size):
    rgb = image_to_rgb(record["file_name"])
    x_img = image_to_rgb(x_path).resize(rgb.size)
    overlay = render_region_overlay(record, regions, class_names, token_size)
    font = readable_font(max(14, int(round(min(rgb.size) / 28))))
    header = max(40, int(round(min(rgb.size) / 12)))
    canvas = Image.new("RGB", (rgb.width * 3, rgb.height + header), "white")
    canvas.paste(rgb, (0, header))
    canvas.paste(x_img, (rgb.width, header))
    canvas.paste(overlay.convert("RGB"), (rgb.width * 2, header))
    draw = ImageDraw.Draw(canvas)
    y = max(6, (header - font.size) // 2 if hasattr(font, "size") else 8)
    draw.text((8, y), "RGB", fill=(0, 0, 0), font=font)
    draw.text((rgb.width + 8, y), "Thermal", fill=(0, 0, 0), font=font)
    draw.text((rgb.width * 2 + 8, y), "GT token regions", fill=(0, 0, 0), font=font)
    return canvas


def image_data_url(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def ensure_image_list(images):
    if isinstance(images, (str, Image.Image)):
        images = [images]
    result = []
    for image in images:
        if isinstance(image, str):
            result.append(image_to_rgb(image))
        else:
            result.append(image.convert("RGB"))
    return result


PROMPT_FILES = {
    "thermal": os.path.join(REPO_ROOT, "notes", "thermal prompt.md"),
}

MODALITY_PROMPTS = {
    "generic": "",
    "depth": "",
    "sar": "",
}


def resolve_prompt_profile(modality, prompt_profile):
    if prompt_profile != "auto":
        return prompt_profile
    name = modality.lower().replace("-", "_")
    if any(key in name for key in ("thermal", "infrared", "ir", "rgb_t", "rgb_thermal")):
        return "thermal"
    if any(key in name for key in ("depth", "hha", "rgb_d", "rgb_depth")):
        return "depth"
    if any(key in name for key in ("sar", "radar")):
        return "sar"
    return "generic"


def load_modality_prompt(profile):
    path = PROMPT_FILES.get(profile)
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()
    return MODALITY_PROMPTS.get(profile, "")


def region_prompt_item(region, class_names, token_size):
    cls = region["class_id"]
    token_h, token_w = token_size
    tokens = region["token_indices"]
    ys = [int(t[0]) for t in tokens]
    xs = [int(t[1]) for t in tokens]
    if xs and ys:
        top = min(ys)
        left = min(xs)
        bottom = max(ys) + 1
        right = max(xs) + 1
        grid_bbox_yx = [top, left, bottom, right]
        norm_bbox_xyxy = [
            round(left / max(token_w, 1), 4),
            round(top / max(token_h, 1), 4),
            round(right / max(token_w, 1), 4),
            round(bottom / max(token_h, 1), 4),
        ]
    else:
        grid_bbox_yx = []
        norm_bbox_xyxy = []
    return {
        "region_id": region["region_id"],
        "class_id": cls,
        "class_name": class_names[cls] if 0 <= cls < len(class_names) else f"class_{cls}",
        "num_tokens": len(tokens),
        "grid_bbox_yx": grid_bbox_yx,
        "norm_bbox_xyxy": norm_bbox_xyxy,
    }


def build_prompt(record, modality, prompt_profile, regions, class_names, token_size, use_source_images=False):
    compact_regions = []
    for region in regions:
        compact_regions.append(region_prompt_item(region, class_names, token_size))
    resolved_profile = resolve_prompt_profile(modality, prompt_profile)
    modality_prompt = load_modality_prompt(resolved_profile)
    if use_source_images:
        layout = (
            "The image is a high-resolution three-panel visualization built from the source images: "
            "left RGB, middle X modality, right GT token-region overlay. "
            "The three panels share coordinates. The overlay marks region_id:class_id:class_name and region extent. "
            "Use the right overlay only to locate each numbered region; judge visual evidence from the left RGB and middle X panels. "
        )
    else:
        layout = (
            "The image has three panels: left RGB, middle X modality, right GT token regions. "
            "RGB and X share coordinates. The right panel marks region_id:class_id:class_name and region extent. "
            "Use the right panel only to locate each numbered region; judge visual evidence from the RGB and X panels. "
        )
    prompt = (
        "You are labeling an offline region policy cache for RGB+X semantic segmentation.\n"
        f"{layout}"
        "For every listed region, score X reliability, X utility over RGB, and confidence.\n"
        f"Image id: {record.get('image_id')}. X modality: {modality}.\n"
        "Each region includes grid_bbox_yx=[top,left,bottom,right] in the token grid and "
        "norm_bbox_xyxy=[left,top,right,bottom] normalized within each image/panel; use them to inspect the local area.\n"
        f"Regions: {json.dumps(compact_regions, ensure_ascii=False)}\n"
    )
    if modality_prompt:
        prompt += f"Modality-specific rules:\n{modality_prompt}\n"
    prompt += (
        "Return only compact valid JSON. Do not add markdown or extra text. "
        "Do not include token_indices. "
        "For each region include one short reason sentence. "
        "Schema: {\"image_id\":\"...\",\"modality\":\"...\",\"regions\":["
        "{\"region_id\":1,\"x_reliability\":0.0,\"x_utility\":0.0,\"confidence\":0.0,"
        "\"reason\":\"short sentence\"}"
        "]}. x_reliability and x_utility must be one of 0.00, 0.25, 0.50, 0.75, 1.00. "
        "confidence must be a number in [0,1]."
    )
    return prompt


def call_qwen(args, prompt, images):
    api_key = os.getenv(args.api_key_env)
    if not api_key:
        raise RuntimeError(f"Missing API key environment variable: {args.api_key_env}")
    content = [{"type": "text", "text": prompt}]
    for image in ensure_image_list(images):
        content.append({"type": "image_url", "image_url": {"url": image_data_url(image)}})
    payload = {
        "model": args.model,
        "messages": [
            {
                "role": "user",
                "content": content,
            }
        ],
        "temperature": 0,
    }
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        args.api_base.rstrip("/") + "/chat/completions",
        data=data,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Qwen API error {exc.code}: {body}") from exc
    return result["choices"][0]["message"]["content"]


def _load_local_qwen(args, state):
    if state:
        return state
    try:
        import torch
        from qwen_vl_utils import process_vision_info
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    except Exception as exc:
        raise RuntimeError(
            "Local Qwen2.5-VL backend requires: transformers, accelerate, qwen-vl-utils, torch"
        ) from exc

    if torch.cuda.is_available():
        try:
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
        except Exception:
            pass

    dtype = args.local_torch_dtype
    if dtype != "auto":
        dtype = getattr(torch, dtype)
    if args.debug:
        print("[debug] loading local qwen model", flush=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.local_model,
        torch_dtype=dtype,
        device_map=args.local_device_map,
        attn_implementation=args.attn_implementation,
    )
    if args.debug:
        print("[debug] loading local qwen processor", flush=True)
    processor = AutoProcessor.from_pretrained(
        args.local_model,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
    )
    if args.debug:
        print("[debug] local qwen loaded", flush=True)
    state.update({"model": model, "processor": processor, "process_vision_info": process_vision_info})
    return state


def call_local_qwen(args, prompt, image_paths, state):
    state = _load_local_qwen(args, state)
    model = state["model"]
    processor = state["processor"]
    process_vision_info = state["process_vision_info"]
    if isinstance(image_paths, str):
        image_paths = [image_paths]
    image_paths = [os.path.abspath(path) for path in image_paths]
    content = [{"type": "image", "image": path} for path in image_paths]
    content.append({"type": "text", "text": prompt})
    messages = [
        {
            "role": "user",
            "content": content,
        }
    ]
    if args.debug:
        print(f"[debug] applying chat template for {', '.join(image_paths)}", flush=True)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if args.debug:
        print("[debug] processing vision inputs", flush=True)
    image_inputs, video_inputs = process_vision_info(messages)
    if args.debug:
        image_count = len(image_inputs) if image_inputs is not None else 0
        print(f"[debug] vision image inputs: {image_count}", flush=True)
        for image_idx, image_input in enumerate(image_inputs or []):
            size = getattr(image_input, "size", None)
            mode = getattr(image_input, "mode", None)
            if size is not None:
                print(f"[debug] vision image {image_idx}: size={size}, mode={mode}", flush=True)
    if not image_inputs:
        raise RuntimeError(f"Local Qwen received no image input for {image_paths}")
    if args.debug:
        print("[debug] building processor tensors", flush=True)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    device = getattr(model, "device", None)
    if device is None:
        device = next(model.parameters()).device
    if args.debug:
        print(f"[debug] moving inputs to {device}", flush=True)
    inputs = inputs.to(device)
    if args.debug:
        print("[debug] generating", flush=True)
    generated_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
    if args.debug:
        print("[debug] decoding", flush=True)
    generated_ids = [
        output_ids[len(input_ids):]
        for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
    ]
    return processor.batch_decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]


def extract_json_text(text):
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.S)
    if fenced:
        text = fenced.group(1).strip()
    start = text.find("{")
    if start >= 0:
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
        if start > 0:
            text = text[start:]
    return text


def repair_json_text(text):
    repaired = text
    # Common VLM failure: adjacent JSON objects or fields on new lines without commas.
    repaired = re.sub(r"}\s*(?=\{)", "},", repaired)
    repaired = re.sub(r"(\]|\}|\d|true|false|null)\s*\n\s*(\")", r"\1,\n\2", repaired)
    repaired = re.sub(r"(\")\s*\n\s*(\"[A-Za-z_][A-Za-z0-9_]*\"\s*:)", r"\1,\n\2", repaired)
    repaired = re.sub(r",\s*([\]}])", r"\1", repaired)
    return repaired


def parse_json_response(text):
    text = extract_json_text(text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        repaired = repair_json_text(text)
        if repaired != text:
            return json.loads(repaired)
    return json.loads(text)


def merge_policy(record, modality, regions, response, class_names):
    by_id = {int(r.get("region_id")): r for r in response.get("regions", [])}
    merged = {"image_id": str(record.get("image_id")), "modality": modality, "regions": []}
    for region in regions:
        pred = by_id.get(region["region_id"])
        if not pred:
            continue
        cls = int(region["class_id"])
        merged["regions"].append(
            {
                "region_id": region["region_id"],
                "dataset_class_id": cls,
                "class_name": class_names[cls] if 0 <= cls < len(class_names) else f"class_{cls}",
                "token_indices": region["token_indices"],
                "x_reliability": float(pred.get("x_reliability", 0.0)),
                "x_utility": float(pred.get("x_utility", 0.0)),
                "confidence": float(pred.get("confidence", 0.0)),
                "reason": pred.get("reason", ""),
            }
        )
    return merged


def main():
    args = parse_args()
    if args.num_shards < 1:
        raise ValueError("--num-shards must be >= 1")
    if not (0 <= args.shard_index < args.num_shards):
        raise ValueError("--shard-index must be in [0, num_shards)")

    DatasetCatalog, MetadataCatalog = import_dataset(args.dataset_root)
    records = DatasetCatalog.get(args.dataset_name)
    if args.max_samples > 0:
        records = records[: args.max_samples]
    total_records = len(records)
    if args.num_shards > 1:
        records = [record for idx, record in enumerate(records) if idx % args.num_shards == args.shard_index]
        print(
            f"[shard] index {args.shard_index}/{args.num_shards}, "
            f"assigned {len(records)} of {total_records} records",
            flush=True,
        )
    meta = MetadataCatalog.get(args.dataset_name)
    class_names = list(meta.stuff_classes)
    ignore_label = meta.ignore_label

    os.makedirs(args.output_dir, exist_ok=True)
    vis_dir = args.visualization_dir or os.path.join(args.output_dir, "_visualizations")
    os.makedirs(vis_dir, exist_ok=True)

    token_size = (args.token_height, args.token_width)
    local_qwen_state = {}
    for idx, record in enumerate(records):
        image_id = str(record.get("image_id", idx))
        output_path = os.path.join(args.output_dir, f"{image_id}.json")
        if args.skip_existing and os.path.exists(output_path):
            if args.debug:
                print(f"[skip-existing] {output_path}", flush=True)
            continue
        x_path = resolve_x_path(record, args.modality)
        if not x_path:
            print(f"[skip] missing X path for {image_id}")
            continue
        label = read_sem_seg(record, ignore_label)
        token_label = downsample_label(label, token_size)
        regions = connected_regions(token_label, ignore_label, args.min_region_tokens)
        if not regions:
            print(f"[skip] no valid regions for {image_id}")
            continue

        vis_path = os.path.join(vis_dir, f"{image_id}.png")
        qwen_images = vis_path
        vis = None
        if args.use_source_images:
            overlay_dir = args.region_overlay_dir or os.path.join(args.output_dir, "_region_overlays")
            os.makedirs(overlay_dir, exist_ok=True)
            x_vis_dir = os.path.join(overlay_dir, "_x_visualized")
            source_vis_dir = os.path.join(overlay_dir, "_source_visualizations")
            os.makedirs(x_vis_dir, exist_ok=True)
            os.makedirs(source_vis_dir, exist_ok=True)
            overlay_path = os.path.join(overlay_dir, f"{image_id}.png")
            x_vis_path = os.path.join(x_vis_dir, f"{image_id}.png")
            source_vis_path = os.path.join(source_vis_dir, f"{image_id}.png")
            if not (args.reuse_visualizations and os.path.exists(overlay_path)):
                render_region_overlay(record, regions, class_names, token_size).save(overlay_path)
            if not (args.reuse_visualizations and os.path.exists(x_vis_path)):
                save_x_visualization(x_path, x_vis_path)
            if not (args.reuse_visualizations and os.path.exists(source_vis_path)):
                render_source_visualization(record, x_path, regions, class_names, token_size).save(source_vis_path)
            qwen_images = source_vis_path
        else:
            if args.reuse_visualizations and os.path.exists(vis_path):
                pass
            else:
                vis = render_visualization(record, x_path, regions, class_names, token_size)
                vis.save(vis_path)

        if args.dry_run:
            policy = {
                "image_id": image_id,
                "modality": args.modality,
                "regions": [
                    {
                        "region_id": r["region_id"],
                        "dataset_class_id": r["class_id"],
                        "class_name": class_names[r["class_id"]] if 0 <= r["class_id"] < len(class_names) else f"class_{r['class_id']}",
                        "token_indices": r["token_indices"],
                        "x_reliability": 0.0,
                        "x_utility": 0.0,
                        "confidence": 0.0,
                    }
                    for r in regions
                ],
            }
        else:
            prompt = build_prompt(
                record,
                args.modality,
                args.prompt_profile,
                regions,
                class_names,
                token_size,
                args.use_source_images,
            )
            if args.backend == "local":
                response_text = call_local_qwen(args, prompt, qwen_images, local_qwen_state)
            else:
                if args.use_source_images:
                    response_input = qwen_images
                elif vis is None:
                    vis = Image.open(vis_path).convert("RGB")
                    response_input = vis
                else:
                    response_input = vis
                response_text = call_qwen(args, prompt, response_input)
            try:
                response = parse_json_response(response_text)
            except json.JSONDecodeError as exc:
                parse_error_dir = os.path.join(args.output_dir, "_parse_errors")
                os.makedirs(parse_error_dir, exist_ok=True)
                raw_path = os.path.join(parse_error_dir, f"{image_id}.txt")
                with open(raw_path, "w", encoding="utf-8") as f:
                    f.write(response_text)
                raise ValueError(
                    f"Failed to parse Qwen JSON for image_id={image_id}. "
                    f"Raw response saved to {raw_path}. "
                    "Retry with a larger --max-new-tokens if the response was truncated."
                ) from exc
            policy = merge_policy(record, args.modality, regions, response, class_names)
            if args.sleep > 0:
                time.sleep(args.sleep)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(policy, f, ensure_ascii=False, indent=2)
        print(f"[{idx + 1}/{len(records)}] wrote {output_path}")


if __name__ == "__main__":
    main()
