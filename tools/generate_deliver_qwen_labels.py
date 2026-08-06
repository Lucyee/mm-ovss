import argparse
import glob
import json
import os
import re

from PIL import Image
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor


MODALS = ["img", "depth", "event", "lidar"]


def modal_path(rgb_path, modal):
    if modal == "img":
        return rgb_path
    replacements = {
        "depth": ("/img/", "/hha/", "_rgb", "_depth"),
        "lidar": ("/img/", "/lidar/", "_rgb", "_lidar"),
        "event": ("/img/", "/event/", "_rgb", "_event"),
    }
    src_dir, dst_dir, src_name, dst_name = replacements[modal]
    return rgb_path.replace(src_dir, dst_dir).replace(src_name, dst_name)


def extract_json(text):
    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        raise ValueError(f"No JSON object found in model output: {text}")
    return json.loads(match.group(0))


def normalize_weights(weights, modals):
    values = {modal: float(weights.get(modal, 0.0)) for modal in modals}
    total = sum(max(v, 0.0) for v in values.values())
    if total <= 0:
        return {modal: 1.0 / len(modals) for modal in modals}
    return {modal: max(values[modal], 0.0) / total for modal in modals}


def has_complete_label(label, modals):
    if not isinstance(label, dict):
        return False
    try:
        values = [float(label[modal]) for modal in modals]
    except (KeyError, TypeError, ValueError):
        return False
    return all(value >= 0.0 for value in values) and sum(values) > 0.0


def save_results(results, output):
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    tmp_output = f"{output}.tmp"
    with open(tmp_output, "w") as f:
        json.dump(results, f, indent=2)
    os.replace(tmp_output, output)


def build_message(paths, modals):
    content = []
    for modal in modals:
        content.append({"type": "image", "image": Image.open(paths[modal]).convert("RGB")})
        content.append({"type": "text", "text": f"The previous image is the {modal} modality."})
    prompt = (
        "You are judging modality usefulness for open-vocabulary semantic segmentation in a driving scene. "
        "Return only a JSON object whose keys are the modality names and whose values are non-negative "
        "participation ratios that sum to 1. Consider visibility, geometry, edges, weather, and sensor failure. "
        f"Use exactly these keys: {', '.join(modals)}."
    )
    content.append({"type": "text", "text": prompt})
    return [{"role": "user", "content": content}]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/data/LuxiLi/DELIVER")
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument(
        "--model-path",
        default="/root/.cache/modelscope/hub/models/Qwen/Qwen2.5-VL-7B-Instruct",
        help="Local path to a downloaded Qwen VL model directory, e.g. /data/LuxiLi/models/Qwen2.5-VL-7B-Instruct.",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--modals", nargs="+", default=MODALS)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--torch-dtype",
        default="float16",
        choices=["auto", "bfloat16", "float16", "float32"],
        help="Model dtype. Use float16 on most NVIDIA GPUs; try float32 if the server crashes.",
    )
    parser.add_argument(
        "--attn-implementation",
        default="eager",
        choices=["eager", "sdpa", "flash_attention_2"],
        help="Use eager by default to avoid native attention kernel crashes on offline servers.",
    )
    args = parser.parse_args()

    root = os.path.abspath(args.root).replace("\\", "/")
    files = sorted(glob.glob(os.path.join(root, "img", "*", args.split, "*", "*.png")))
    files = [path.replace("\\", "/") for path in files]
    if args.limit > 0:
        files = files[: args.limit]

    results = {}
    if os.path.exists(args.output):
        with open(args.output, "r") as f:
            results = json.load(f)

    pending_files = []
    skipped = 0
    for rgb_path in files:
        key = os.path.relpath(rgb_path, root).replace("\\", "/")
        if has_complete_label(results.get(key), args.modals):
            skipped += 1
            continue
        pending_files.append(rgb_path)

    print(f"found {len(files)} images, skipped {skipped} existing labels, pending {len(pending_files)}")
    if not pending_files:
        print(f"nothing to do; all labels already exist in {args.output}")
        return

    if not os.path.isdir(args.model_path):
        raise FileNotFoundError(f"Local model directory does not exist: {args.model_path}")

    dtype_map = {
        "auto": "auto",
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }

    processor = AutoProcessor.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        local_files_only=True,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        torch_dtype=dtype_map[args.torch_dtype],
        device_map="auto",
        trust_remote_code=True,
        local_files_only=True,
        attn_implementation=args.attn_implementation,
    )
    if hasattr(model, "generation_config"):
        model.generation_config.do_sample = False
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None
    model.eval()

    for idx, rgb_path in enumerate(pending_files, start=1):
        key = os.path.relpath(rgb_path, root).replace("\\", "/")
        paths = {modal: modal_path(rgb_path, modal) for modal in args.modals}
        missing = [path for path in paths.values() if not os.path.exists(path)]
        if missing:
            raise FileNotFoundError(f"Missing modal files for {rgb_path}: {missing}")

        messages = build_message(paths, args.modals)
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images = [Image.open(paths[modal]).convert("RGB") for modal in args.modals]
        inputs = processor(text=[text], images=images, return_tensors="pt").to(model.device)

        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
            )
        generated = generated[:, inputs.input_ids.shape[1] :]
        decoded = processor.batch_decode(generated, skip_special_tokens=True)[0]
        results[key] = normalize_weights(extract_json(decoded), args.modals)

        if idx % 20 == 0:
            save_results(results, args.output)
            print(f"saved {len(results)} labels ({idx}/{len(pending_files)} pending processed)")

    save_results(results, args.output)
    print(f"wrote {len(results)} labels to {args.output}")


if __name__ == "__main__":
    main()
