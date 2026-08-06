#!/usr/bin/env python3
import argparse
import os
import sys
from collections import Counter

import numpy as np
from PIL import Image


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)


def import_rgbx_registry():
    import cat_seg.data.datasets.register_rgbx_sem_seg  # noqa: F401
    from detectron2.data import DatasetCatalog, MetadataCatalog
    return DatasetCatalog, MetadataCatalog


def unique_preview(values, limit=30):
    values = sorted(values)
    if len(values) <= limit:
        return values
    return values[:limit] + [f"...(+{len(values) - limit})"]


def read_raw_label(path):
    with Image.open(path) as image:
        return np.array(image)


def map_label(raw, record, ignore_label):
    label = raw
    color_to_id = record.get("sem_seg_color_to_id")
    used_color_map = False
    if label.ndim == 3:
        if color_to_id:
            converted = np.full(label.shape[:2], ignore_label, dtype=np.int64)
            for color, class_id in color_to_id.items():
                rgb = np.asarray([int(v) for v in color.split(",")], dtype=label.dtype)
                converted[np.all(label[:, :, :3] == rgb, axis=-1)] = int(class_id)
            label = converted
            used_color_map = True
        else:
            channel = int(record.get("sem_seg_channel", 0))
            label = label[:, :, channel]
    label = label.astype(np.int64)
    id_map = record.get("sem_seg_id_map")
    if id_map and not used_color_map:
        default_id = int(record.get("sem_seg_id_map_default", ignore_label))
        converted = np.full(label.shape, default_id, dtype=np.int64)
        for raw_id, train_id in id_map.items():
            converted[label == int(raw_id)] = int(train_id)
        label = converted
    elif record.get("label_shift"):
        valid = label != ignore_label
        label[valid] = label[valid] + int(record["label_shift"])
        label[label < 0] = ignore_label
    return label


def update_counter(counter, array):
    values, counts = np.unique(array, return_counts=True)
    for value, count in zip(values.tolist(), counts.tolist()):
        counter[int(value)] += int(count)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--num-samples", type=int, default=20)
    parser.add_argument("--show-files", action="store_true")
    args = parser.parse_args()

    DatasetCatalog, MetadataCatalog = import_rgbx_registry()
    records = DatasetCatalog.get(args.dataset_name)
    meta = MetadataCatalog.get(args.dataset_name)
    ignore_label = int(meta.ignore_label)
    num_classes = len(meta.stuff_classes)

    raw_counter = Counter()
    mapped_counter = Counter()
    color_counter = Counter()
    checked = 0
    for record in records[: args.num_samples]:
        raw = read_raw_label(record["sem_seg_file_name"])
        if raw.ndim == 3:
            colors, counts = np.unique(raw[:, :, :3].reshape(-1, 3), axis=0, return_counts=True)
            for color, count in zip(colors.tolist(), counts.tolist()):
                color_counter[tuple(int(x) for x in color)] += int(count)
        else:
            update_counter(raw_counter, raw)
        mapped = map_label(raw, record, ignore_label)
        update_counter(mapped_counter, mapped)
        checked += 1
        if args.show_files:
            print(f"[{checked}] {record['sem_seg_file_name']}")

    print(f"dataset: {args.dataset_name}")
    print(f"samples: {checked}/{len(records)}")
    print(f"classes({num_classes}): {meta.stuff_classes}")
    print(f"ignore_label: {ignore_label}")
    if color_counter:
        print(f"raw RGB colors: {unique_preview(color_counter.keys())}")
    else:
        print(f"raw label ids: {unique_preview(raw_counter.keys())}")
    print(f"mapped ids: {unique_preview(mapped_counter.keys())}")
    invalid = [k for k in mapped_counter if k != ignore_label and (k < 0 or k >= num_classes)]
    print(f"invalid mapped ids outside [0,{num_classes - 1}] except ignore: {unique_preview(invalid)}")
    print("mapped pixel counts:")
    for key in sorted(mapped_counter):
        name = "ignore" if key == ignore_label else (meta.stuff_classes[key] if 0 <= key < num_classes else "invalid")
        print(f"  {key}: {mapped_counter[key]} ({name})")


if __name__ == "__main__":
    main()
