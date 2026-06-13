# Copyright (c) Facebook, Inc. and its affiliates.
import glob
import json
import os

from detectron2.data import DatasetCatalog, MetadataCatalog
from PIL import Image


DELIVER_CATEGORIES = [
    "Building",
    "Fence",
    "Other",
    "Pedestrian",
    "Pole",
    "RoadLine",
    "Road",
    "SideWalk",
    "Vegetation",
    "Cars",
    "Wall",
    "TrafficSign",
    "Sky",
    "Ground",
    "Bridge",
    "RailTrack",
    "GroundRail",
    "TrafficLight",
    "Static",
    "Dynamic",
    "Water",
    "Terrain",
    "TwoWheeler",
    "Bus",
    "Truck",
]

DELIVER_PALETTE = [
    [70, 70, 70],
    [100, 40, 40],
    [55, 90, 80],
    [220, 20, 60],
    [153, 153, 153],
    [157, 234, 50],
    [128, 64, 128],
    [244, 35, 232],
    [107, 142, 35],
    [0, 0, 142],
    [102, 102, 156],
    [220, 220, 0],
    [70, 130, 180],
    [81, 0, 81],
    [150, 100, 100],
    [230, 150, 140],
    [180, 165, 180],
    [250, 170, 30],
    [110, 190, 160],
    [170, 120, 50],
    [45, 60, 150],
    [145, 170, 100],
    [0, 0, 230],
    [0, 60, 100],
    [0, 0, 70],
]


def _modal_path(rgb_path, modal):
    if modal == "img":
        return rgb_path
    replacements = {
        "depth": ("/img/", "/hha/", "_rgb", "_depth"),
        "lidar": ("/img/", "/lidar/", "_rgb", "_lidar"),
        "event": ("/img/", "/event/", "_rgb", "_event"),
    }
    src_dir, dst_dir, src_name, dst_name = replacements[modal]
    return rgb_path.replace(src_dir, dst_dir).replace(src_name, dst_name)


def _label_path(rgb_path):
    return rgb_path.replace("/img/", "/semantic/").replace("_rgb", "_semantic")


def _load_qwen_labels(path):
    if not path:
        return {}
    with open(path, "r") as f:
        return json.load(f)


def load_deliver_sem_seg(root, split, modals, qwen_labels="", case=""):
    pattern = os.path.join(root, "img", "*", split, "*", "*.png")
    files = sorted(glob.glob(pattern))
    if case:
        files = [f for f in files if case in f]

    qwen = _load_qwen_labels(qwen_labels)
    dataset_dicts = []
    for idx, rgb_path in enumerate(files):
        rgb_path = rgb_path.replace("\\", "/")
        label_path = _label_path(rgb_path)
        with Image.open(rgb_path) as image:
            width, height = image.size
        with Image.open(label_path) as sem_seg:
            sem_seg_width, sem_seg_height = sem_seg.size
        record = {
            "file_name": rgb_path,
            "sem_seg_file_name": label_path,
            "image_id": idx,
            "height": height,
            "width": width,
            "sem_seg_height": sem_seg_height,
            "sem_seg_width": sem_seg_width,
            "modal_file_names": {modal: _modal_path(rgb_path, modal) for modal in modals},
        }

        keys = [
            rgb_path,
            os.path.relpath(rgb_path, root).replace("\\", "/"),
            os.path.splitext(os.path.basename(rgb_path))[0],
        ]
        for key in keys:
            if key in qwen:
                record["qwen_modal_weights"] = qwen[key]
                break
        dataset_dicts.append(record)
    return dataset_dicts


def register_deliver(root="/data/LuxiLi/DELIVER", modals=None, qwen_labels="", case=""):
    modals = modals or ["img", "depth", "event", "lidar"]
    for split in ["train", "val", "test"]:
        name = f"deliver_{split}_sem_seg"
        if name in DatasetCatalog.list():
            DatasetCatalog.remove(name)
        DatasetCatalog.register(
            name,
            lambda split=split: load_deliver_sem_seg(root, split, modals, qwen_labels, case),
        )
        metadata = MetadataCatalog.get(name)
        for attr in ["stuff_classes", "stuff_colors", "evaluator_type", "ignore_label", "dirname", "modals"]:
            if hasattr(metadata, attr):
                delattr(metadata, attr)
        metadata.set(
            stuff_classes=DELIVER_CATEGORIES,
            stuff_colors=DELIVER_PALETTE,
            evaluator_type="sem_seg",
            ignore_label=255,
            dirname=root,
            modals=modals,
        )


register_deliver()
