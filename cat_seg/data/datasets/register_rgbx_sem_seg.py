import glob
import json
import os

from PIL import Image

from detectron2.data import DatasetCatalog, MetadataCatalog


IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
DATASETS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "datasets"))


def _colors(n):
    return [[(37 * i) % 256, (17 * i + 97) % 256, (29 * i + 53) % 256] for i in range(n)]


def _load_classes(filename):
    path = os.path.join(DATASETS_DIR, filename)
    with open(path, "r", encoding="utf-8") as f:
        classes = json.load(f)
    if not isinstance(classes, list) or not classes:
        raise ValueError(f"Class json must be a non-empty list: {path}")
    return classes


MFNET_CLASSES = _load_classes("MFNet.json")
FMB_CLASSES = _load_classes("FMB.json")
FT_CLASSES = _load_classes("FT.json")
MCUBES_CLASSES = _load_classes("MCubeS.json")
KP_CLASSES = _load_classes("KP.json")
NYU40_CLASSES = _load_classes("NYU40.json")
SUNRGBD37_CLASSES = _load_classes("SUNRGBD37.json")
SCANNET20_CLASSES = _load_classes("ScanNet20.json")
STANFORD13_CLASSES = _load_classes("Stanford2D3DS13.json")
EARTHMISS_CLASSES = _load_classes("EarthMiss.json")
PIE_CLASSES = _load_classes("PIE.json")
DDSK_CLASSES = _load_classes("DDSK.json")
DDCH_CLASSES = _load_classes("DDCH.json")
OEM_CLASSES = _load_classes("OEM.json")
MFNET_PALETTE = [
    [64, 0, 128],     # car
    [64, 64, 0],      # person
    [0, 128, 192],    # bike
    [0, 0, 192],      # curve
    [128, 128, 0],    # car stop
    [64, 64, 128],    # guardrail
    [192, 128, 128],  # color cone
    [192, 64, 0],     # bump
]
EARTHMISS_PALETTE = [
    [255, 255, 255], [255, 0, 0], [255, 255, 0], [0, 0, 255],
    [159, 129, 183], [0, 255, 0], [255, 195, 128], [165, 0, 165],
]


def _register(name, loader, classes, colors=None, ignore_label=255, extra_meta=None):
    if name in DatasetCatalog.list():
        DatasetCatalog.remove(name)
    DatasetCatalog.register(name, loader)
    meta = {
        "stuff_classes": classes,
        "stuff_colors": colors or _colors(len(classes)),
        "evaluator_type": "sem_seg",
        "ignore_label": ignore_label,
    }
    if extra_meta:
        meta.update(extra_meta)
    MetadataCatalog.get(name).set(**meta)


def _limit(records):
    max_samples = int(os.getenv("CATSEG_MAX_SAMPLES", "0") or 0)
    return records[:max_samples] if max_samples > 0 else records


def _norm(path):
    return path.replace("\\", "/")


def _split_ids(path):
    if not path or not os.path.exists(path):
        return []
    ids = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ids.append(line.split()[0])
    return ids


def _resolve(root, item, suffix="", exts=IMAGE_EXTS):
    if not item:
        return None
    item = item.replace("\\", "/")
    if os.path.isabs(item) and os.path.exists(item):
        return _norm(item)
    candidates = []
    base = os.path.basename(item)
    stem, ext = os.path.splitext(base)
    rel = item if ext else item + suffix
    if ext:
        candidates.append(os.path.join(root, rel))
        if suffix and not stem.endswith(suffix):
            candidates.append(os.path.join(root, stem + suffix + ext))
    else:
        candidates.extend(os.path.join(root, rel + e) for e in exts)
        candidates.extend(os.path.join(root, stem + suffix + e) for e in exts)
    for path in candidates:
        if os.path.exists(path):
            return _norm(path)
    recursive = glob.glob(os.path.join(root, "**", stem + suffix + ".*"), recursive=True)
    return _norm(recursive[0]) if recursive else _norm(candidates[0])


def _image_size(path):
    if not path or not os.path.exists(path):
        return {}
    with Image.open(path) as image:
        width, height = image.size
    return {"height": height, "width": width}


def _record(
    image_path,
    label_path,
    aux_path=None,
    image_id=None,
    aux_is_metric_depth=False,
    label_shift=0,
    color_to_id=None,
    id_map=None,
    id_map_default=None,
    label_channel=None,
    x_modality=None,
):
    record = {
        "file_name": _norm(image_path),
        "sem_seg_file_name": _norm(label_path),
        "image_id": image_id or os.path.splitext(os.path.basename(image_path))[0],
    }
    record.update(_image_size(image_path))
    if aux_path:
        record["thermal_file_name"] = _norm(aux_path)
        record["aux_is_metric_depth"] = bool(aux_is_metric_depth)
    if x_modality:
        record["x_modality"] = x_modality
    if label_shift:
        record["label_shift"] = label_shift
    if color_to_id:
        record["sem_seg_color_to_id"] = color_to_id
    if id_map:
        record["sem_seg_id_map"] = {str(k): int(v) for k, v in id_map.items()}
    if id_map_default is not None:
        record["sem_seg_id_map_default"] = int(id_map_default)
    if label_channel is not None:
        record["sem_seg_channel"] = int(label_channel)
    return record


def _from_split(split_file, image_root, label_root, aux_root=None, label_suffix="", aux_suffix="", **kwargs):
    records = []
    for item in _split_ids(split_file):
        stem = os.path.splitext(os.path.basename(item))[0]
        image_path = _resolve(image_root, item)
        label_path = _resolve(label_root, item, suffix=label_suffix)
        aux_path = _resolve(aux_root, item, suffix=aux_suffix) if aux_root else None
        records.append(_record(image_path, label_path, aux_path, image_id=stem, **kwargs))
    return _limit(records)


def _from_kp_split(kp_root, split, **kwargs):
    split_file = os.path.join(kp_root, f"{split}.txt")
    items = _split_ids(split_file)
    if not items and split in ("train", "val", "test"):
        items = _split_ids(os.path.join(kp_root, f"{split}_day.txt"))
        items += _split_ids(os.path.join(kp_root, f"{split}_night.txt"))

    records = []
    for item in items:
        norm_item = item.replace("\\", "/")
        parts = norm_item.split("/")
        if len(parts) >= 4 and parts[-2] in ("visible", "lwir"):
            set_id, video_id, frame = parts[-4], parts[-3], parts[-1]
        elif len(parts) >= 3:
            set_id, video_id, frame = parts[-3], parts[-2], parts[-1]
        else:
            stem = os.path.splitext(os.path.basename(norm_item))[0]
            fields = stem.split("_")
            if len(fields) < 3:
                raise ValueError(f"Invalid KP split item: {item}")
            set_id, video_id, frame = fields[0], fields[1], fields[2]

        frame_stem = os.path.splitext(os.path.basename(frame))[0]
        image_path = _resolve(os.path.join(kp_root, "images", set_id, video_id, "visible"), frame_stem)
        aux_path = _resolve(os.path.join(kp_root, "images", set_id, video_id, "lwir"), frame_stem)
        label_name = norm_item if os.path.splitext(norm_item)[1] else f"{set_id}_{video_id}_{frame_stem}.png"
        if "/" in label_name:
            label_name = f"{set_id}_{video_id}_{frame_stem}.png"
        label_path = _resolve(os.path.join(kp_root, "labels"), label_name)
        records.append(
            _record(
                image_path,
                label_path,
                aux_path,
                image_id=f"{set_id}_{video_id}_{frame_stem}",
                x_modality="thermal",
                **kwargs,
            )
        )
    return _limit(records)


def _from_dirs(image_root, label_root, aux_root=None, label_suffix="", aux_suffix="", recursive=False, **kwargs):
    pattern = "**/*" if recursive else "*"
    files = []
    for ext in IMAGE_EXTS:
        files.extend(glob.glob(os.path.join(image_root, pattern + ext), recursive=recursive))
    records = []
    for image_path in sorted(files):
        stem = os.path.splitext(os.path.basename(image_path))[0]
        label_path = _resolve(label_root, stem, suffix=label_suffix)
        aux_path = _resolve(aux_root, stem, suffix=aux_suffix) if aux_root else None
        records.append(_record(image_path, label_path, aux_path, image_id=stem, **kwargs))
    return _limit(records)


def _resolve_first_existing(root, names):
    fallback = None
    for name in names:
        path = _resolve(root, name)
        fallback = fallback or path
        if os.path.exists(path):
            return path
    return fallback


def _from_freiburg_thermal_dirs(image_root, label_root, aux_root, **kwargs):
    files = []
    for ext in IMAGE_EXTS:
        files.extend(glob.glob(os.path.join(image_root, "*" + ext)))

    records = []
    for image_path in sorted(files):
        stem = os.path.splitext(os.path.basename(image_path))[0]
        label_path = _resolve(label_root, stem)

        aux_stems = []
        if stem.endswith("_rgb"):
            prefix = stem[:-4]
            aux_stems.append(prefix + "_ir")
            if prefix.endswith("0"):
                aux_stems.append(prefix[:-1] + "_ir")
        aux_stems.append(stem.replace("_rgb", "_ir"))
        aux_stems.append(stem)
        aux_path = _resolve_first_existing(aux_root, aux_stems)

        records.append(_record(image_path, label_path, aux_path, image_id=stem, **kwargs))
    return _limit(records)


def _color_map(palette, shift=-1):
    return {",".join(map(str, color)): idx + shift for idx, color in enumerate(palette, start=1)}


def _palette_to_id(palette):
    return {",".join(map(str, color)): idx for idx, color in enumerate(palette)}


def _hf_records(dataset_root, split, depth_root, classes, **kwargs):
    try:
        from datasets import load_from_disk
    except Exception:
        return []
    if not os.path.exists(dataset_root):
        return []
    try:
        ds = load_from_disk(dataset_root)
        if hasattr(ds, "keys") and split in ds:
            ds = ds[split]
    except Exception:
        return []

    def path_from(value):
        if isinstance(value, str):
            return value
        if isinstance(value, dict):
            return value.get("path")
        return getattr(value, "filename", None)

    records = []
    for idx, item in enumerate(ds):
        image_path = None
        label_path = None
        for key in ("image", "rgb", "file_name", "image_path"):
            image_path = path_from(item.get(key)) if isinstance(item, dict) else None
            if image_path:
                break
        for key in ("label", "annotation", "semantic", "sem_seg", "sem_seg_file_name"):
            label_path = path_from(item.get(key)) if isinstance(item, dict) else None
            if label_path:
                break
        if not image_path or not label_path:
            continue
        aux_path = os.path.join(depth_root, f"{idx:08d}.png")
        records.append(
            _record(
                image_path,
                label_path,
                aux_path,
                image_id=f"{idx:08d}",
                aux_is_metric_depth=True,
                x_modality="rgb_depth",
                **kwargs,
            )
        )
    return _limit(records)


def register_rgbt(root):
    mfnet = os.path.join(root, "mfnet")
    for split in ("train", "val", "test", "test_day", "test_night"):
        _register(
            f"mfnet_{split}_sem_seg",
            lambda s=split: _from_split(
                os.path.join(mfnet, f"{s}.txt"),
                os.path.join(mfnet, "processed", "RGB"),
                os.path.join(mfnet, "processed", "Label"),
                os.path.join(mfnet, "processed", "Thermal"),
                color_to_id=_palette_to_id(MFNET_PALETTE),
                x_modality="thermal",
            ),
            MFNET_CLASSES,
            colors=MFNET_PALETTE,
            ignore_label=255,
        )

    fmb = os.path.join(root, "FMB")
    for split in ("train", "test"):
        base = os.path.join(fmb, split)
        _register(
            f"fmb_{split}_sem_seg",
            lambda b=base: _from_dirs(
                os.path.join(b, "Visible"), os.path.join(b, "Label"), os.path.join(b, "Infrared"),
                id_map={i + 1: i for i in range(len(FMB_CLASSES))},
                x_modality="thermal",
            ),
            FMB_CLASSES,
        )

    ft = os.path.join(root, "freiburg thermal", "test")
    for part in ("day", "night"):
        base = os.path.join(ft, part)
        _register(
            f"freiburg_thermal_{part}_sem_seg",
            lambda b=base: _from_freiburg_thermal_dirs(
                os.path.join(b, "ImagesRGB"), os.path.join(b, "SegmentationClassPNG"), os.path.join(b, "ImagesIR"),
                x_modality="thermal",
            ),
            FT_CLASSES,
        )
    _register(
        "freiburg_thermal_test_sem_seg",
        lambda: _limit(
            DatasetCatalog.get("freiburg_thermal_day_sem_seg")
            + DatasetCatalog.get("freiburg_thermal_night_sem_seg")
        ),
        FT_CLASSES,
    )

    mcubes = os.path.join(root, "MCubeS")
    for split in ("train", "val", "test", "all"):
        _register(
            f"mcubes_{split}_sem_seg",
            lambda s=split: _from_split(
                os.path.join(mcubes, "list_folder", f"{s}.txt"),
                os.path.join(mcubes, "polL_color"),
                os.path.join(mcubes, "GT"),
                os.path.join(mcubes, "NIR_warped"),
                x_modality="nir",
            ),
            MCUBES_CLASSES,
        )

    kp = os.path.join(root, "KP")
    for split in ("train", "val", "test", "train_day", "train_night", "val_day", "val_night", "test_day", "test_night"):
        _register(
            f"kp_{split}_sem_seg",
            lambda s=split: _from_kp_split(kp, s),
            KP_CLASSES,
        )


def register_rgbd(root):
    nyu = os.path.join(root, "nyu")
    for split in ("train", "val"):
        _register(
            f"nyu_depth_v2_{split}_sem_seg",
            lambda s=split: _from_split(
                os.path.join(nyu, f"{s}.txt"),
                os.path.join(nyu, "RGB_fixed"),
                os.path.join(nyu, "Labels"),
                os.path.join(nyu, "depth_metric"),
                aux_is_metric_depth=True,
                x_modality="rgb_depth",
            ),
            NYU40_CLASSES,
        )

    scannet = os.path.join(root, "ScanNet")
    _register(
        "scannet_test_sem_seg",
        lambda: _hf_records(
            os.path.join(scannet, "test"), "test", os.path.join(scannet, "depth_metric", "test"), SCANNET20_CLASSES
        ),
        SCANNET20_CLASSES,
    )

    sun = os.path.join(root, "SUNRGBD_seg")
    sun_arrow = glob.glob(os.path.join(sun, "wyrx__sunrgbd_seg", "default", "0.0.0", "*"))
    sun_arrow_root = sun_arrow[0] if sun_arrow else os.path.join(sun, "wyrx__sunrgbd_seg", "default", "0.0.0")
    for split in ("train", "test"):
        _register(
            f"sunrgbd_{split}_sem_seg",
            lambda s=split: _hf_records(
                sun_arrow_root, s, os.path.join(sun, "depth_metric", s), SUNRGBD37_CLASSES
            ),
            SUNRGBD37_CLASSES,
        )

    stanford = os.path.join(root, "Stanford-2D-3D-S")
    for area in ("area_5a", "area_5b"):
        base = os.path.join(stanford, area, "data")
        _register(
            f"stanford_2d3ds_{area}_sem_seg",
            lambda b=base: _from_dirs(
                os.path.join(b, "rgb"),
                os.path.join(b, "id"),
                os.path.join(b, "depth_metric"),
                recursive=True,
                aux_is_metric_depth=True,
                x_modality="rgb_depth",
            ),
            STANFORD13_CLASSES,
        )
    _register(
        "stanford_2d3ds_area5_sem_seg",
        lambda: _limit(
            DatasetCatalog.get("stanford_2d3ds_area_5a_sem_seg")
            + DatasetCatalog.get("stanford_2d3ds_area_5b_sem_seg")
        ),
        STANFORD13_CLASSES,
    )


def register_rgbsar(root):
    earth = os.path.join(root, "EarthMiss")
    cities = {
        "train": [
            "America-Eugene", "America-Louisville", "French-Paris", "Morocco-Casablanca",
            "Nanjing", "Netherlands-Rotterdam", "Singapore",
        ],
        "val": ["Australia-PortHedland", "America-Pake", "Russian-Engels"],
        "test": ["America-NewYork", "Japan-Hakodate", "Peru-Callao"],
    }
    for split, city_names in cities.items():
        def earth_loader(city_names=city_names):
            records = []
            for city in city_names:
                base = os.path.join(earth, city)
                records.extend(
                    _from_dirs(
                        os.path.join(base, "images", "RGB"),
                        os.path.join(base, "masks"),
                        os.path.join(base, "images", "SAR"),
                        label_suffix="_mask",
                        aux_suffix="_SAR",
                        label_shift=-1,
                        x_modality="sar",
                    )
                )
            return _limit(records)
        _register(f"earthmiss_{split}_sem_seg", earth_loader, EARTHMISS_CLASSES, EARTHMISS_PALETTE, ignore_label=-1)

    pie = os.path.join(root, "MMOVSeg", "Dataset", "PIE_RGBSAR")
    pie_palette = [[128, 128, 128], [235, 51, 36], [255, 253, 85], [66, 236, 245], [56, 168, 0], [168, 112, 0]]
    for split in ("train", "val"):
        for rgb_dir, tag in (("rgb", "rgb"), ("rgb_clouds", "rgb_clouds")):
            pie_id_map = {1: 0, 2: 1, 3: 4, 4: 5} if split == "train" else {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5}
            _register(
                f"pie_rgbsar_{tag}_{split}_sem_seg",
                lambda s=split, r=rgb_dir, im=pie_id_map: _from_dirs(
                    os.path.join(pie, s, r), os.path.join(pie, s, "D2masks6"), os.path.join(pie, s, "sar"),
                    id_map=im, color_to_id=_color_map(pie_palette), x_modality="sar",
                ),
                PIE_CLASSES,
                pie_palette,
                ignore_label=-1,
            )

    ddsk = os.path.join(root, "DDSK")
    for split, mask_dir in (("train", "D2masks3class"), ("val", "D2masks")):
        ddsk_id_map = {1: 0, 2: 2, 3: 4} if split == "train" else {1: 0, 2: 1, 3: 2, 4: 3, 5: 4}
        ddsk_color_map = {
            "255,0,0": 0,
            "0,0,255": 1,
            "255,255,0": 2,
            "255,0,255": 3,
            "0,255,0": 4,
        }
        _register(
            f"ddsk_{split}_sem_seg",
            lambda s=split, m=mask_dir, im=ddsk_id_map, cm=ddsk_color_map: _from_dirs(
                os.path.join(ddsk, s, "rgb_clouds"), os.path.join(ddsk, s, m), os.path.join(ddsk, s, "sar"),
                id_map=im, color_to_id=cm, x_modality="sar",
            ),
            DDSK_CLASSES,
            [[255, 0, 0], [0, 0, 255], [255, 255, 0], [255, 0, 255], [0, 255, 0]],
            ignore_label=-1,
        )

    ddch = os.path.join(root, "DDCH", "val")
    _register(
        "ddch_val_sem_seg",
        lambda: _from_dirs(
            os.path.join(ddch, "rgb_clouds"), os.path.join(ddch, "D2masks"), os.path.join(ddch, "sar"),
            id_map={1: 0, 2: 1, 3: 4, 4: 2, 5: 3},
            color_to_id={"255,0,0": 0, "0,0,255": 1, "0,255,0": 4, "255,255,0": 2, "255,0,255": 3},
            x_modality="sar",
        ),
        DDCH_CLASSES,
        [[255, 0, 0], [0, 0, 255], [0, 255, 0], [255, 255, 0], [255, 0, 255]],
        ignore_label=-1,
    )

    oem = os.path.join(root, "OEM")
    oem_palette = [[128, 0, 0], [0, 255, 36], [148, 148, 148], [255, 255, 255], [34, 97, 38], [0, 69, 255], [75, 181, 73], [222, 31, 7]]
    for split, mask_dir in (("train", "D2masks5class"), ("val", "D2masks")):
        for rgb_dir in ("rgb_cloud", "rgb_cloud_thin"):
            oem_id_map = {1: 0, 2: 1, 3: 2, 4: 4, 5: 6} if split == "train" else {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6, 8: 7}
            _register(
                f"oem_{rgb_dir}_{split}_sem_seg",
                lambda s=split, m=mask_dir, r=rgb_dir, im=oem_id_map: _from_dirs(
                    os.path.join(oem, s, r), os.path.join(oem, s, m), os.path.join(oem, s, "sar"),
                    id_map=im, color_to_id=_color_map(oem_palette), x_modality="sar",
                ),
                OEM_CLASSES,
                oem_palette,
                ignore_label=-1,
            )


def register_all_rgbx(root):
    register_rgbt(root)
    register_rgbd(root)
    register_rgbsar(root)


_root = os.getenv("DETECTRON2_DATASETS", "/data/LuxiLi")
register_all_rgbx(_root)
