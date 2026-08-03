# Copyright (c) Facebook, Inc. and its affiliates.
import copy
import json
import logging
import os

import numpy as np
import torch
from torch.nn import functional as F

from detectron2.config import configurable
from detectron2.data import MetadataCatalog
from detectron2.data import detection_utils as utils
from detectron2.data import transforms as T
from detectron2.projects.point_rend import ColorAugSSDTransform
from detectron2.structures import BitMasks, Instances

__all__ = ["RGBXSemanticDatasetMapper"]


class RGBXSemanticDatasetMapper:
    @configurable
    def __init__(
        self,
        is_train=True,
        *,
        augmentations,
        image_format,
        ignore_label,
        size_divisibility,
        modality,
        qwen_policy_root,
    ):
        self.is_train = is_train
        self.tfm_gens = augmentations
        self.img_format = image_format
        self.ignore_label = ignore_label
        self.size_divisibility = size_divisibility
        self.modality = modality
        self.qwen_policy_root = qwen_policy_root

        logger = logging.getLogger(__name__)
        mode = "training" if is_train else "inference"
        logger.info(f"[{self.__class__.__name__}] Augmentations used in {mode}: {augmentations}")

    @classmethod
    def from_config(cls, cfg, is_train=True):
        if is_train:
            augs = [
                T.ResizeShortestEdge(
                    cfg.INPUT.MIN_SIZE_TRAIN,
                    cfg.INPUT.MAX_SIZE_TRAIN,
                    cfg.INPUT.MIN_SIZE_TRAIN_SAMPLING,
                )
            ]
            if cfg.INPUT.CROP.ENABLED:
                augs.append(
                    T.RandomCrop_CategoryAreaConstraint(
                        cfg.INPUT.CROP.TYPE,
                        cfg.INPUT.CROP.SIZE,
                        cfg.INPUT.CROP.SINGLE_CATEGORY_MAX_AREA,
                        cfg.MODEL.SEM_SEG_HEAD.IGNORE_VALUE,
                    )
                )
            if cfg.INPUT.COLOR_AUG_SSD:
                augs.append(ColorAugSSDTransform(img_format=cfg.INPUT.FORMAT))
            augs.append(T.RandomFlip())
        else:
            augs = [T.ResizeShortestEdge(cfg.INPUT.MIN_SIZE_TEST, cfg.INPUT.MAX_SIZE_TEST, "choice")]

        dataset_names = cfg.DATASETS.TRAIN if is_train or len(cfg.DATASETS.TEST) == 0 else cfg.DATASETS.TEST
        meta = MetadataCatalog.get(dataset_names[0])
        return {
            "is_train": is_train,
            "augmentations": augs,
            "image_format": cfg.INPUT.FORMAT,
            "ignore_label": meta.ignore_label,
            "size_divisibility": cfg.INPUT.SIZE_DIVISIBILITY,
            "modality": cfg.INPUT.MODALITY,
            "qwen_policy_root": cfg.DATASETS.QWEN_POLICY_ROOT,
        }

    def _read_sem_seg(self, dataset_dict):
        sem_seg = np.asarray(utils.read_image(dataset_dict["sem_seg_file_name"]))
        color_to_id = dataset_dict.get("sem_seg_color_to_id")
        used_color_map = False
        if sem_seg.ndim == 3:
            if color_to_id:
                converted = np.full(sem_seg.shape[:2], self.ignore_label, dtype=np.int64)
                for color, class_id in color_to_id.items():
                    rgb = np.asarray([int(v) for v in color.split(",")], dtype=sem_seg.dtype)
                    converted[np.all(sem_seg[:, :, :3] == rgb, axis=-1)] = int(class_id)
                sem_seg = converted
                used_color_map = True
            else:
                channel = int(dataset_dict.get("sem_seg_channel", 0))
                sem_seg = sem_seg[:, :, channel]
        sem_seg = sem_seg.astype(np.int64)
        id_map = dataset_dict.get("sem_seg_id_map")
        if id_map and not used_color_map:
            default_id = int(dataset_dict.get("sem_seg_id_map_default", self.ignore_label))
            converted = np.full(sem_seg.shape, default_id, dtype=np.int64)
            for raw_id, train_id in id_map.items():
                converted[sem_seg == int(raw_id)] = int(train_id)
            sem_seg = converted
        elif dataset_dict.get("label_shift"):
            valid = sem_seg != self.ignore_label
            sem_seg[valid] = sem_seg[valid] + int(dataset_dict["label_shift"])
            sem_seg[sem_seg < 0] = self.ignore_label
        return sem_seg

    def _read_x_image(self, path):
        image = utils.read_image(path, format=self.img_format)
        if image.ndim == 2:
            arr = image.astype(np.float32)
            lo, hi = np.percentile(arr, [1, 99]) if arr.size else (0, 1)
            arr = ((arr - lo) / max(hi - lo, 1e-6) * 255).clip(0, 255).astype(np.uint8)
            image = np.stack([arr, arr, arr], axis=-1)
        if image.ndim == 3 and image.shape[2] == 1:
            image = np.repeat(image, 3, axis=2)
        return image

    def _resolve_x_path(self, dataset_dict):
        if dataset_dict.get("thermal_file_name"):
            return dataset_dict["thermal_file_name"]
        modal_paths = dataset_dict.get("modal_file_names", {})
        return (
            modal_paths.get(self.modality)
            or modal_paths.get(dataset_dict.get("x_modality", ""))
            or modal_paths.get("thermal")
            or modal_paths.get("depth")
            or modal_paths.get("sar")
        )

    def _empty_policy(self, height, width):
        shape = (height, width)
        return {
            "qwen_reliability": np.zeros(shape, dtype=np.float32),
            "qwen_utility": np.zeros(shape, dtype=np.float32),
            "qwen_confidence": np.zeros(shape, dtype=np.float32),
            "qwen_valid": np.zeros(shape, dtype=np.float32),
        }

    def _load_policy_maps(self, dataset_dict, height, width):
        maps = self._empty_policy(height, width)
        if not self.qwen_policy_root:
            return maps
        policy_path = os.path.join(self.qwen_policy_root, f"{dataset_dict.get('image_id')}.json")
        if not os.path.exists(policy_path):
            return maps

        with open(policy_path, "r", encoding="utf-8") as f:
            policy = json.load(f)

        token_h = token_w = 24
        for region in policy.get("regions", []):
            for y, x in region.get("token_indices", []):
                token_h = max(token_h, int(y) + 1)
                token_w = max(token_w, int(x) + 1)

        rel = np.zeros((token_h, token_w), dtype=np.float32)
        util = np.zeros((token_h, token_w), dtype=np.float32)
        conf = np.zeros((token_h, token_w), dtype=np.float32)
        valid = np.zeros((token_h, token_w), dtype=np.float32)
        for region in policy.get("regions", []):
            score_rel = float(region.get("x_reliability", 0.0))
            score_util = float(region.get("x_utility", 0.0))
            score_conf = float(region.get("confidence", 0.0))
            for y, x in region.get("token_indices", []):
                y = int(y)
                x = int(x)
                if 0 <= y < token_h and 0 <= x < token_w:
                    rel[y, x] = score_rel
                    util[y, x] = score_util
                    conf[y, x] = score_conf
                    valid[y, x] = 1.0

        maps["qwen_reliability"] = self._resize_nearest(rel, height, width)
        maps["qwen_utility"] = self._resize_nearest(util, height, width)
        maps["qwen_confidence"] = self._resize_nearest(conf, height, width)
        maps["qwen_valid"] = self._resize_nearest(valid, height, width)
        return maps

    @staticmethod
    def _resize_nearest(array, height, width):
        tensor = torch.from_numpy(array[None, None].astype(np.float32))
        tensor = F.interpolate(tensor, size=(height, width), mode="nearest")
        return tensor[0, 0].numpy()

    def __call__(self, dataset_dict):
        dataset_dict = copy.deepcopy(dataset_dict)

        image = utils.read_image(dataset_dict["file_name"], format=self.img_format)
        utils.check_image_size(dataset_dict, image)
        use_x = self.modality != "rgb"
        x_image = None
        if use_x:
            x_path = self._resolve_x_path(dataset_dict)
            if not x_path:
                raise ValueError(f"Cannot find X modality file for {dataset_dict['file_name']}")
            x_image = self._read_x_image(x_path)

        if not self.is_train:
            aug_input = T.AugInput(image)
            aug_input, transforms = T.apply_transform_gens(self.tfm_gens, aug_input)
            image = aug_input.image
            dataset_dict["image"] = torch.as_tensor(np.ascontiguousarray(image.transpose(2, 0, 1)))
            if x_image is not None:
                x_image = transforms.apply_image(x_image)
                dataset_dict["thermal"] = torch.as_tensor(np.ascontiguousarray(x_image.transpose(2, 0, 1)))
            return dataset_dict

        sem_seg_gt = self._read_sem_seg(dataset_dict)
        policy_maps = self._load_policy_maps(dataset_dict, sem_seg_gt.shape[0], sem_seg_gt.shape[1])

        aug_input = T.AugInput(image, sem_seg=sem_seg_gt.astype("double"))
        aug_input, transforms = T.apply_transform_gens(self.tfm_gens, aug_input)
        image = aug_input.image
        sem_seg_gt = aug_input.sem_seg
        x_image = transforms.apply_image(x_image)
        for key, value in policy_maps.items():
            policy_maps[key] = transforms.apply_segmentation(value)

        image = torch.as_tensor(np.ascontiguousarray(image.transpose(2, 0, 1)))
        x_image = torch.as_tensor(np.ascontiguousarray(x_image.transpose(2, 0, 1)))
        sem_seg_gt = torch.as_tensor(sem_seg_gt.astype("long"))
        policy_tensors = {
            key: torch.as_tensor(np.ascontiguousarray(value[None]), dtype=torch.float32)
            for key, value in policy_maps.items()
        }

        if self.size_divisibility > 0:
            image_size = (image.shape[-2], image.shape[-1])
            dataset_dict["ori_size"] = image_size
            padding_size = [
                0,
                self.size_divisibility - image_size[1],
                0,
                self.size_divisibility - image_size[0],
            ]
            image = F.pad(image, padding_size, value=128).contiguous()
            x_image = F.pad(x_image, padding_size, value=128).contiguous()
            sem_seg_gt = F.pad(sem_seg_gt, padding_size, value=self.ignore_label).contiguous()
            for key, value in policy_tensors.items():
                policy_tensors[key] = F.pad(value, padding_size, value=0).contiguous()

        image_shape = (image.shape[-2], image.shape[-1])
        dataset_dict["image"] = image
        dataset_dict["thermal"] = x_image
        dataset_dict["sem_seg"] = sem_seg_gt.long()
        dataset_dict.update(policy_tensors)

        if "annotations" in dataset_dict:
            raise ValueError("Semantic segmentation dataset should not have 'annotations'.")

        sem_seg_np = sem_seg_gt.numpy()
        instances = Instances(image_shape)
        classes = np.unique(sem_seg_np)
        classes = classes[classes != self.ignore_label]
        instances.gt_classes = torch.tensor(classes, dtype=torch.int64)
        masks = [sem_seg_np == class_id for class_id in classes]
        if len(masks) == 0:
            instances.gt_masks = torch.zeros((0, sem_seg_np.shape[-2], sem_seg_np.shape[-1]))
        else:
            masks = BitMasks(torch.stack([torch.from_numpy(np.ascontiguousarray(x.copy())) for x in masks]))
            instances.gt_masks = masks.tensor
        dataset_dict["instances"] = instances
        return dataset_dict
