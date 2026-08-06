import copy
import logging

import numpy as np
import torch
from torch.nn import functional as F

from detectron2.config import configurable
from detectron2.data import MetadataCatalog
from detectron2.data import detection_utils as utils
from detectron2.data import transforms as T
from detectron2.structures import BitMasks, Instances

__all__ = ["DeliverMultimodalSemanticDatasetMapper"]


class DeliverMultimodalSemanticDatasetMapper:
    @configurable
    def __init__(
        self,
        is_train=True,
        *,
        augmentations,
        image_format,
        ignore_label,
        size_divisibility,
        modals,
    ):
        self.is_train = is_train
        self.tfm_gens = augmentations
        self.img_format = image_format
        self.ignore_label = ignore_label
        self.size_divisibility = size_divisibility
        self.modals = modals

        logger = logging.getLogger(__name__)
        mode = "training" if is_train else "inference"
        logger.info(f"[{self.__class__.__name__}] Augmentations used in {mode}: {augmentations}")

    @classmethod
    def from_config(cls, cfg, is_train=True):
        if is_train:
            min_size = cfg.INPUT.MIN_SIZE_TRAIN
            max_size = cfg.INPUT.MAX_SIZE_TRAIN
            sampling = cfg.INPUT.MIN_SIZE_TRAIN_SAMPLING
        else:
            min_size = cfg.INPUT.MIN_SIZE_TEST
            max_size = cfg.INPUT.MAX_SIZE_TEST
            sampling = "choice"

        augs = [T.ResizeShortestEdge(min_size, max_size, sampling)]
        if is_train and cfg.INPUT.CROP.ENABLED:
            augs.append(
                T.RandomCrop_CategoryAreaConstraint(
                    cfg.INPUT.CROP.TYPE,
                    cfg.INPUT.CROP.SIZE,
                    cfg.INPUT.CROP.SINGLE_CATEGORY_MAX_AREA,
                    cfg.MODEL.SEM_SEG_HEAD.IGNORE_VALUE,
                )
            )
            augs.append(T.RandomFlip())

        dataset_names = cfg.DATASETS.TRAIN if is_train else cfg.DATASETS.TEST
        meta = MetadataCatalog.get(dataset_names[0])
        return {
            "is_train": is_train,
            "augmentations": augs,
            "image_format": cfg.INPUT.FORMAT,
            "ignore_label": meta.ignore_label,
            "size_divisibility": cfg.INPUT.SIZE_DIVISIBILITY,
            "modals": list(cfg.DATASETS.DELIVER_MODALS),
        }

    def _read_modal(self, path):
        image = utils.read_image(path, format=self.img_format)
        if image.ndim == 2:
            image = np.repeat(image[:, :, None], 3, axis=2)
        if image.shape[2] > 3:
            image = image[:, :, :3]
        return image

    def _read_sem_seg(self, path):
        sem_seg_gt = utils.read_image(path)
        if sem_seg_gt.ndim == 3:
            sem_seg_gt = sem_seg_gt[:, :, 0]
        return np.ascontiguousarray(sem_seg_gt.astype(np.uint8, copy=False))

    def _resize_seg_to_image(self, sem_seg_gt, image):
        if sem_seg_gt.shape[:2] == image.shape[:2]:
            return sem_seg_gt
        return T.ResizeTransform(
            sem_seg_gt.shape[0],
            sem_seg_gt.shape[1],
            image.shape[0],
            image.shape[1],
            interp=0,
        ).apply_segmentation(sem_seg_gt)

    def _encode_label(self, sem_seg_gt):
        sem_seg_gt = sem_seg_gt.astype(np.int64)
        valid = sem_seg_gt != 255
        sem_seg_gt[valid] -= 1
        sem_seg_gt[sem_seg_gt < 0] = self.ignore_label
        return sem_seg_gt

    def _format_weights(self, weights):
        if weights is None:
            return None
        if isinstance(weights, dict):
            weights = [float(weights.get(modal, 0.0)) for modal in self.modals]
        else:
            weights = [float(x) for x in weights]
        weights = torch.tensor(weights, dtype=torch.float32)
        if weights.numel() != len(self.modals) or weights.sum() <= 0:
            return None
        return weights / weights.sum()

    def __call__(self, dataset_dict):
        dataset_dict = copy.deepcopy(dataset_dict)
        modal_paths = dataset_dict.get("modal_file_names", {"img": dataset_dict["file_name"]})
        modal_images = {modal: self._read_modal(modal_paths[modal]) for modal in self.modals}
        image = modal_images["img"]
        utils.check_image_size(dataset_dict, image)

        sem_seg_gt = self._read_sem_seg(dataset_dict.pop("sem_seg_file_name"))
        sem_seg_gt = self._resize_seg_to_image(sem_seg_gt, image)

        aug_input = T.AugInput(image, sem_seg=sem_seg_gt)
        aug_input, transforms = T.apply_transform_gens(self.tfm_gens, aug_input)
        modal_images["img"] = aug_input.image
        sem_seg_gt = self._encode_label(aug_input.sem_seg)

        for modal in self.modals:
            if modal == "img":
                continue
            if modal_images[modal].shape[:2] != image.shape[:2]:
                modal_images[modal] = T.ResizeTransform(
                    modal_images[modal].shape[0],
                    modal_images[modal].shape[1],
                    image.shape[0],
                    image.shape[1],
                    interp=1,
                ).apply_image(modal_images[modal])
            modal_images[modal] = transforms.apply_image(modal_images[modal])
            if modal_images[modal].shape[:2] != modal_images["img"].shape[:2]:
                modal_images[modal] = T.ResizeTransform(
                    modal_images[modal].shape[0],
                    modal_images[modal].shape[1],
                    modal_images["img"].shape[0],
                    modal_images["img"].shape[1],
                    interp=1,
                ).apply_image(modal_images[modal])

        images = {
            modal: torch.as_tensor(np.ascontiguousarray(img.transpose(2, 0, 1)))
            for modal, img in modal_images.items()
        }
        sem_seg_gt = torch.as_tensor(sem_seg_gt.astype("long"))

        if self.size_divisibility > 0:
            image_size = (images["img"].shape[-2], images["img"].shape[-1])
            dataset_dict["ori_size"] = image_size
            pad_h = (self.size_divisibility - image_size[0] % self.size_divisibility) % self.size_divisibility
            pad_w = (self.size_divisibility - image_size[1] % self.size_divisibility) % self.size_divisibility
            padding_size = [
                0,
                pad_w,
                0,
                pad_h,
            ]
            images = {
                modal: F.pad(img, padding_size, value=128).contiguous()
                for modal, img in images.items()
            }
            sem_seg_gt = F.pad(sem_seg_gt, padding_size, value=self.ignore_label).contiguous()

        dataset_dict["image"] = images["img"]
        dataset_dict["modal_images"] = images
        dataset_dict["sem_seg"] = sem_seg_gt.long()

        qwen_weights = self._format_weights(dataset_dict.get("qwen_modal_weights"))
        if qwen_weights is not None:
            dataset_dict["qwen_modal_weights"] = qwen_weights

        image_shape = (images["img"].shape[-2], images["img"].shape[-1])
        instances = Instances(image_shape)
        sem_seg_np = sem_seg_gt.numpy()
        classes = np.unique(sem_seg_np)
        classes = classes[classes != self.ignore_label]
        instances.gt_classes = torch.tensor(classes, dtype=torch.int64)
        masks = [sem_seg_np == class_id for class_id in classes]
        if len(masks) == 0:
            instances.gt_masks = torch.zeros((0, sem_seg_np.shape[-2], sem_seg_np.shape[-1]))
        else:
            masks = BitMasks(
                torch.stack([torch.from_numpy(np.ascontiguousarray(x.copy())) for x in masks])
            )
            instances.gt_masks = masks.tensor
        dataset_dict["instances"] = instances
        return dataset_dict
