# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
MaskFormer Training Script.

This script is a simplified version of the training script in detectron2/tools.
"""
import copy
import itertools
import logging
import math
import os
from collections import defaultdict, OrderedDict
from typing import Any, Dict, List, Set

import torch

os.environ["DETECTRON2_DATASETS"] = "/data/LuxiLi"
import detectron2.utils.comm as comm
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import get_cfg
from detectron2.data import MetadataCatalog, build_detection_test_loader, build_detection_train_loader
from detectron2.engine import DefaultTrainer, default_argument_parser, default_setup, hooks, launch
from detectron2.evaluation import CityscapesInstanceEvaluator, CityscapesSemSegEvaluator, \
    COCOEvaluator, COCOPanopticEvaluator, DatasetEvaluators, SemSegEvaluator, verify_results, \
    DatasetEvaluator

from detectron2.projects.deeplab import add_deeplab_config, build_lr_scheduler
from detectron2.solver.build import maybe_add_gradient_clipping
from detectron2.utils.logger import setup_logger

from detectron2.utils.file_io import PathManager
import numpy as np
from PIL import Image, ImageDraw
import glob

import pycocotools.mask as mask_util

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.utils.comm import all_gather, is_main_process, synchronize
import json

# from detectron2.evaluation import SemSegGzeroEvaluator
# from mask_former.evaluation.sem_seg_evaluation_gzero import SemSegGzeroEvaluator

class VOCbEvaluator(SemSegEvaluator):
    """
    Evaluate semantic segmentation metrics.
    """
    def process(self, inputs, outputs):
        """
        Args:
            inputs: the inputs to a model.
                It is a list of dicts. Each dict corresponds to an image and
                contains keys like "height", "width", "file_name".
            outputs: the outputs of a model. It is either list of semantic segmentation predictions
                (Tensor [H, W]) or list of dicts with key "sem_seg" that contains semantic
                segmentation prediction in the same format.
        """
        for input, output in zip(inputs, outputs):
            output = output["sem_seg"].argmax(dim=0).to(self._cpu_device)
            pred = np.array(output, dtype=np.int)
            pred[pred >= 20] = 20
            with PathManager.open(self.input_file_to_gt_file[input["file_name"]], "rb") as f:
                gt = np.array(Image.open(f), dtype=np.int)

            gt[gt == self._ignore_label] = self._num_classes

            self._conf_matrix += np.bincount(
                (self._num_classes + 1) * pred.reshape(-1) + gt.reshape(-1),
                minlength=self._conf_matrix.size,
            ).reshape(self._conf_matrix.shape)

            self._predictions.extend(self.encode_json_sem_seg(pred, input["file_name"]))


class RGBXSemSegEvaluator(SemSegEvaluator):
    def __init__(self, *args, vis_samples=0, vis_dir="", gate_stats=False, gate_stats_dir="", **kwargs):
        super().__init__(*args, **kwargs)
        dataset_name = args[0] if args else kwargs.get("dataset_name")
        self._rgbx_metadata = MetadataCatalog.get(dataset_name) if dataset_name else None
        self._dataset_records_by_file = {}
        if dataset_name:
            try:
                self._dataset_records_by_file = {
                    record.get("file_name"): record for record in DatasetCatalog.get(dataset_name)
                }
            except Exception:
                self._dataset_records_by_file = {}
        self._vis_samples = int(vis_samples)
        self._vis_count = 0
        output_dir = kwargs.get("output_dir")
        self._vis_dir = vis_dir or (os.path.join(output_dir, "visualizations") if output_dir else "")
        self._gate_stats = bool(gate_stats)
        self._gate_stats_dir = gate_stats_dir or output_dir
        self._gate_values = {"q": [], "g_all": [], "g_gt": [], "fusion_gate_all": [], "fusion_gate_gt": []}
        self._gate_class_values = defaultdict(lambda: {"q": [], "u": [], "g": [], "fusion_gate": []})
        self._rgb_conf_matrix = np.zeros((self._num_classes + 1, self._num_classes + 1), dtype=np.int64)

    def reset(self):
        super().reset()
        if hasattr(self, "_gate_values"):
            self._gate_values = {"q": [], "g_all": [], "g_gt": [], "fusion_gate_all": [], "fusion_gate_gt": []}
        if hasattr(self, "_gate_class_values"):
            self._gate_class_values = defaultdict(lambda: {"q": [], "u": [], "g": [], "fusion_gate": []})
        if hasattr(self, "_rgb_conf_matrix"):
            self._rgb_conf_matrix = np.zeros_like(self._conf_matrix)

    def _read_mapped_gt(self, input):
        record = self._dataset_records_by_file.get(input.get("file_name"), {})
        sem_seg_file_name = (
            input.get("sem_seg_file_name")
            or record.get("sem_seg_file_name")
            or self.input_file_to_gt_file[input["file_name"]]
        )
        with PathManager.open(sem_seg_file_name, "rb") as f:
            gt = np.array(Image.open(f))
        color_to_id = input.get("sem_seg_color_to_id") or record.get("sem_seg_color_to_id")
        used_color_map = False
        if gt.ndim == 3:
            if color_to_id:
                converted = np.full(gt.shape[:2], self._ignore_label, dtype=np.int64)
                for color, class_id in color_to_id.items():
                    rgb = np.asarray([int(v) for v in color.split(",")], dtype=gt.dtype)
                    converted[np.all(gt[:, :, :3] == rgb, axis=-1)] = int(class_id)
                gt = converted
                used_color_map = True
            else:
                channel = int(input.get("sem_seg_channel", record.get("sem_seg_channel", 0)))
                gt = gt[:, :, channel]
        gt = gt.astype(np.int64)
        id_map = input.get("sem_seg_id_map") or record.get("sem_seg_id_map")
        if id_map and not used_color_map:
            default_id = int(input.get("sem_seg_id_map_default", record.get("sem_seg_id_map_default", self._ignore_label)))
            converted = np.full(gt.shape, default_id, dtype=np.int64)
            for raw_id, train_id in id_map.items():
                converted[gt == int(raw_id)] = int(train_id)
            gt = converted
        else:
            label_shift = input.get("label_shift", record.get("label_shift"))
            if label_shift is not None:
                valid = gt != self._ignore_label
                gt[valid] = gt[valid] + int(label_shift)
                gt[gt < 0] = self._ignore_label
        return gt

    def _palette(self):
        colors = getattr(self._rgbx_metadata, "stuff_colors", None) if self._rgbx_metadata is not None else None
        if not colors:
            colors = [[(37 * i) % 256, (17 * i + 97) % 256, (29 * i + 53) % 256] for i in range(self._num_classes)]
        palette = np.zeros((self._num_classes + 1, 3), dtype=np.uint8)
        palette[: self._num_classes] = np.asarray(colors[: self._num_classes], dtype=np.uint8)
        return palette

    def _colorize(self, label):
        safe = label.copy()
        safe[(safe < 0) | (safe >= self._num_classes)] = self._num_classes
        return self._palette()[safe]

    def _overlay(self, rgb, label, alpha=0.55):
        base = np.asarray(rgb).astype(np.float32)
        safe = label.copy()
        valid = (safe >= 0) & (safe < self._num_classes)
        colors = self._palette()[np.where(valid, safe, self._num_classes)].astype(np.float32)
        out = base.copy()
        out[valid] = (1.0 - alpha) * base[valid] + alpha * colors[valid]
        return Image.fromarray(out.clip(0, 255).astype(np.uint8))

    @staticmethod
    def _read_rgb(path, size=None):
        with PathManager.open(path, "rb") as f:
            image = Image.open(f).convert("RGB")
        if size is not None and image.size != size:
            image = image.resize(size, Image.BILINEAR)
        return image

    @staticmethod
    def _panel(image, title):
        title_h = 24
        panel = Image.new("RGB", (image.width, image.height + title_h), (255, 255, 255))
        panel.paste(image, (0, title_h))
        draw = ImageDraw.Draw(panel)
        draw.text((6, 5), title, fill=(0, 0, 0))
        return panel

    def _legend(self, height):
        names = getattr(self._rgbx_metadata, "stuff_classes", None) if self._rgbx_metadata is not None else None
        names = names or [f"class_{idx}" for idx in range(self._num_classes)]
        row_h = 18
        width = 220
        legend = Image.new("RGB", (width, max(height, row_h * len(names) + 28)), (255, 255, 255))
        draw = ImageDraw.Draw(legend)
        draw.text((6, 5), "Legend", fill=(0, 0, 0))
        palette = self._palette()
        for idx, name in enumerate(names):
            y = 26 + idx * row_h
            if y + row_h > legend.height:
                break
            color = tuple(int(v) for v in palette[idx])
            draw.rectangle([6, y + 3, 18, y + 15], fill=color)
            draw.text((24, y + 2), f"{idx}: {name}", fill=(0, 0, 0))
        return legend

    def _save_visualization(self, input, pred, gt):
        if self._vis_samples <= 0 or self._vis_count >= self._vis_samples or not self._vis_dir:
            return
        if not is_main_process():
            return
        os.makedirs(self._vis_dir, exist_ok=True)

        h, w = pred.shape
        size = (w, h)
        rgb = self._read_rgb(input["file_name"], size)

        panels = [self._panel(rgb, "RGB")]
        x_path = input.get("thermal_file_name")
        if x_path:
            panels.append(self._panel(self._read_rgb(x_path, size), "X"))

        gt_vis = self._overlay(rgb, gt)
        pred_vis = self._overlay(rgb, pred)
        panels.extend([self._panel(gt_vis, "GT overlay"), self._panel(pred_vis, "Pred overlay")])

        panels.append(self._legend(max(p.height for p in panels)))

        canvas = Image.new("RGB", (sum(p.width for p in panels), max(p.height for p in panels)), (255, 255, 255))
        x0 = 0
        for panel in panels:
            canvas.paste(panel, (x0, 0))
            x0 += panel.width

        image_id = str(input.get("image_id") or os.path.splitext(os.path.basename(input["file_name"]))[0])
        out_path = os.path.join(self._vis_dir, f"{self._vis_count:04d}_{image_id}.png")
        canvas.save(out_path)
        self._vis_count += 1

    @staticmethod
    def _resize_label_nearest(label, size):
        image = Image.fromarray(label.astype(np.int32), mode="I")
        image = image.resize((size[1], size[0]), Image.NEAREST)
        return np.asarray(image, dtype=np.int64)

    def _update_gate_stats(self, output, gt):
        if not self._gate_stats or "gate_stats" not in output:
            return
        stats = output["gate_stats"]
        if not all(key in stats for key in ("q", "u", "g")):
            return
        q = stats["q"].detach().cpu().float().numpy()
        u = stats["u"].detach().cpu().float().numpy()
        g = stats["g"].detach().cpu().float().numpy()
        fusion_gate = stats.get("fusion_gate")
        if fusion_gate is not None:
            fusion_gate = fusion_gate.detach().cpu().float().numpy()
        if q.ndim == 3 and q.shape[0] == 1:
            q = q[0]
        if q.ndim != 2 or u.ndim != 3 or g.ndim != 3:
            return
        if fusion_gate is not None and fusion_gate.ndim != 3:
            fusion_gate = None

        token_gt = self._resize_label_nearest(gt, q.shape)
        valid = (token_gt >= 0) & (token_gt < self._num_classes)

        self._gate_values["q"].append(q.reshape(-1))
        self._gate_values["g_all"].append(g.reshape(-1))
        if fusion_gate is not None:
            self._gate_values["fusion_gate_all"].append(fusion_gate.reshape(-1))
        if valid.any():
            rows, cols = np.where(valid)
            cls = token_gt[rows, cols]
            self._gate_values["g_gt"].append(g[cls, rows, cols])
            if fusion_gate is not None:
                self._gate_values["fusion_gate_gt"].append(fusion_gate[cls, rows, cols])
            for class_id in np.unique(cls):
                mask = valid & (token_gt == class_id)
                class_id = int(class_id)
                self._gate_class_values[class_id]["q"].append(q[mask])
                self._gate_class_values[class_id]["u"].append(u[class_id][mask])
                self._gate_class_values[class_id]["g"].append(g[class_id][mask])
                if fusion_gate is not None:
                    self._gate_class_values[class_id]["fusion_gate"].append(fusion_gate[class_id][mask])

    @staticmethod
    def _stats(values):
        if not values:
            return {"count": 0, "mean": None, "p50": None, "p90": None}
        values = np.concatenate([np.asarray(v).reshape(-1) for v in values])
        if values.size == 0:
            return {"count": 0, "mean": None, "p50": None, "p90": None}
        return {
            "count": int(values.size),
            "mean": float(values.mean()),
            "p50": float(np.percentile(values, 50)),
            "p90": float(np.percentile(values, 90)),
        }

    @staticmethod
    def _fmt(value):
        return "" if value is None else f"{value:.6f}"

    def _per_class_metrics(self, conf_matrix, scale=100.0):
        matrix = conf_matrix[: self._num_classes, : self._num_classes].astype(np.float64)
        tp = np.diag(matrix)
        pred_count = matrix.sum(axis=1)
        gt_count = matrix.sum(axis=0)
        denom_iou = pred_count + gt_count - tp
        metrics = []
        for class_id in range(self._num_classes):
            iou = None if gt_count[class_id] <= 0 or denom_iou[class_id] <= 0 else float(scale * tp[class_id] / denom_iou[class_id])
            acc = None if gt_count[class_id] <= 0 else float(scale * tp[class_id] / gt_count[class_id])
            metrics.append({"iou": iou, "acc": acc})
        valid_ious = [item["iou"] for item in metrics if item["iou"] is not None]
        valid_accs = [item["acc"] for item in metrics if item["acc"] is not None]
        return {
            "per_class": metrics,
            "mean_iou": None if not valid_ious else float(np.mean(valid_ious)),
            "mean_acc": None if not valid_accs else float(np.mean(valid_accs)),
        }

    def _write_gate_stats(self):
        if not self._gate_stats or not self._gate_stats_dir or not is_main_process():
            return
        os.makedirs(self._gate_stats_dir, exist_ok=True)
        names = getattr(self._rgbx_metadata, "stuff_classes", None) if self._rgbx_metadata is not None else None
        names = names or [f"class_{idx}" for idx in range(self._num_classes)]

        overall = {
            "q": self._stats(self._gate_values["q"]),
            "g_all": self._stats(self._gate_values["g_all"]),
            "g_gt": self._stats(self._gate_values["g_gt"]),
            "fusion_gate_all": self._stats(self._gate_values["fusion_gate_all"]),
            "fusion_gate_gt": self._stats(self._gate_values["fusion_gate_gt"]),
        }
        fused_metrics = self._per_class_metrics(self._conf_matrix)
        rgb_metrics = self._per_class_metrics(self._rgb_conf_matrix)
        overall["fused_mIoU_from_conf"] = fused_metrics["mean_iou"]
        overall["rgb_mIoU_from_aux"] = rgb_metrics["mean_iou"]
        overall["delta_mIoU_fused_minus_rgb"] = (
            None if fused_metrics["mean_iou"] is None or rgb_metrics["mean_iou"] is None
            else fused_metrics["mean_iou"] - rgb_metrics["mean_iou"]
        )
        per_class = []
        for class_id in range(self._num_classes):
            values = self._gate_class_values.get(class_id, {})
            q_stats = self._stats(values.get("q", []))
            u_stats = self._stats(values.get("u", []))
            g_stats = self._stats(values.get("g", []))
            fusion_gate_stats = self._stats(values.get("fusion_gate", []))
            fused_item = fused_metrics["per_class"][class_id]
            rgb_item = rgb_metrics["per_class"][class_id]
            delta_iou = (
                None if fused_item["iou"] is None or rgb_item["iou"] is None
                else fused_item["iou"] - rgb_item["iou"]
            )
            delta_acc = (
                None if fused_item["acc"] is None or rgb_item["acc"] is None
                else fused_item["acc"] - rgb_item["acc"]
            )
            per_class.append({
                "class_id": class_id,
                "class_name": names[class_id] if class_id < len(names) else f"class_{class_id}",
                "token_count": g_stats["count"],
                "q_mean": q_stats["mean"],
                "u_gt_mean": u_stats["mean"],
                "g_gt_mean": g_stats["mean"],
                "g_gt_p50": g_stats["p50"],
                "g_gt_p90": g_stats["p90"],
                "fusion_gate_gt_mean": fusion_gate_stats["mean"],
                "fused_iou": fused_item["iou"],
                "rgb_iou": rgb_item["iou"],
                "delta_iou_fused_minus_rgb": delta_iou,
                "fused_acc": fused_item["acc"],
                "rgb_acc": rgb_item["acc"],
                "delta_acc_fused_minus_rgb": delta_acc,
            })

        payload = {"overall": overall, "per_class": per_class}
        with open(os.path.join(self._gate_stats_dir, "gate_stats.json"), "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        header = [
            "class_id",
            "class_name",
            "token_count",
            "q_mean",
            "u_gt_mean",
            "g_gt_mean",
            "fusion_gate_gt_mean",
            "fused_iou",
            "rgb_iou",
            "delta_iou",
            "fused_acc",
            "rgb_acc",
            "delta_acc",
        ]
        rows = []
        for item in per_class:
            rows.append([
                item["class_id"],
                item["class_name"],
                item["token_count"],
                self._fmt(item["q_mean"]),
                self._fmt(item["u_gt_mean"]),
                self._fmt(item["g_gt_mean"]),
                self._fmt(item["fusion_gate_gt_mean"]),
                self._fmt(item["fused_iou"]),
                self._fmt(item["rgb_iou"]),
                self._fmt(item["delta_iou_fused_minus_rgb"]),
                self._fmt(item["fused_acc"]),
                self._fmt(item["rgb_acc"]),
                self._fmt(item["delta_acc_fused_minus_rgb"]),
            ])
        widths = [len(x) for x in header]
        for row in rows:
            for idx, value in enumerate(row):
                widths[idx] = max(widths[idx], len(str(value)))
        with open(os.path.join(self._gate_stats_dir, "gate_stats.txt"), "w", encoding="utf-8") as f:
            f.write("overall\n")
            for key, stats in overall.items():
                if isinstance(stats, dict):
                    f.write(
                        f"{key}: count={stats['count']} mean={self._fmt(stats['mean'])} "
                        f"p50={self._fmt(stats['p50'])} p90={self._fmt(stats['p90'])}\n"
                    )
                else:
                    f.write(f"{key}: {self._fmt(stats)}\n")
            f.write("\nper_class\n")
            f.write("  ".join(str(value).ljust(widths[idx]) for idx, value in enumerate(header)).rstrip() + "\n")
            f.write("  ".join("-" * width for width in widths).rstrip() + "\n")
            for row in rows:
                f.write("  ".join(str(value).ljust(widths[idx]) for idx, value in enumerate(row)).rstrip() + "\n")

    def _gather_gate_stats(self):
        if not self._gate_stats or not getattr(self, "_distributed", False):
            return
        synchronize()
        class_values = {
            int(class_id): {
                "q": values.get("q", []),
                "u": values.get("u", []),
                "g": values.get("g", []),
                "fusion_gate": values.get("fusion_gate", []),
            }
            for class_id, values in self._gate_class_values.items()
        }
        gathered_values = all_gather(self._gate_values)
        gathered_class_values = all_gather(class_values)
        gathered_rgb_conf = all_gather(self._rgb_conf_matrix)
        if not is_main_process():
            return

        merged_values = {"q": [], "g_all": [], "g_gt": [], "fusion_gate_all": [], "fusion_gate_gt": []}
        for shard in gathered_values:
            for key in merged_values:
                merged_values[key].extend(shard.get(key, []))

        merged_class_values = defaultdict(lambda: {"q": [], "u": [], "g": [], "fusion_gate": []})
        for shard in gathered_class_values:
            for class_id, values in shard.items():
                class_id = int(class_id)
                for key in ("q", "u", "g", "fusion_gate"):
                    merged_class_values[class_id][key].extend(values.get(key, []))

        self._gate_values = merged_values
        self._gate_class_values = merged_class_values
        self._rgb_conf_matrix = sum(gathered_rgb_conf)

    def process(self, inputs, outputs):
        for input, output in zip(inputs, outputs):
            output_dict = output
            output = output_dict["sem_seg"].argmax(dim=0).to(self._cpu_device)
            pred = output.numpy().astype(np.int64, copy=False)
            rgb_pred = None
            if self._gate_stats and "sem_seg_rgb" in output_dict:
                rgb_output = output_dict["sem_seg_rgb"].argmax(dim=0).to(self._cpu_device)
                rgb_pred = rgb_output.numpy().astype(np.int64, copy=False)
            gt = self._read_mapped_gt(input)
            self._save_visualization(input, pred, gt)
            self._update_gate_stats(output_dict, gt)

            valid_gt = (gt >= 0) & (gt < self._num_classes)
            gt = np.where(valid_gt, gt, self._num_classes)
            if rgb_pred is not None:
                valid_rgb_pred = (rgb_pred >= 0) & (rgb_pred < self._num_classes)
                rgb_pred = np.where(valid_rgb_pred, rgb_pred, self._num_classes)
                self._rgb_conf_matrix += np.bincount(
                    (self._num_classes + 1) * rgb_pred.reshape(-1) + gt.reshape(-1),
                    minlength=self._rgb_conf_matrix.size,
                ).reshape(self._rgb_conf_matrix.shape)
            valid_pred = (pred >= 0) & (pred < self._num_classes)
            pred = np.where(valid_pred, pred, self._num_classes)

            self._conf_matrix += np.bincount(
                (self._num_classes + 1) * pred.reshape(-1) + gt.reshape(-1),
                minlength=self._conf_matrix.size,
            ).reshape(self._conf_matrix.shape)

            self._predictions.extend(self.encode_json_sem_seg(pred, input["file_name"]))

    def evaluate(self):
        results = super().evaluate()
        self._gather_gate_stats()
        self._write_gate_stats()
        return results


class BestMetricCheckpointer(hooks.HookBase):
    def __init__(self, eval_period, checkpointer, metric_name, mode="max", output_dir="", file_prefix="model_best"):
        self._eval_period = int(eval_period)
        self._checkpointer = checkpointer
        self._metric_name = metric_name
        self._mode = mode
        self._output_dir = output_dir
        self._file_prefix = file_prefix
        self._best_metric = None
        self._best_iter = None

    def _is_better(self, value):
        if self._best_metric is None:
            return True
        if self._mode == "min":
            return value < self._best_metric
        return value > self._best_metric

    @staticmethod
    def _metric_value(latest_item):
        if isinstance(latest_item, (list, tuple)):
            return latest_item[0]
        return latest_item

    def _maybe_save_best(self):
        latest = self.trainer.storage.latest()
        if self._metric_name not in latest:
            return
        value = float(self._metric_value(latest[self._metric_name]))
        if not math.isfinite(value) or not self._is_better(value):
            return

        self._best_metric = value
        self._best_iter = int(self.trainer.iter)
        if comm.is_main_process():
            self._checkpointer.save(self._file_prefix)
            if self._output_dir:
                os.makedirs(self._output_dir, exist_ok=True)
                payload = {
                    "metric": self._metric_name,
                    "mode": self._mode,
                    "best_metric": self._best_metric,
                    "best_iter": self._best_iter,
                    "checkpoint": f"{self._file_prefix}.pth",
                }
                with open(os.path.join(self._output_dir, f"{self._file_prefix}_metrics.json"), "w", encoding="utf-8") as f:
                    json.dump(payload, f, indent=2)

    def after_step(self):
        next_iter = self.trainer.iter + 1
        if self._eval_period > 0 and next_iter % self._eval_period == 0:
            self._maybe_save_best()

    def after_train(self):
        self._maybe_save_best()

# MaskFormer
from cat_seg import (
    DETRPanopticDatasetMapper,
    MaskFormerPanopticDatasetMapper,
    MaskFormerSemanticDatasetMapper,
    RGBXSemanticDatasetMapper,
    SemanticSegmentorWithTTA,
    add_cat_seg_config,
)


class Trainer(DefaultTrainer):
    """
    Extension of the Trainer class adapted to DETR.
    """

    @staticmethod
    def _needs_mapped_sem_seg_evaluator(dataset_name):
        try:
            records = DatasetCatalog.get(dataset_name)
        except Exception:
            return False
        keys = ("sem_seg_id_map", "sem_seg_color_to_id", "label_shift", "sem_seg_channel")
        return any(any(key in record for key in keys) for record in records[:5])

    def build_hooks(self):
        trainer_hooks = super().build_hooks()
        if self.cfg.TEST.BEST_CHECKPOINTER and self.cfg.TEST.EVAL_PERIOD > 0:
            trainer_hooks.append(
                BestMetricCheckpointer(
                    self.cfg.TEST.EVAL_PERIOD,
                    self.checkpointer,
                    self.cfg.TEST.BEST_METRIC,
                    mode=self.cfg.TEST.BEST_MODE,
                    output_dir=self.cfg.OUTPUT_DIR,
                )
            )
        return trainer_hooks

    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        """
        Create evaluator(s) for a given dataset.
        This uses the special metadata "evaluator_type" associated with each
        builtin dataset. For your own dataset, you can simply create an
        evaluator manually in your script and do not have to worry about the
        hacky if-else logic here.
        """
        if output_folder is None:
            output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")
        evaluator_list = []
        evaluator_type = MetadataCatalog.get(dataset_name).evaluator_type
        if evaluator_type in ["sem_seg", "ade20k_panoptic_seg"]:
            evaluator_cls = RGBXSemSegEvaluator if (
                cfg.INPUT.DATASET_MAPPER_NAME == "rgbx_semantic"
                or cls._needs_mapped_sem_seg_evaluator(dataset_name)
            ) else SemSegEvaluator
            evaluator_kwargs = {
                "distributed": True,
                "output_dir": output_folder,
            }
            if evaluator_cls is RGBXSemSegEvaluator:
                evaluator_kwargs.update({
                    "vis_samples": cfg.TEST.VIS_SAMPLES,
                    "vis_dir": cfg.TEST.VIS_DIR,
                    "gate_stats": cfg.TEST.GATE_STATS,
                    "gate_stats_dir": cfg.TEST.GATE_STATS_DIR,
                })
            evaluator_list.append(
                evaluator_cls(
                    dataset_name,
                    **evaluator_kwargs,
                )
            )

        if evaluator_type == "sem_seg_background":
            evaluator_list.append(
                VOCbEvaluator(
                    dataset_name,
                    distributed=True,
                    output_dir=output_folder,
                )
            )
        if evaluator_type == "coco":
            evaluator_list.append(COCOEvaluator(dataset_name, output_dir=output_folder))
        if evaluator_type in [
            "coco_panoptic_seg",
            "ade20k_panoptic_seg",
            "cityscapes_panoptic_seg",
        ]:
            evaluator_list.append(COCOPanopticEvaluator(dataset_name, output_folder))
        if evaluator_type == "cityscapes_instance":
            assert (
                torch.cuda.device_count() >= comm.get_rank()
            ), "CityscapesEvaluator currently do not work with multiple machines."
            return CityscapesInstanceEvaluator(dataset_name)
        if evaluator_type == "cityscapes_sem_seg":
            assert (
                torch.cuda.device_count() >= comm.get_rank()
            ), "CityscapesEvaluator currently do not work with multiple machines."
            return CityscapesSemSegEvaluator(dataset_name)
        if evaluator_type == "cityscapes_panoptic_seg":
            assert (
                torch.cuda.device_count() >= comm.get_rank()
            ), "CityscapesEvaluator currently do not work with multiple machines."
            evaluator_list.append(CityscapesSemSegEvaluator(dataset_name))
        if len(evaluator_list) == 0:
            raise NotImplementedError(
                "no Evaluator for the dataset {} with the type {}".format(
                    dataset_name, evaluator_type
                )
            )
        elif len(evaluator_list) == 1:
            return evaluator_list[0]
        return DatasetEvaluators(evaluator_list)

    @classmethod
    def build_train_loader(cls, cfg):
        # Semantic segmentation dataset mapper
        if cfg.INPUT.DATASET_MAPPER_NAME == "mask_former_semantic":
            mapper = MaskFormerSemanticDatasetMapper(cfg, True)
        elif cfg.INPUT.DATASET_MAPPER_NAME == "rgbx_semantic":
            mapper = RGBXSemanticDatasetMapper(cfg, True)
        # Panoptic segmentation dataset mapper
        elif cfg.INPUT.DATASET_MAPPER_NAME == "mask_former_panoptic":
            mapper = MaskFormerPanopticDatasetMapper(cfg, True)
        # DETR-style dataset mapper for COCO panoptic segmentation
        elif cfg.INPUT.DATASET_MAPPER_NAME == "detr_panoptic":
            mapper = DETRPanopticDatasetMapper(cfg, True)
        else:
            mapper = None
        return build_detection_train_loader(cfg, mapper=mapper)

    @classmethod
    def build_test_loader(cls, cfg, dataset_name):
        if cfg.INPUT.DATASET_MAPPER_NAME == "rgbx_semantic":
            mapper = RGBXSemanticDatasetMapper(cfg, False)
            return build_detection_test_loader(cfg, dataset_name, mapper=mapper)
        return super().build_test_loader(cfg, dataset_name)

    @classmethod
    def build_lr_scheduler(cls, cfg, optimizer):
        """
        It now calls :func:`detectron2.solver.build_lr_scheduler`.
        Overwrite it if you'd like a different scheduler.
        """
        return build_lr_scheduler(cfg, optimizer)

    @classmethod
    def build_optimizer(cls, cfg, model):
        weight_decay_norm = cfg.SOLVER.WEIGHT_DECAY_NORM
        weight_decay_embed = cfg.SOLVER.WEIGHT_DECAY_EMBED

        defaults = {}
        defaults["lr"] = cfg.SOLVER.BASE_LR
        defaults["weight_decay"] = cfg.SOLVER.WEIGHT_DECAY

        norm_module_types = (
            torch.nn.BatchNorm1d,
            torch.nn.BatchNorm2d,
            torch.nn.BatchNorm3d,
            torch.nn.SyncBatchNorm,
            # NaiveSyncBatchNorm inherits from BatchNorm2d
            torch.nn.GroupNorm,
            torch.nn.InstanceNorm1d,
            torch.nn.InstanceNorm2d,
            torch.nn.InstanceNorm3d,
            torch.nn.LayerNorm,
            torch.nn.LocalResponseNorm,
        )

        params: List[Dict[str, Any]] = []
        memo: Set[torch.nn.parameter.Parameter] = set()
        # import ipdb;
        # ipdb.set_trace()
        for module_name, module in model.named_modules():
            for module_param_name, value in module.named_parameters(recurse=False):
                if not value.requires_grad:
                    continue
                # Avoid duplicating parameters
                if value in memo:
                    continue
                memo.add(value)
                hyperparams = copy.copy(defaults)
                if "backbone" in module_name:
                    hyperparams["lr"] = hyperparams["lr"] * cfg.SOLVER.BACKBONE_MULTIPLIER
                if "clip_model" in module_name:
                    hyperparams["lr"] = hyperparams["lr"] * cfg.SOLVER.CLIP_MULTIPLIER
                # for deformable detr

                if (
                    "relative_position_bias_table" in module_param_name
                    or "absolute_pos_embed" in module_param_name
                ):
                    print(module_param_name)
                    hyperparams["weight_decay"] = 0.0
                if isinstance(module, norm_module_types):
                    hyperparams["weight_decay"] = weight_decay_norm
                if isinstance(module, torch.nn.Embedding):
                    hyperparams["weight_decay"] = weight_decay_embed
                params.append({"params": [value], **hyperparams})

        def maybe_add_full_model_gradient_clipping(optim):
            # detectron2 doesn't have full model gradient clipping now
            clip_norm_val = cfg.SOLVER.CLIP_GRADIENTS.CLIP_VALUE
            enable = (
                cfg.SOLVER.CLIP_GRADIENTS.ENABLED
                and cfg.SOLVER.CLIP_GRADIENTS.CLIP_TYPE == "full_model"
                and clip_norm_val > 0.0
            )

            class FullModelGradientClippingOptimizer(optim):
                def step(self, closure=None):
                    all_params = itertools.chain(*[x["params"] for x in self.param_groups])
                    torch.nn.utils.clip_grad_norm_(all_params, clip_norm_val)
                    super().step(closure=closure)

            return FullModelGradientClippingOptimizer if enable else optim

        optimizer_type = cfg.SOLVER.OPTIMIZER
        if optimizer_type == "SGD":
            optimizer = maybe_add_full_model_gradient_clipping(torch.optim.SGD)(
                params, cfg.SOLVER.BASE_LR, momentum=cfg.SOLVER.MOMENTUM
            )
        elif optimizer_type == "ADAMW":
            optimizer = maybe_add_full_model_gradient_clipping(torch.optim.AdamW)(
                params, cfg.SOLVER.BASE_LR
            )
        else:
            raise NotImplementedError(f"no optimizer type {optimizer_type}")
        if not cfg.SOLVER.CLIP_GRADIENTS.CLIP_TYPE == "full_model":
            optimizer = maybe_add_gradient_clipping(cfg, optimizer)
        return optimizer

    @classmethod
    def test_with_TTA(cls, cfg, model):
        logger = logging.getLogger("detectron2.trainer")
        # In the end of training, run an evaluation with TTA.
        logger.info("Running inference with test-time augmentation ...")
        model = SemanticSegmentorWithTTA(cfg, model)
        evaluators = [
            cls.build_evaluator(
                cfg, name, output_folder=os.path.join(cfg.OUTPUT_DIR, "inference_TTA")
            )
            for name in cfg.DATASETS.TEST
        ]
        res = cls.test(cfg, model, evaluators)
        res = OrderedDict({k + "_TTA": v for k, v in res.items()})
        return res

    @classmethod
    def test_with_output_root(cls, cfg, model, output_root):
        eval_cfg = cfg.clone()
        eval_cfg.defrost()
        eval_cfg.TEST.GATE_STATS_DIR = ""
        eval_cfg.TEST.VIS_DIR = ""
        eval_cfg.freeze()

        multi_dataset = len(eval_cfg.DATASETS.TEST) > 1
        evaluators = []
        for name in eval_cfg.DATASETS.TEST:
            output_folder = os.path.join(output_root, name) if multi_dataset else output_root
            evaluators.append(cls.build_evaluator(eval_cfg, name, output_folder=output_folder))
        return cls.test(eval_cfg, model, evaluators)


def setup(args):
    """
    Create configs and perform basic setups.
    """
    cfg = get_cfg()
    # for poly lr schedule
    add_deeplab_config(cfg)
    add_cat_seg_config(cfg)
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    if (
        not args.eval_only
        and cfg.MODEL.TBF_ENABLED
        and (cfg.LOSS.LAMBDA_REL > 0 or cfg.LOSS.LAMBDA_UTIL > 0)
        and not cfg.DATASETS.QWEN_POLICY_ROOT
    ):
        raise ValueError(
            "DATASETS.QWEN_POLICY_ROOT must be set when TBF Qwen losses are enabled."
        )
    os.environ["CATSEG_MAX_SAMPLES"] = str(cfg.TEST.MAX_SAMPLES)
    if cfg.MODEL.TBF_ENABLED and cfg.LOSS.CF_WARMUP_EPOCHS > 0 and cfg.LOSS.CF_WARMUP_ITERS <= 0:
        train_count = sum(len(DatasetCatalog.get(name)) for name in cfg.DATASETS.TRAIN)
        iters_per_epoch = max(1, math.ceil(train_count / max(1, cfg.SOLVER.IMS_PER_BATCH)))
        cfg.LOSS.CF_WARMUP_ITERS = max(1, int(round(cfg.LOSS.CF_WARMUP_EPOCHS * iters_per_epoch)))
    cfg.freeze()
    default_setup(cfg, args)
    # Setup logger for "mask_former" module
    setup_logger(output=cfg.OUTPUT_DIR, distributed_rank=comm.get_rank(), name="mask_former")
    return cfg


def main(args):
    cfg = setup(args)
    torch.set_float32_matmul_precision("high")
    if args.eval_only:
        model = Trainer.build_model(cfg)
        DetectionCheckpointer(model, save_dir=cfg.OUTPUT_DIR).resume_or_load(
            cfg.MODEL.WEIGHTS, resume=args.resume
        )
        res = Trainer.test(cfg, model)
        if cfg.TEST.AUG.ENABLED:
            res.update(Trainer.test_with_TTA(cfg, model))
        if comm.is_main_process():
            verify_results(cfg, res)
        return res

    trainer = Trainer(cfg)
    trainer.resume_or_load(resume=args.resume)
    train_res = trainer.train()
    if cfg.TEST.EVAL_BEST_MODEL:
        comm.synchronize()
        logger = logging.getLogger("detectron2.trainer")
        best_path = os.path.join(cfg.OUTPUT_DIR, "model_best.pth")
        if os.path.exists(best_path):
            logger.info("Running inference with best checkpoint: %s", best_path)
            DetectionCheckpointer(trainer.model, save_dir=cfg.OUTPUT_DIR).resume_or_load(
                best_path, resume=False
            )
            best_output = os.path.join(cfg.OUTPUT_DIR, cfg.TEST.BEST_INFERENCE_DIR)
            res_best = Trainer.test_with_output_root(cfg, trainer.model, best_output)
            if comm.is_main_process():
                with open(os.path.join(cfg.OUTPUT_DIR, "model_best_eval_results.json"), "w", encoding="utf-8") as f:
                    json.dump(res_best, f, indent=2)
        else:
            logger.warning("TEST.EVAL_BEST_MODEL is enabled but %s does not exist.", best_path)
    return train_res


if __name__ == "__main__":
    args = default_argument_parser().parse_args()
    print("Command Line Args:", args)
    launch(
        main,
        args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=args.dist_url,
        args=(args,),
    )
