# Copyright (c) Facebook, Inc. and its affiliates.
from typing import Tuple

import torch
from torch import nn
from torch.nn import functional as F

from detectron2.config import configurable
from detectron2.data import MetadataCatalog
from detectron2.modeling import META_ARCH_REGISTRY, build_backbone, build_sem_seg_head
from detectron2.modeling.backbone import Backbone
from detectron2.modeling.postprocessing import sem_seg_postprocess
from detectron2.structures import ImageList
from detectron2.utils.memory import _ignore_torch_cuda_oom

from einops import rearrange


class ShallowThermalStem(nn.Module):
    def __init__(self, hidden_dim=32, residual_scale=0.1):
        super().__init__()
        self.residual_scale = float(residual_scale)
        self.net = nn.Sequential(
            nn.Conv2d(3, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, 3, kernel_size=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return x + self.residual_scale * self.net(x)


@META_ARCH_REGISTRY.register()
class CATSeg(nn.Module):
    @configurable
    def __init__(
        self,
        *,
        backbone: Backbone,
        sem_seg_head: nn.Module,
        size_divisibility: int,
        pixel_mean: Tuple[float],
        pixel_std: Tuple[float],
        clip_pixel_mean: Tuple[float],
        clip_pixel_std: Tuple[float],
        train_class_json: str,
        test_class_json: str,
        sliding_window: bool,
        clip_finetune: str,
        backbone_multiplier: float,
        clip_pretrained: str,
        tbf_enabled: bool,
        x_adapter_dim: int,
        x_stem_enabled: bool,
        x_stem_dim: int,
        x_stem_residual_scale: float,
        x_clip_pixel_mean: Tuple[float],
        x_clip_pixel_std: Tuple[float],
        freeze_rgb_line: bool,
        freeze_think_heads: bool,
        lambda_rel: float,
        lambda_util: float,
        lambda_cf_max: float,
        lambda_gate_sparsity: float,
        lambda_rgb_preserve: float,
        rgb_preserve_utility_threshold: float,
        cf_warmup_epochs: int,
        cf_warmup_iters: int,
        cf_temperature: float,
        cf_conf_threshold: float,
        cf_conf_power: float,
        test_gate_stats: bool,
    ):
        """
        Args:
            sem_seg_head: a module that predicts semantic segmentation from backbone features
        """
        super().__init__()
        self.backbone = backbone
        self.sem_seg_head = sem_seg_head
        if size_divisibility < 0:
            size_divisibility = self.backbone.size_divisibility
        self.size_divisibility = size_divisibility

        self.register_buffer("pixel_mean", torch.Tensor(pixel_mean).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.Tensor(pixel_std).view(-1, 1, 1), False)
        self.register_buffer("clip_pixel_mean", torch.Tensor(clip_pixel_mean).view(-1, 1, 1), False)
        self.register_buffer("clip_pixel_std", torch.Tensor(clip_pixel_std).view(-1, 1, 1), False)
        self.register_buffer("x_clip_pixel_mean", torch.Tensor(x_clip_pixel_mean).view(-1, 1, 1), False)
        self.register_buffer("x_clip_pixel_std", torch.Tensor(x_clip_pixel_std).view(-1, 1, 1), False)
        
        self.train_class_json = train_class_json
        self.test_class_json = test_class_json

        self.clip_finetune = clip_finetune
        for name, params in self.sem_seg_head.predictor.clip_model.named_parameters():
            if "transformer" in name:
                if clip_finetune == "prompt":
                    params.requires_grad = True if "prompt" in name else False
                elif clip_finetune == "attention":
                    if "attn" in name:
                        # QV fine-tuning for attention blocks
                        params.requires_grad = True if "q_proj" in name or "v_proj" in name else False
                    elif "position" in name:
                        params.requires_grad = True
                    else:
                        params.requires_grad = False
                elif clip_finetune == "full":
                    params.requires_grad = True
                else:
                    params.requires_grad = False
            else:
                params.requires_grad = False

        self.sliding_window = sliding_window
        self.clip_resolution = (384, 384) if clip_pretrained == "ViT-B/16" else (336, 336)

        self.visual_dim, self.clip_embed_dim = self._get_clip_dims(
            self.sem_seg_head.predictor.clip_model, clip_pretrained
        )
        self.upsample1 = nn.ConvTranspose2d(self.visual_dim, 256, kernel_size=2, stride=2)
        self.upsample2 = nn.ConvTranspose2d(self.visual_dim, 128, kernel_size=4, stride=4)

        self.layer_indexes = [3, 7] if clip_pretrained == "ViT-B/16" else [7, 15] 
        self.layers = []
        for l in self.layer_indexes:
            self.sem_seg_head.predictor.clip_model.visual.transformer.resblocks[l].register_forward_hook(lambda m, _, o: self.layers.append(o))

        self.tbf_enabled = tbf_enabled
        self.lambda_rel = lambda_rel
        self.lambda_util = lambda_util
        self.lambda_cf_max = lambda_cf_max
        self.lambda_gate_sparsity = lambda_gate_sparsity
        self.lambda_rgb_preserve = lambda_rgb_preserve
        self.rgb_preserve_utility_threshold = rgb_preserve_utility_threshold
        self.freeze_rgb_line = freeze_rgb_line
        self.freeze_think_heads = freeze_think_heads
        self.cf_warmup_epochs = cf_warmup_epochs
        self.cf_warmup_iters = cf_warmup_iters
        self.cf_temperature = cf_temperature
        self.cf_conf_threshold = cf_conf_threshold
        self.cf_conf_power = cf_conf_power
        self.test_gate_stats = test_gate_stats
        self.x_stem = ShallowThermalStem(
            hidden_dim=x_stem_dim,
            residual_scale=x_stem_residual_scale,
        ) if tbf_enabled and x_stem_enabled else None
        self.x_adapter = nn.Sequential(
            nn.Linear(self.clip_embed_dim, x_adapter_dim),
            nn.GELU(),
            nn.Linear(x_adapter_dim, self.clip_embed_dim),
        ) if tbf_enabled else None
        if self.x_adapter is not None:
            nn.init.zeros_(self.x_adapter[-1].weight)
            nn.init.zeros_(self.x_adapter[-1].bias)
        if self.tbf_enabled and self.freeze_rgb_line:
            self._freeze_rgb_line_for_tbf()
        if self.tbf_enabled and self.freeze_think_heads:
            self._freeze_think_heads_for_tbf()


    @staticmethod
    def _get_clip_dims(clip_model, clip_pretrained):
        visual = clip_model.visual
        proj = getattr(visual, "proj", None)
        if isinstance(proj, torch.Tensor):
            return int(proj.shape[0]), int(proj.shape[1])
        if isinstance(proj, nn.Linear):
            return int(proj.in_features), int(proj.out_features)

        visual_dim = getattr(getattr(visual, "transformer", None), "width", None)
        clip_embed_dim = getattr(visual, "output_dim", None)
        if visual_dim is not None and clip_embed_dim is not None:
            return int(visual_dim), int(clip_embed_dim)

        if clip_pretrained == "ViT-B/16":
            return 768, 512
        if clip_pretrained == "ViT-L/14@336px":
            return 1024, 768
        return 1024, 768

    def _freeze_rgb_line_for_tbf(self):
        for param in self.sem_seg_head.parameters():
            param.requires_grad = False
        for param in self.upsample1.parameters():
            param.requires_grad = False
        for param in self.upsample2.parameters():
            param.requires_grad = False

        selective_fusion = getattr(
            getattr(self.sem_seg_head.predictor, "transformer", None),
            "selective_fusion",
            None,
        )
        if selective_fusion is not None:
            for param in selective_fusion.parameters():
                param.requires_grad = True
        if self.x_adapter is not None:
            for param in self.x_adapter.parameters():
                param.requires_grad = True
        if self.x_stem is not None:
            for param in self.x_stem.parameters():
                param.requires_grad = True

    def _selective_fusion_module(self):
        return getattr(
            getattr(self.sem_seg_head.predictor, "transformer", None),
            "selective_fusion",
            None,
        )

    def _freeze_think_heads_for_tbf(self):
        selective_fusion = self._selective_fusion_module()
        if selective_fusion is None:
            return
        for module_name in ("q_head", "text_proj", "utility_mlp"):
            module = getattr(selective_fusion, module_name, None)
            if module is None:
                continue
            for param in module.parameters():
                param.requires_grad = False


    @classmethod
    def from_config(cls, cfg):
        backbone = None
        sem_seg_head = build_sem_seg_head(cfg, None)
        
        return {
            "backbone": backbone,
            "sem_seg_head": sem_seg_head,
            "size_divisibility": cfg.MODEL.MASK_FORMER.SIZE_DIVISIBILITY,
            "pixel_mean": cfg.MODEL.PIXEL_MEAN,
            "pixel_std": cfg.MODEL.PIXEL_STD,
            "clip_pixel_mean": cfg.MODEL.CLIP_PIXEL_MEAN,
            "clip_pixel_std": cfg.MODEL.CLIP_PIXEL_STD,
            "train_class_json": cfg.MODEL.SEM_SEG_HEAD.TRAIN_CLASS_JSON,
            "test_class_json": cfg.MODEL.SEM_SEG_HEAD.TEST_CLASS_JSON,
            "sliding_window": cfg.TEST.SLIDING_WINDOW,
            "clip_finetune": cfg.MODEL.SEM_SEG_HEAD.CLIP_FINETUNE,
            "backbone_multiplier": cfg.SOLVER.BACKBONE_MULTIPLIER,
            "clip_pretrained": cfg.MODEL.SEM_SEG_HEAD.CLIP_PRETRAINED,
            "tbf_enabled": cfg.MODEL.TBF_ENABLED,
            "x_adapter_dim": cfg.MODEL.X_ADAPTER_DIM,
            "x_stem_enabled": cfg.MODEL.X_STEM_ENABLED,
            "x_stem_dim": cfg.MODEL.X_STEM_DIM,
            "x_stem_residual_scale": cfg.MODEL.X_STEM_RESIDUAL_SCALE,
            "x_clip_pixel_mean": cfg.MODEL.X_CLIP_PIXEL_MEAN,
            "x_clip_pixel_std": cfg.MODEL.X_CLIP_PIXEL_STD,
            "freeze_rgb_line": cfg.MODEL.FREEZE_RGB_LINE,
            "freeze_think_heads": cfg.MODEL.FREEZE_THINK_HEADS,
            "lambda_rel": cfg.LOSS.LAMBDA_REL,
            "lambda_util": cfg.LOSS.LAMBDA_UTIL,
            "lambda_cf_max": cfg.LOSS.LAMBDA_CF_MAX,
            "lambda_gate_sparsity": cfg.LOSS.LAMBDA_GATE_SPARSITY,
            "lambda_rgb_preserve": cfg.LOSS.LAMBDA_RGB_PRESERVE,
            "rgb_preserve_utility_threshold": cfg.LOSS.RGB_PRESERVE_UTILITY_THRESHOLD,
            "cf_warmup_epochs": cfg.LOSS.CF_WARMUP_EPOCHS,
            "cf_warmup_iters": cfg.LOSS.CF_WARMUP_ITERS,
            "cf_temperature": cfg.LOSS.CF_TEMPERATURE,
            "cf_conf_threshold": cfg.LOSS.CF_CONF_THRESHOLD,
            "cf_conf_power": cfg.LOSS.CF_CONF_POWER,
            "test_gate_stats": cfg.TEST.GATE_STATS,
        }

    @property
    def device(self):
        return self.pixel_mean.device

    def _encode_clip(self, clip_images_resized):
        self.layers = []
        clip_features = self.sem_seg_head.predictor.clip_model.encode_image(clip_images_resized, dense=True)
        image_features = clip_features[:, 1:, :]
        res3 = rearrange(image_features, "B (H W) C -> B C H W", H=24)
        res4 = rearrange(self.layers[0][1:, :, :], "(H W) B C -> B C H W", H=24)
        res5 = rearrange(self.layers[1][1:, :, :], "(H W) B C -> B C H W", H=24)
        res4 = self.upsample1(res4)
        res5 = self.upsample2(res5)
        return clip_features, {'res5': res5, 'res4': res4, 'res3': res3}

    def _adapt_x_features(self, clip_features):
        if self.x_adapter is None:
            return clip_features
        adapted = clip_features.clone()
        adapted[:, 1:, :] = adapted[:, 1:, :] + self.x_adapter(adapted[:, 1:, :])
        return adapted

    @staticmethod
    def _ensure_three_channels(x):
        if x.shape[0] == 1:
            return x.repeat(3, 1, 1)
        if x.shape[0] > 3:
            return x[:3]
        return x

    def _prepare_x_clip_tensor(self, x_tensor):
        if self.x_stem is not None:
            x_tensor = self.x_stem(x_tensor)
        return x_tensor

    def _stack_optional(self, batched_inputs, key):
        if any(key not in x for x in batched_inputs):
            return None
        return torch.stack([x[key].to(self.device) for x in batched_inputs], dim=0).float()

    def _weighted_bce(self, pred, target, weight):
        loss = F.binary_cross_entropy(pred, target, reduction="none")
        denom = weight.sum().clamp_min(1.0)
        return (loss * weight).sum() / denom

    @staticmethod
    def _log_scalar(name, value):
        try:
            from detectron2.utils.events import get_event_storage
            storage = get_event_storage()
        except Exception:
            return
        if isinstance(value, torch.Tensor):
            if value.numel() == 0:
                return
            value = value.detach().float().mean().item()
        storage.put_scalar(name, float(value), smoothing_hint=False)

    def _log_tbf_stats(self, aux):
        if not self.training:
            return
        with torch.no_grad():
            for key in ("q", "u", "g", "fusion_gate", "q_logit", "u_logit"):
                if key in aux:
                    self._log_scalar(f"tbf/{key}_mean", aux[key].mean())
            for key in ("alpha", "gamma", "gamma_max", "gate_q_weight", "gate_u_weight", "gate_bias"):
                if key in aux:
                    self._log_scalar(f"tbf/{key}", aux[key])
            if "delta" in aux:
                self._log_scalar("tbf/delta_abs_mean", aux["delta"].abs().mean())
            if "delta" in aux and "fusion_gate" in aux:
                correction = aux["fusion_gate"][:, None] * aux["delta"]
                self._log_scalar("tbf/correction_abs_mean", correction.abs().mean())

    def _token_targets(self, targets, size):
        return F.interpolate(targets[:, None].float(), size=size, mode="nearest").long().squeeze(1)

    def _qwen_losses(self, aux, targets):
        zero = aux["q"].sum() * 0.0
        losses = {}
        if self.lambda_rel > 0:
            losses["loss_qwen_reliability"] = zero
        if self.lambda_util > 0:
            losses["loss_qwen_utility"] = zero
        valid = self._stack_optional(self._current_batched_inputs, "qwen_valid")
        if valid is None or valid.sum() <= 0:
            return losses
        q_target = self._stack_optional(self._current_batched_inputs, "qwen_reliability")
        u_target = self._stack_optional(self._current_batched_inputs, "qwen_utility")
        confidence = self._stack_optional(self._current_batched_inputs, "qwen_confidence")
        q = aux["q"]
        u = aux["u"]
        if valid.shape[-2:] != q.shape[-2:]:
            valid = F.interpolate(valid, size=q.shape[-2:], mode="nearest")
            q_target = F.interpolate(q_target, size=q.shape[-2:], mode="nearest")
            u_target = F.interpolate(u_target, size=q.shape[-2:], mode="nearest")
            confidence = F.interpolate(confidence, size=q.shape[-2:], mode="nearest")
        weight = valid * confidence
        self._log_scalar("tbf/qwen_valid_ratio", valid.mean())
        self._log_scalar("tbf/qwen_confidence_mean", confidence[valid > 0].mean() if (valid > 0).any() else confidence.sum() * 0.0)
        if self.lambda_rel > 0:
            self._log_scalar(
                "tbf/qwen_reliability_target_mean",
                (q_target * weight).sum() / weight.sum().clamp_min(1.0),
            )
            losses["loss_qwen_reliability"] = self.lambda_rel * self._weighted_bce(q, q_target, weight)

        token_targets = self._token_targets(targets, q.shape[-2:])
        class_valid = (token_targets != self.sem_seg_head.ignore_value) & (token_targets >= 0) & (token_targets < u.shape[1])
        gather_index = token_targets.clamp(0, u.shape[1] - 1)[:, None]
        u_gt = torch.gather(u, 1, gather_index)
        util_weight = weight * class_valid[:, None].float()
        if self.lambda_util > 0 and util_weight.sum() > 0:
            self._log_scalar(
                "tbf/qwen_utility_target_mean",
                (u_target * util_weight).sum() / util_weight.sum().clamp_min(1.0),
            )
            losses["loss_qwen_utility"] = self.lambda_util * self._weighted_bce(u_gt, u_target, util_weight)
        return losses

    def _cf_weight(self):
        if self.lambda_cf_max <= 0:
            return 0.0
        try:
            from detectron2.utils.events import get_event_storage
            iteration = get_event_storage().iter
        except Exception:
            iteration = self.cf_warmup_iters
        warmup = max(1, int(self.cf_warmup_iters))
        return self.lambda_cf_max * min(1.0, float(iteration) / warmup)

    def _counterfactual_loss(self, aux, targets, output_size):
        if self.lambda_cf_max <= 0:
            return None
        zero = aux["g"].sum() * 0.0
        weight = self._cf_weight()
        self._log_scalar("tbf/counterfactual_weight", weight)
        if weight <= 0 or "pred_rgb" not in aux or "pred_trial" not in aux:
            return zero
        pred_rgb = F.interpolate(aux["pred_rgb"], size=output_size, mode="bilinear", align_corners=False)
        pred_trial = F.interpolate(aux["pred_trial"], size=output_size, mode="bilinear", align_corners=False)
        safe_targets = targets.clone()
        invalid = (safe_targets == self.sem_seg_head.ignore_value) | (safe_targets < 0) | (safe_targets >= pred_rgb.shape[1])
        safe_targets[invalid] = 0
        ce_rgb = F.cross_entropy(pred_rgb, safe_targets, reduction="none")
        ce_trial = F.cross_entropy(pred_trial, safe_targets, reduction="none")
        ce_rgb[invalid] = 0
        ce_trial[invalid] = 0
        token_size = aux["g"].shape[-2:]
        ce_rgb_token = F.interpolate(ce_rgb[:, None], size=token_size, mode="area").squeeze(1)
        ce_trial_token = F.interpolate(ce_trial[:, None], size=token_size, mode="area").squeeze(1)
        target = torch.sigmoid((ce_rgb_token - ce_trial_token) / self.cf_temperature).detach()

        token_targets = self._token_targets(targets, token_size)
        class_valid = (token_targets != self.sem_seg_head.ignore_value) & (token_targets >= 0) & (token_targets < aux["g"].shape[1])
        if class_valid.sum() <= 0:
            return zero
        gather_index = token_targets.clamp(0, aux["g"].shape[1] - 1)[:, None]
        g_gt = torch.gather(aux["g"], 1, gather_index).squeeze(1)
        g_valid = g_gt[class_valid]
        target_valid = target[class_valid]
        cf_conf = (target_valid - 0.5).abs() * 2.0
        if self.cf_conf_power != 1.0:
            cf_conf = cf_conf.clamp_min(1e-6).pow(self.cf_conf_power)
        if self.cf_conf_threshold > 0:
            confident = cf_conf >= self.cf_conf_threshold
            self._log_scalar("tbf/counterfactual_confident_ratio", confident.float().mean())
            if confident.sum() <= 0:
                return zero
            g_valid = g_valid[confident]
            target_valid = target_valid[confident]
            cf_conf = cf_conf[confident]
        self._log_scalar("tbf/counterfactual_target_mean", target_valid.mean())
        self._log_scalar("tbf/counterfactual_conf_mean", cf_conf.mean())
        loss = F.binary_cross_entropy(g_valid, target_valid, reduction="none")
        loss = (loss * cf_conf).sum() / cf_conf.sum().clamp_min(1e-6)
        return weight * loss

    def _gate_sparsity_loss(self, aux):
        if self.lambda_gate_sparsity <= 0 or "g" not in aux:
            return None
        return self.lambda_gate_sparsity * aux["g"].mean()

    def _rgb_preservation_loss(self, aux, fused_logits):
        if self.lambda_rgb_preserve <= 0 or "pred_rgb" not in aux:
            return None
        zero = fused_logits.sum() * 0.0
        valid = self._stack_optional(self._current_batched_inputs, "qwen_valid")
        u_target = self._stack_optional(self._current_batched_inputs, "qwen_utility")
        confidence = self._stack_optional(self._current_batched_inputs, "qwen_confidence")
        if valid is None or valid.sum() <= 0:
            return zero

        if valid.shape[-2:] != fused_logits.shape[-2:]:
            valid = F.interpolate(valid, size=fused_logits.shape[-2:], mode="nearest")
            u_target = F.interpolate(u_target, size=fused_logits.shape[-2:], mode="nearest")
            confidence = F.interpolate(confidence, size=fused_logits.shape[-2:], mode="nearest")
        preserve = (u_target <= self.rgb_preserve_utility_threshold).float()
        weight = valid * confidence * preserve
        if weight.sum() <= 0:
            return zero

        rgb_logits = F.interpolate(aux["pred_rgb"].detach(), size=fused_logits.shape[-2:], mode="bilinear", align_corners=False)
        diff = F.smooth_l1_loss(fused_logits, rgb_logits, reduction="none").mean(dim=1, keepdim=True)
        return self.lambda_rgb_preserve * (diff * weight).sum() / weight.sum().clamp_min(1.0)
    
    def forward(self, batched_inputs):
        """
        Args:
            batched_inputs: a list, batched outputs of :class:`DatasetMapper`.
                Each item in the list contains the inputs for one image.
                For now, each item in the list is a dict that contains:
                   * "image": Tensor, image in (C, H, W) format.
                   * "instances": per-region ground truth
                   * Other information that's included in the original dicts, such as:
                     "height", "width" (int): the output resolution of the model (may be different
                     from input resolution), used in inference.
        Returns:
            list[dict]:
                each dict has the results for one image. The dict contains the following keys:

                * "sem_seg":
                    A Tensor that represents the
                    per-pixel segmentation prediced by the head.
                    The prediction has shape KxHxW that represents the logits of
                    each class for each pixel.
        """
        
        self._current_batched_inputs = batched_inputs
        images = [x["image"].to(self.device) for x in batched_inputs]
        if not self.training and self.sliding_window:
            return self.inference_sliding_window(batched_inputs)

        clip_images = [(x - self.clip_pixel_mean) / self.clip_pixel_std for x in images]
        clip_images = ImageList.from_tensors(clip_images, self.size_divisibility)

        clip_images_resized = F.interpolate(clip_images.tensor, size=self.clip_resolution, mode='bilinear', align_corners=False, )
        clip_features, features = self._encode_clip(clip_images_resized)

        x_clip_features = None
        if self.tbf_enabled and any("thermal" in x for x in batched_inputs):
            x_images = [
                self._ensure_three_channels(x["thermal"].to(self.device, dtype=torch.float32))
                for x in batched_inputs
            ]
            x_clip_images = [(x - self.x_clip_pixel_mean) / self.x_clip_pixel_std for x in x_images]
            x_clip_images = ImageList.from_tensors(x_clip_images, self.size_divisibility)
            x_clip_images_resized = F.interpolate(x_clip_images.tensor, size=self.clip_resolution, mode='bilinear', align_corners=False, )
            x_clip_images_resized = self._prepare_x_clip_tensor(x_clip_images_resized)
            x_clip_features, _ = self._encode_clip(x_clip_images_resized)
            x_clip_features = self._adapt_x_features(x_clip_features)

        return_aux = (self.training or self.test_gate_stats) and x_clip_features is not None
        outputs = self.sem_seg_head(clip_features, features, x_features=x_clip_features, return_aux=return_aux)
        aux_outputs = {}
        if isinstance(outputs, tuple):
            outputs, aux_outputs = outputs
        if self.training:
            targets = torch.stack([x["sem_seg"].to(self.device) for x in batched_inputs], dim=0)
            outputs = F.interpolate(outputs, size=(targets.shape[-2], targets.shape[-1]), mode="bilinear", align_corners=False)
            fused_logits = outputs
            
            num_classes = outputs.shape[1]
            mask = targets != self.sem_seg_head.ignore_value

            outputs = outputs.permute(0,2,3,1)
            _targets = torch.zeros(outputs.shape, device=self.device)
            _onehot = F.one_hot(targets[mask], num_classes=num_classes).float()
            _targets[mask] = _onehot
            
            loss = F.binary_cross_entropy_with_logits(outputs, _targets)
            losses = {"loss_sem_seg" : loss}
            if aux_outputs:
                self._log_tbf_stats(aux_outputs)
                losses.update(self._qwen_losses(aux_outputs, targets))
                cf_loss = self._counterfactual_loss(aux_outputs, targets, targets.shape[-2:])
                if cf_loss is not None:
                    losses["loss_counterfactual_gate"] = cf_loss
                gate_sparsity_loss = self._gate_sparsity_loss(aux_outputs)
                if gate_sparsity_loss is not None:
                    losses["loss_gate_sparsity"] = gate_sparsity_loss
                rgb_preservation_loss = self._rgb_preservation_loss(aux_outputs, fused_logits)
                if rgb_preservation_loss is not None:
                    losses["loss_rgb_preservation"] = rgb_preservation_loss
            return losses

        else:
            outputs = outputs.sigmoid()
            image_size = clip_images.image_sizes[0]
            height = batched_inputs[0].get("height", image_size[0])
            width = batched_inputs[0].get("width", image_size[1])

            output = sem_seg_postprocess(outputs[0], image_size, height, width)
            processed_results = [{'sem_seg': output}]
            if self.test_gate_stats and aux_outputs:
                processed_results[0]["gate_stats"] = {
                    key: aux_outputs[key][0].detach().cpu()
                    for key in ("q", "u", "g", "fusion_gate")
                    if key in aux_outputs
                }
                if "pred_rgb" in aux_outputs:
                    rgb_outputs = aux_outputs["pred_rgb"].sigmoid()
                    processed_results[0]["sem_seg_rgb"] = sem_seg_postprocess(
                        rgb_outputs[0],
                        image_size,
                        height,
                        width,
                    )
            return processed_results


    @torch.no_grad()
    def inference_sliding_window(self, batched_inputs, kernel=384, overlap=0.333, out_res=[640, 640]):
        images = [x["image"].to(self.device, dtype=torch.float32) for x in batched_inputs]
        stride = int(kernel * (1 - overlap))
        unfold = nn.Unfold(kernel_size=kernel, stride=stride)
        fold = nn.Fold(out_res, kernel_size=kernel, stride=stride)

        image = F.interpolate(images[0].unsqueeze(0), size=out_res, mode='bilinear', align_corners=False).squeeze()
        image = rearrange(unfold(image), "(C H W) L-> L C H W", C=3, H=kernel)
        global_image = F.interpolate(images[0].unsqueeze(0), size=(kernel, kernel), mode='bilinear', align_corners=False)
        image = torch.cat((image, global_image), dim=0)

        clip_images = (image - self.clip_pixel_mean) / self.clip_pixel_std
        clip_images = F.interpolate(clip_images, size=self.clip_resolution, mode='bilinear', align_corners=False, )
        clip_features, features = self._encode_clip(clip_images)

        x_clip_features = None
        if self.tbf_enabled and "thermal" in batched_inputs[0]:
            x_image = self._ensure_three_channels(batched_inputs[0]["thermal"].to(self.device, dtype=torch.float32))
            x_image = F.interpolate(x_image.unsqueeze(0), size=out_res, mode='bilinear', align_corners=False).squeeze()
            x_image = rearrange(unfold(x_image), "(C H W) L-> L C H W", C=3, H=kernel)
            x_global_image = F.interpolate(
                self._ensure_three_channels(batched_inputs[0]["thermal"].to(self.device, dtype=torch.float32)).unsqueeze(0),
                size=(kernel, kernel),
                mode='bilinear',
                align_corners=False,
            )
            x_image = torch.cat((x_image, x_global_image), dim=0)
            x_clip_images = (x_image - self.x_clip_pixel_mean) / self.x_clip_pixel_std
            x_clip_images = F.interpolate(x_clip_images, size=self.clip_resolution, mode='bilinear', align_corners=False, )
            x_clip_images = self._prepare_x_clip_tensor(x_clip_images)
            x_clip_features, _ = self._encode_clip(x_clip_images)
            x_clip_features = self._adapt_x_features(x_clip_features)

        outputs = self.sem_seg_head(clip_features, features, x_features=x_clip_features)

        outputs = F.interpolate(outputs, size=kernel, mode="bilinear", align_corners=False)
        outputs = outputs.sigmoid()
        
        global_output = outputs[-1:]
        global_output = F.interpolate(global_output, size=out_res, mode='bilinear', align_corners=False,)
        outputs = outputs[:-1]
        outputs = fold(outputs.flatten(1).T) / fold(unfold(torch.ones([1] + out_res, device=self.device)))
        outputs = (outputs + global_output) / 2.

        height = batched_inputs[0].get("height", out_res[0])
        width = batched_inputs[0].get("width", out_res[1])
        output = sem_seg_postprocess(outputs[0], out_res, height, width)
        return [{'sem_seg': output}]
