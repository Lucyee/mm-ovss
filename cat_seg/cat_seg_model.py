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


class ModalContributionFusion(nn.Module):
    def __init__(self, feature_dim, num_modals, hidden_dim=256):
        super().__init__()
        self.num_modals = num_modals
        self.scorer = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, clip_features_by_modal, guidance_by_modal):
        modal_tokens = torch.stack([x[:, 0, :] for x in clip_features_by_modal], dim=1)
        logits = self.scorer(modal_tokens).squeeze(-1)
        weights = logits.softmax(dim=1)

        fused_clip = torch.stack(clip_features_by_modal, dim=1)
        fused_clip = (fused_clip * weights[:, :, None, None]).sum(dim=1)

        fused_guidance = {}
        for key in guidance_by_modal[0].keys():
            stacked = torch.stack([features[key] for features in guidance_by_modal], dim=1)
            fused_guidance[key] = (stacked * weights[:, :, None, None, None]).sum(dim=1)
        return fused_clip, fused_guidance, weights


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
        multimodal_enabled: bool,
        multimodal_modals: Tuple[str],
        multimodal_fusion_hidden_dim: int,
        contribution_loss_weight: float,
        appearance_guidance_dim: int,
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

        self.proj_dim = 768 if clip_pretrained == "ViT-B/16" else 1024
        self.upsample1 = nn.ConvTranspose2d(self.proj_dim, 256, kernel_size=2, stride=2)
        self.upsample2 = nn.ConvTranspose2d(self.proj_dim, 128, kernel_size=4, stride=4)

        self.layer_indexes = [3, 7] if clip_pretrained == "ViT-B/16" else [7, 15] 
        self.layers = []
        for l in self.layer_indexes:
            self.sem_seg_head.predictor.clip_model.visual.transformer.resblocks[l].register_forward_hook(lambda m, _, o: self.layers.append(o))

        self.multimodal_enabled = multimodal_enabled
        self.multimodal_modals = list(multimodal_modals)
        self.contribution_loss_weight = contribution_loss_weight
        self.modal_fusion = (
            ModalContributionFusion(appearance_guidance_dim, len(self.multimodal_modals), multimodal_fusion_hidden_dim)
            if multimodal_enabled
            else None
        )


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
            "multimodal_enabled": cfg.MODEL.MULTIMODAL.ENABLED,
            "multimodal_modals": tuple(cfg.MODEL.MULTIMODAL.MODALS),
            "multimodal_fusion_hidden_dim": cfg.MODEL.MULTIMODAL.FUSION_HIDDEN_DIM,
            "contribution_loss_weight": cfg.MODEL.MULTIMODAL.CONTRIBUTION_LOSS_WEIGHT,
            "appearance_guidance_dim": cfg.MODEL.SEM_SEG_HEAD.APPEARANCE_GUIDANCE_DIM,
        }

    @property
    def device(self):
        return self.pixel_mean.device

    def _encode_clip_tensor(self, clip_tensor):
        self.layers = []
        clip_tensor = F.interpolate(
            clip_tensor,
            size=self.clip_resolution,
            mode='bilinear',
            align_corners=False,
        )
        clip_features = self.sem_seg_head.predictor.clip_model.encode_image(clip_tensor, dense=True)
        image_features = clip_features[:, 1:, :]

        res3 = rearrange(image_features, "B (H W) C -> B C H W", H=24)
        res4 = rearrange(self.layers[0][1:, :, :], "(H W) B C -> B C H W", H=24)
        res5 = rearrange(self.layers[1][1:, :, :], "(H W) B C -> B C H W", H=24)
        res4 = self.upsample1(res4)
        res5 = self.upsample2(res5)
        return clip_features, {'res5': res5, 'res4': res4, 'res3': res3}

    def _prepare_multimodal_features(self, batched_inputs):
        clip_features_by_modal = []
        guidance_by_modal = []
        for modal in self.multimodal_modals:
            modal_images = []
            for x in batched_inputs:
                images = x.get("modal_images", None)
                modal_image = images[modal] if images is not None and modal in images else x["image"]
                modal_images.append(modal_image.to(self.device))
            modal_images = [(x - self.clip_pixel_mean) / self.clip_pixel_std for x in modal_images]
            modal_images = ImageList.from_tensors(modal_images, self.size_divisibility).tensor
            clip_features, guidance = self._encode_clip_tensor(modal_images)
            clip_features_by_modal.append(clip_features)
            guidance_by_modal.append(guidance)
        return self.modal_fusion(clip_features_by_modal, guidance_by_modal)

    def _qwen_contribution_loss(self, batched_inputs, contribution):
        targets = []
        for x in batched_inputs:
            weights = x.get("qwen_modal_weights")
            if weights is None:
                return None
            targets.append(weights.to(self.device, dtype=contribution.dtype))
        targets = torch.stack(targets, dim=0)
        if targets.shape != contribution.shape:
            return None
        targets = targets / targets.sum(dim=1, keepdim=True).clamp_min(1e-6)
        return F.kl_div((contribution + 1e-6).log(), targets, reduction="batchmean")
    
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
        
        images = [x["image"].to(self.device) for x in batched_inputs]
        if not self.training and self.sliding_window:
            return self.inference_sliding_window(batched_inputs)

        clip_images = [(x - self.clip_pixel_mean) / self.clip_pixel_std for x in images]
        clip_images = ImageList.from_tensors(clip_images, self.size_divisibility)

        contribution = None
        if self.multimodal_enabled and self.modal_fusion is not None and "modal_images" in batched_inputs[0]:
            clip_features, features, contribution = self._prepare_multimodal_features(batched_inputs)
        else:
            clip_features, features = self._encode_clip_tensor(clip_images.tensor)

        outputs = self.sem_seg_head(clip_features, features)
        if self.training:
            targets = torch.stack([x["sem_seg"].to(self.device) for x in batched_inputs], dim=0)
            outputs = F.interpolate(outputs, size=(targets.shape[-2], targets.shape[-1]), mode="bilinear", align_corners=False)
            
            num_classes = outputs.shape[1]
            mask = targets != self.sem_seg_head.ignore_value

            outputs = outputs.permute(0,2,3,1)
            _targets = torch.zeros(outputs.shape, device=self.device)
            _onehot = F.one_hot(targets[mask], num_classes=num_classes).float()
            _targets[mask] = _onehot
            
            loss = F.binary_cross_entropy_with_logits(outputs, _targets)
            losses = {"loss_sem_seg" : loss}
            if contribution is not None and self.contribution_loss_weight > 0:
                contribution_loss = self._qwen_contribution_loss(batched_inputs, contribution)
                if contribution_loss is not None:
                    losses["loss_modal_contribution"] = contribution_loss * self.contribution_loss_weight
            return losses

        else:
            outputs = outputs.sigmoid()
            padded_size = clip_images.tensor.shape[-2:]
            image_size = batched_inputs[0].get("ori_size", clip_images.image_sizes[0])
            image_size = tuple(int(x) for x in image_size)
            height = batched_inputs[0].get("height", image_size[0])
            width = batched_inputs[0].get("width", image_size[1])

            output = F.interpolate(outputs, size=padded_size, mode="bilinear", align_corners=False)[0]
            output = output[:, : image_size[0], : image_size[1]]
            output = sem_seg_postprocess(output, output.shape[-2:], height, width)
            processed_results = [{'sem_seg': output}]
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

        images = (image - self.pixel_mean) / self.pixel_std
        clip_images = (image - self.clip_pixel_mean) / self.clip_pixel_std
        clip_images = F.interpolate(clip_images, size=self.clip_resolution, mode='bilinear', align_corners=False, )
        
        self.layers = []
        clip_features = self.sem_seg_head.predictor.clip_model.encode_image(clip_images, dense=True)
        res3 = rearrange(clip_features[:, 1:, :], "B (H W) C -> B C H W", H=24)
        res4 = self.upsample1(rearrange(self.layers[0][1:, :, :], "(H W) B C -> B C H W", H=24))
        res5 = self.upsample2(rearrange(self.layers[1][1:, :, :], "(H W) B C -> B C H W", H=24))

        features = {'res5': res5, 'res4': res4, 'res3': res3,}
        outputs = self.sem_seg_head(clip_features, features)

        outputs = F.interpolate(outputs, size=kernel, mode="bilinear", align_corners=False)
        outputs = outputs.sigmoid()
        
        global_output = outputs[-1:]
        global_output = F.interpolate(global_output, size=out_res, mode='bilinear', align_corners=False,)
        outputs = outputs[:-1]
        outputs = fold(outputs.flatten(1).T) / fold(unfold(torch.ones([1] + out_res, device=self.device)))
        outputs = (outputs + global_output) / 2.

        image_size = batched_inputs[0].get("ori_size", out_res)
        image_size = tuple(int(x) for x in image_size)
        height = batched_inputs[0].get("height", image_size[0])
        width = batched_inputs[0].get("width", image_size[1])
        output = outputs[0][:, : image_size[0], : image_size[1]]
        output = sem_seg_postprocess(output, output.shape[-2:], height, width)
        return [{'sem_seg': output}]
