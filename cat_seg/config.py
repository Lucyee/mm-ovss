# -*- coding: utf-8 -*-
# Copyright (c) Facebook, Inc. and its affiliates.
from detectron2.config import CfgNode as CN


def add_cat_seg_config(cfg):
    """
    Add config for MASK_FORMER.
    """
    # data config
    # select the dataset mapper
    cfg.INPUT.DATASET_MAPPER_NAME = "mask_former_semantic"
    cfg.INPUT.MODALITY = "rgb"

    cfg.DATASETS.VAL_ALL = ("coco_2017_val_all_stuff_sem_seg",)
    cfg.DATASETS.QWEN_POLICY_ROOT = ""

    # Color augmentation
    cfg.INPUT.COLOR_AUG_SSD = False
    # We retry random cropping until no single category in semantic segmentation GT occupies more
    # than `SINGLE_CATEGORY_MAX_AREA` part of the crop.
    cfg.INPUT.CROP.SINGLE_CATEGORY_MAX_AREA = 1.0
    # Pad image and segmentation GT in dataset mapper.
    cfg.INPUT.SIZE_DIVISIBILITY = -1

    # solver config
    # weight decay on embedding
    cfg.SOLVER.WEIGHT_DECAY_EMBED = 0.0
    # optimizer
    cfg.SOLVER.OPTIMIZER = "ADAMW"
    cfg.SOLVER.BACKBONE_MULTIPLIER = 0.1

    # mask_former model config
    cfg.MODEL.MASK_FORMER = CN()

    # Sometimes `backbone.size_divisibility` is set to 0 for some backbone (e.g. ResNet)
    # you can use this config to override
    cfg.MODEL.MASK_FORMER.SIZE_DIVISIBILITY = 32

    # swin transformer backbone
    cfg.MODEL.SWIN = CN()
    cfg.MODEL.SWIN.PRETRAIN_IMG_SIZE = 224
    cfg.MODEL.SWIN.PATCH_SIZE = 4
    cfg.MODEL.SWIN.EMBED_DIM = 96
    cfg.MODEL.SWIN.DEPTHS = [2, 2, 6, 2]
    cfg.MODEL.SWIN.NUM_HEADS = [3, 6, 12, 24]
    cfg.MODEL.SWIN.WINDOW_SIZE = 7
    cfg.MODEL.SWIN.MLP_RATIO = 4.0
    cfg.MODEL.SWIN.QKV_BIAS = True
    cfg.MODEL.SWIN.QK_SCALE = None
    cfg.MODEL.SWIN.DROP_RATE = 0.0
    cfg.MODEL.SWIN.ATTN_DROP_RATE = 0.0
    cfg.MODEL.SWIN.DROP_PATH_RATE = 0.3
    cfg.MODEL.SWIN.APE = False
    cfg.MODEL.SWIN.PATCH_NORM = True
    cfg.MODEL.SWIN.OUT_FEATURES = ["res2", "res3", "res4", "res5"]

    # zero shot config
    cfg.MODEL.SEM_SEG_HEAD.TRAIN_CLASS_JSON = "datasets/ADE20K_2021_17_01/ADE20K_847.json"
    cfg.MODEL.SEM_SEG_HEAD.TEST_CLASS_JSON = "datasets/ADE20K_2021_17_01/ADE20K_847.json"
    cfg.MODEL.SEM_SEG_HEAD.TRAIN_CLASS_INDEXES = "datasets/coco/coco_stuff/split/seen_indexes.json"
    cfg.MODEL.SEM_SEG_HEAD.TEST_CLASS_INDEXES = "datasets/coco/coco_stuff/split/unseen_indexes.json"

    cfg.MODEL.SEM_SEG_HEAD.CLIP_PRETRAINED = "ViT-B/16"

    cfg.MODEL.PROMPT_ENSEMBLE = False
    cfg.MODEL.PROMPT_ENSEMBLE_TYPE = "single"

    cfg.MODEL.CLIP_PIXEL_MEAN = [122.7709383, 116.7460125, 104.09373615]
    cfg.MODEL.CLIP_PIXEL_STD = [68.5005327, 66.6321579, 70.3231630]
    # three styles for clip classification, crop, mask, cropmask

    cfg.MODEL.SEM_SEG_HEAD.TEXT_GUIDANCE_DIM = 512
    cfg.MODEL.SEM_SEG_HEAD.TEXT_GUIDANCE_PROJ_DIM = 128
    cfg.MODEL.SEM_SEG_HEAD.APPEARANCE_GUIDANCE_DIM = 512
    cfg.MODEL.SEM_SEG_HEAD.APPEARANCE_GUIDANCE_PROJ_DIM = 128

    cfg.MODEL.SEM_SEG_HEAD.DECODER_DIMS = [64, 32]
    cfg.MODEL.SEM_SEG_HEAD.DECODER_GUIDANCE_DIMS = [256, 128]
    cfg.MODEL.SEM_SEG_HEAD.DECODER_GUIDANCE_PROJ_DIMS = [32, 16]

    cfg.MODEL.SEM_SEG_HEAD.NUM_LAYERS = 4
    cfg.MODEL.SEM_SEG_HEAD.NUM_HEADS = 4
    cfg.MODEL.SEM_SEG_HEAD.HIDDEN_DIMS = 128
    cfg.MODEL.SEM_SEG_HEAD.POOLING_SIZES = [6, 6]
    cfg.MODEL.SEM_SEG_HEAD.FEATURE_RESOLUTION = [24, 24]
    cfg.MODEL.SEM_SEG_HEAD.WINDOW_SIZES = 12
    cfg.MODEL.SEM_SEG_HEAD.ATTENTION_TYPE = "linear"

    cfg.MODEL.SEM_SEG_HEAD.PROMPT_DEPTH = 0
    cfg.MODEL.SEM_SEG_HEAD.PROMPT_LENGTH = 0
    cfg.SOLVER.CLIP_MULTIPLIER = 0.01

    cfg.MODEL.SEM_SEG_HEAD.CLIP_FINETUNE = "attention"
    cfg.MODEL.TBF_ENABLED = False
    cfg.MODEL.X_MODALITY = "thermal"
    cfg.MODEL.X_ADAPTER_DIM = 128
    cfg.MODEL.X_STEM_ENABLED = True
    cfg.MODEL.X_STEM_DIM = 32
    cfg.MODEL.X_STEM_RESIDUAL_SCALE = 0.1
    cfg.MODEL.X_CLIP_PIXEL_MEAN = [127.5, 127.5, 127.5]
    cfg.MODEL.X_CLIP_PIXEL_STD = [50.0, 50.0, 50.0]
    cfg.MODEL.THINK_HIDDEN_DIM = 128
    cfg.MODEL.FUSION_ZERO_INIT = True
    cfg.MODEL.FUSION_RESIDUAL_SCALE = 0.75
    cfg.MODEL.FUSION_GAMMA_MAX = 1.0
    cfg.MODEL.FREEZE_RGB_LINE = False
    cfg.MODEL.FREEZE_THINK_HEADS = False

    cfg.LOSS = CN()
    cfg.LOSS.LAMBDA_REL = 1.0
    cfg.LOSS.LAMBDA_UTIL = 1.0
    cfg.LOSS.LAMBDA_CF_MAX = 0.5
    cfg.LOSS.CF_WARMUP_EPOCHS = 5
    cfg.LOSS.CF_WARMUP_ITERS = 0
    cfg.LOSS.CF_TEMPERATURE = 0.5
    cfg.LOSS.CF_CONF_THRESHOLD = 0.0
    cfg.LOSS.CF_CONF_POWER = 1.0
    cfg.LOSS.LAMBDA_GATE_SPARSITY = 0.0
    cfg.LOSS.LAMBDA_RGB_PRESERVE = 0.0
    cfg.LOSS.RGB_PRESERVE_UTILITY_THRESHOLD = 0.2

    cfg.TEST.SLIDING_WINDOW = False
    cfg.TEST.MAX_SAMPLES = 0
    cfg.TEST.VIS_SAMPLES = 0
    cfg.TEST.VIS_DIR = ""
    cfg.TEST.GATE_STATS = False
    cfg.TEST.GATE_STATS_DIR = ""
    cfg.TEST.BEST_CHECKPOINTER = True
    cfg.TEST.BEST_METRIC = "sem_seg/mIoU"
    cfg.TEST.BEST_MODE = "max"
    cfg.TEST.EVAL_BEST_MODEL = True
    cfg.TEST.BEST_INFERENCE_DIR = "inference_best"
