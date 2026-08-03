# 数据集目录说明

所有数据集的根目录默认都是：

```text
/data/LuxiLi/
```

## RGB-T 数据集

### 1. MFNet

```text
/data/LuxiLi/mfnet/
├── anno_json/
├── images/
├── processed/
│   ├── Label/        # 语义分割标签
│   ├── RGB/          # 对齐后的 RGB 图像
│   └── Thermal/      # 对齐后的热红外图像
├── visual/
├── black_list.txt
├── make_flip.py
├── README.txt
├── test.txt
├── test_day.txt
├── test_night.txt
├── train.txt
└── val.txt
```

训练和评估使用 `processed/` 下的数据。

### 2. FMB

```text
/data/LuxiLi/FMB/
├── train/
│   ├── color/
│   ├── Infrared/
│   ├── Label/
│   └── Visible/
└── test/
    ├── color/
    ├── Infrared/
    ├── Label/
    └── Visible/
```

### 3. Freiburg Thermal (FT)

```text
/data/LuxiLi/freiburg thermal/
└── test/
    ├── day/
    │   ├── ImagesIR/
    │   ├── ImagesRGB/
    │   ├── SegmentationClass/
    │   ├── SegmentationClassPNG/
    │   ├── SegmentationClassVisualization/
    │   └── class_names.txt
    └── night/
        ├── ImagesIR/
        ├── ImagesRGB/
        ├── SegmentationClass/
        ├── SegmentationClassPNG/
        ├── SegmentationClassVisualization/
        └── class_names.txt
```

### 4. MCubeS

```text
/data/LuxiLi/MCubeS/
├── GT/
├── list_folder/
│   ├── all.txt
│   ├── test.txt
│   ├── train.txt
│   └── val.txt
├── NIR_warped/
├── NIR_warped_mask/
├── polL_aolp_cos/
├── polL_aolp_sin/
├── polL_color/
├── polL_dolp/
├── SS/
└── SSGT4MS/
```

### 5. KP Dataset

```text
/data/LuxiLi/KP/
├── images/
├── labels/
├── test.txt
├── test_day.txt
├── test_night.txt
├── train.txt
├── train_day.txt
├── train_night.txt
├── val.txt
├── val_day.txt
└── val_night.txt
```

## RGB-D 数据集

### 1. NYU Depth V2

```text
/data/LuxiLi/nyu/
├── HHA/              # HHA 编码深度图
├── depth_metric/     # 离线生成的统一毫米深度缓存，当前 RGB-D 实验使用
├── Labels/           # 语义分割标签
├── RGB/              # 原始 RGB 图像
├── RGB_fixed/        # 几何校正并与深度对齐后的 RGB 图像
├── tools/
├── nyu_depth_v2_labeled.mat
├── splits.mat
├── train.txt
└── val.txt
```

RGB-D 实验使用 `RGB_fixed/` 和 `depth_metric/`。

### 2. ScanNet

本地以 HuggingFace Arrow 分片保存，评估时使用 `test/`：

```text
/data/LuxiLi/ScanNet/
├── test/
│   ├── data-00000-of-00003.arrow
│   ├── data-00001-of-00003.arrow
│   ├── data-00002-of-00003.arrow
│   ├── dataset_info.json
│   └── state.json
└── depth_metric/
    ├── manifest.jsonl
    └── test/
        ├── 00000000.png
        └── ...
```

### 3. SUNRGBD_seg

本地以 HuggingFace Arrow 分片保存，评估时读取 `test` 分片：

```text
/data/LuxiLi/SUNRGBD_seg/
├── wyrx__sunrgbd_seg/
│   └── default/
│       └── 0.0.0/
│           └── <hash>/
│               ├── dataset_info.json
│               ├── sunrgbd_seg-train-00000-of-00003.arrow
│               ├── sunrgbd_seg-train-00001-of-00003.arrow
│               ├── sunrgbd_seg-train-00002-of-00003.arrow
│               ├── sunrgbd_seg-test-00000-of-00003.arrow
│               ├── sunrgbd_seg-test-00001-of-00003.arrow
│               └── sunrgbd_seg-test-00002-of-00003.arrow
└── depth_metric/
    ├── manifest.jsonl
    ├── train/
    │   ├── 00000000.png
    │   └── ...
    └── test/
        ├── 00000000.png
        └── ...
```

### 4. Stanford-2D-3D-S

目录结构如下：

```text
/data/LuxiLi/Stanford-2D-3D-S/
├── area_5a/
│   ├── 3d/
│   ├── data/
│   │   ├── depth/
│   │   ├── depth_metric/        # 离线生成的统一毫米深度缓存
│   │   ├── id/                 # 处理后的类别 ID 标签
│   │   ├── id_color/
│   │   ├── normal/
│   │   ├── pose/
│   │   ├── rgb/
│   │   ├── semantic/
│   │   └── semantic_pretty/
│   ├── pano/
│   ├── raw/
│   └── LICENSE.pdf
├── area_5b/
│   ├── 3d/
│   ├── data/
│   │   ├── depth/
│   │   ├── depth_metric/
│   │   ├── id/
│   │   ├── id_color/
│   │   ├── normal/
│   │   ├── pose/
│   │   ├── rgb/
│   │   ├── semantic/
│   │   └── semantic_pretty/
│   ├── pano/
│   ├── raw/
│   └── LICENSE.pdf
└── assets/
    └── semantic_labels.json
```

RGB-D 评估读取 `area_5a` 和 `area_5b`，以 `data/id/` 作为语义标签，
以 `data/depth_metric/` 作为深度输入。批量评估脚本当前可以通过
`TEST.MAX_SAMPLES 500` 只评估前 500 张 Stanford 样本。

### 5. 已生成的统一深度缓存

四个 RGB-D 数据集的 `depth_metric` 已经全部生成，训练和评估直接读取现有
缓存，不需要再次运行 `prepare_metric_depth.py`。

#### 缓存目录与样本对应关系

| 数据集 | 输出位置 | 命名规则 |
| --- | --- | --- |
| NYU Depth V2 | `/data/LuxiLi/nyu/depth_metric/` | 保留 `RGB_fixed/` 下的相对路径和文件名 |
| ScanNet | `/data/LuxiLi/ScanNet/depth_metric/test/` | 按 Arrow 样本索引保存为 `00000000.png` 等 |
| SUNRGBD_seg | `/data/LuxiLi/SUNRGBD_seg/depth_metric/{train,test}/` | 按分片内合并后的样本索引保存为 `00000000.png` 等 |
| Stanford-2D-3D-S | `area_5a/area_5b/data/depth_metric/` | 保留对应 `data/depth/` 的相对路径和文件名 |

#### 读取时的在线编码

训练和评估代码不直接读取原始深度，而是读取上述 `depth_metric` 缓存。
数据集注册代码将缓存路径写入 `thermal_file_name`，并设置
`aux_is_metric_depth=True`。当 `INPUT.MODALITY=rgb_depth` 时，如果样本没有
这个标记，Dataset Mapper 会直接报错，不会退回到 HHA 或原始深度。

##### 1. 从磁盘读到的数据

每个 `depth_metric/*.png` 文件具有以下格式：

```text
文件：PNG
通道：单通道
磁盘位深：16 bit
NumPy dtype：uint16
数组形状：H × W
数值单位：毫米
数值 0：无效/缺失深度
数值 1～65535：1 mm～65.535 m
```

这里读到的是实际 metric depth，不是 RGB 伪彩色图，也不是 HHA。代码会先
执行 `squeeze`，并要求最终数组严格为二维 `H × W`；随后检查其高宽是否与
对应 RGB 图像一致。

##### 2. 毫米转米并生成有效掩码

读取后先转换为 `float32`，然后乘固定比例：

```text
depth_m = depth_uint16 × 0.001
```

所有数据集共享以下参数：

```text
物理有效范围：0.1 m ～ 30.0 m
固定编码范围：0.2 m ～ 10.0 m
```

有效掩码的计算为：

```text
valid = isfinite(depth_m) and 0.1 <= depth_m <= 30.0
```

因此缓存中的 `0` 一定是无效像素；小于 `0.1 m` 或大于 `30 m` 的值也会在
读取阶段标为无效。

##### 3. 固定三通道编码

先将有效深度用于编码的数值裁剪到固定区间：

```text
d = clip(depth_m, 0.2, 10.0)
```

随后生成三个通道：

```text
inverse = (1/d - 1/10.0) / (1/0.2 - 1/10.0)
log_depth = (log(d) - log(0.2)) / (log(10.0) - log(0.2))
valid_mask = valid
```

各通道的含义为：

1. `inverse`：近处接近 1，远处接近 0；
2. `log_depth`：近处接近 0，远处接近 1；
3. `valid_mask`：有效像素为 1，无效像素为 0。

超出 `0.2～10.0 m` 的有效深度只在编码计算时截断到边界；是否有效仍由
`0.1～30.0 m` 判断。无效像素的三个通道均设为 0。最后把 `[0,1]` 乘
`255`、四舍五入并转换为 `uint8`，得到形状为 `H × W × 3` 的数组：

```text
depth_encoded[..., 0] = inverse-depth
depth_encoded[..., 1] = log-depth
depth_encoded[..., 2] = valid mask（0 或 255）
```

整个过程使用固定的物理范围，不使用逐图 percentile 拉伸，因此训练数据集
和跨数据集验证使用完全一致的深度表示。

##### 4. 与 RGB 同步的数据增强

RGB 图像先生成随机 resize、crop、flip 等几何变换，然后把同一组变换应用到
三通道深度表示，以保持像素对齐：

- inverse-depth 和 log-depth 作为连续通道，使用图像变换的插值方式；
- valid mask 单独使用语义标签变换，即 nearest-neighbor，避免产生介于
  0 和 255 之间的伪有效值；
- 当前 RGB-D 配置保持 `INPUT.COLOR_AUG_SSD=False`。如果手动开启该选项，
  共享的图像 transform 也会作用于深度连续通道，因此 RGB-D 实验不应开启；
- 变换后从 `H × W × 3` 转置为 PyTorch 的 `3 × H × W`；
- 按 `INPUT.SIZE_DIVISIBILITY` 补齐尺寸时，深度 padding 固定填 0。

处理后的深度张量以 `dataset_dict["thermal"]` 传给模型。这里沿用
`thermal` 这个历史字段名，但在 `rgb_depth` 模式下内容实际是上述深度编码。

##### 5. 进入深度编码器前

模型把深度张量转换为 `float32`，并使用与 RGB CLIP 输入相同的逐通道
mean/std 做归一化：

```text
depth_clip = (depth_encoded - CLIP_PIXEL_MEAN) / CLIP_PIXEL_STD
```

当前参数为：

```text
CLIP_PIXEL_MEAN = [122.7709383, 116.7460125, 104.09373615]
CLIP_PIXEL_STD  = [68.5005327, 66.6321579, 70.3231630]
```

因此，编码阶段值为 0 的无效像素在 CLIP 归一化后会变成一个固定的负值向量，
深度编码器通过该固定模式识别无效区域。它不同于 modality dropout：dropout
是在归一化之后将整个模态置为数值 0。

之后用 bilinear 插值调整为 CLIP 输入分辨率：`ViT-B/16` 使用
`384 × 384`，当前 `configs/rgbt/fmb.yaml` 继承的 `ViT-L/14@336px`
使用 `336 × 336`。最终送入独立的深度 CLIP 视觉编码器，再按照配置选择
last 或 multiscale 特征融合。

如果训练时启用了 modality dropout，丢弃动作发生在上述 CLIP 归一化之后：
被选中丢弃的整个 RGB 或深度张量会乘 0；评估阶段不会执行 dropout。

## RGB-SAR

### EarthMiss

目录：/data/LuxiLi/EarthMiss

数据集组织结构：

```text
EarthMiss/
├── America-Eugene/
│   ├── images/
│   │   ├── RGB/
│   │   │   ├── <sample_id>.tif
│   │   │   ├── <sample_id>.tif
│   │   │   └── ...
│   │   └── SAR/
│   │       ├── <sample_id>_SAR.tif
│   │       ├── <sample_id>_SAR.tif
│   │       └── ...
│   └── masks/
│       ├── <sample_id>_mask.tif
│       ├── <sample_id>_mask.tif
│       └── ...
│
├── America-Louisville/
│   ├── images/
│   │   ├── RGB/
│   │   └── SAR/
│   └── masks/
│
├── French-Paris/
│   ├── images/
│   │   ├── RGB/
│   │   └── SAR/
│   └── masks/
│
├── ...
│
└── Peru-Callao/
    ├── images/
    │   ├── RGB/
    │   └── SAR/
    └── masks/
    
    
```

```text
train_cities = [
    "America-Eugene",
    "America-Louisville",
    "French-Paris",
    "Morocco-Casablanca",
    "Nanjing",
    "Netherlands-Rotterdam",
    "Singapore",
]

val_cities = [
    "Australia-PortHedland",
    "America-Pake",
    "Russian-Engels",
]
test_cities = [
    "America-NewYork",
    "Japan-Hakodate",
    "Peru-Callao",
]
```

palette:

```text
EARTHMISS_CLASSES = (
    "background",
    "building",
    "road",
    "water",
    "barren",
    "forest",
    "agriculture",
    "playground",
)

# 索引对应训练ID 0–7
EARTHMISS_PALETTE = [
    [255, 255, 255],  # 0 background
    [255,   0,   0],  # 1 building
    [255, 255,   0],  # 2 road
    [  0,   0, 255],  # 3 water
    [159, 129, 183],  # 4 barren
    [  0, 255,   0],  # 5 forest
    [255, 195, 128],  # 6 agriculture
    [165,   0, 165],  # 7 playground
]

IGNORE_INDEX = -1

```

mask是单通道类别索引图。
官方加载器直接读取mask中的整数值并减1，不是通过RGB颜色反向解析类别；调色板主要用于结果可视化


### PIE_RGBSAR

位置:/data/LuxiLi/MMOVSeg/Dataset/PIE_RGBSAR

数据集结构为：

```text
PIE_RGBSAR/
├── train/
│   ├── D2masks6/
│   ├── rgb/         
│   ├── rgb_clouds/
│   └── sar/
└── val/
    ├── D2masks6/
    ├── rgb/
    ├── rgb_clouds/
    └── sar/
```
验证时分别验证rgb+sar和rgb_clouds+sar的结果

| Raw ID | Train class / RGB              | Validation class / RGB |
| --- |--------------------------------| --- |
| 1 | background / `[128, 128, 128]` | background / `[128, 128, 128]` |
| 2 | city / `[235, 51, 36]`         | city / `[235, 51, 36]` |
| 3 | forest / `[56, 168, 0]`        | road / `[255, 253, 85]` |
| 4 | farmland / `[168, 112, 0]`     | water / `[66, 236, 245]` |
| 5 | —                              | forest / `[56, 168, 0]` |
| 6 | —                              | farmland / `[168, 112, 0]` |


### DDSK

```text
DDSK/
├── train/
│   ├── D2masks3class/
│   ├── rgb_clouds/
│   └── sar/
└── val/
    ├── D2masks/
    ├── rgb_clouds/
    └── sar/
```

palette:

| Raw ID | Train class / RGB | Validation class / RGB |
| --- | --- | --- |
| 1 | city / `[255, 0, 0]` | city / `[255, 0, 0]` |
| 2 | forest / `[255, 255, 0]` | road / `[0, 0, 255]` |
| 3 | farmland / `[0, 255, 0]` | forest / `[255, 255, 0]` |
| 4 | — | water / `[255, 0, 255]` |
| 5 | — | farmland / `[0, 255, 0]` |

### DDCH

```text
DDCH/
└── val/
    ├── D2masks/
    ├── rgb_clouds/
    └── sar/
```

palette


| Raw ID | Class | RGB |
| --- | --- | --- |
| 1 | city | `[255, 0, 0]` |
| 2 | road | `[0, 0, 255]` |
| 3 | farmland | `[0, 255, 0]` |
| 4 | forest | `[255, 255, 0]` |
| 5 | water | `[255, 0, 255]` |


### OEM

```text
OEM/
├── train/
│   ├── D2masks5class/
│   ├── rgb_cloud/
│   ├── rgb_cloud_thin/
│   └── sar/
└── val/
    ├── D2masks/
    ├── rgb_cloud/
    ├── rgb_cloud_thin/
    └── sar/
```

验证时分别验证rgb_cloud+sar和rgb_cloud_thin+sar

palette:

| Raw ID | Train class / RGB | Validation class / RGB |
| --- | --- | --- |
| 1 | Bareland / `[128, 0, 0]` | Bareland / `[128, 0, 0]` |
| 2 | Rangeland / `[0, 255, 36]` | Rangeland / `[0, 255, 36]` |
| 3 | Developed space / `[148, 148, 148]` | Developed space / `[148, 148, 148]` |
| 4 | Tree / `[34, 97, 38]` | Road / `[255, 255, 255]` |
| 5 | Agriculture Land / `[75, 181, 73]` | Tree / `[34, 97, 38]` |
| 6 | — | Water / `[0, 69, 255]` |
| 7 | — | Agriculture Land / `[75, 181, 73]` |
| 8 | — | Building / `[222, 31, 7]` |
