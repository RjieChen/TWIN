# TWIN

TWIN (Transfer with Inherited and Native paths) adapts pretrained point cloud representations for 3D object detection with a different LiDAR sensor. It aligns and fuses multiscale bird’s-eye-view (BEV) features from a source-initialized CNN and an independently initialized DSVT encoder. Both paths are trained jointly on labeled scans from the target LiDAR.

- **TWIN-G** uses a spatial gate to adjust the contribution of inherited features at each BEV location.
- **TWIN-S** uses static fusion to combine features from the two paths.

The implementation builds on OpenPCDet. The repository includes model configurations, frame splits, and data preparation scripts for TJSens and CMD-M1.

## Installation

Use Linux with a CUDA-capable NVIDIA GPU. Install a CUDA-enabled PyTorch build, a compatible CUDA toolkit with `nvcc`, a C++ compiler, and the appropriate [spconv package](https://github.com/traveller59/spconv) for your system. The development environment used Python 3.8.20, PyTorch 1.13.0 with CUDA 11.7, and spconv 2.3.6.

After installing PyTorch and spconv, run the following commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

The editable install builds the custom C++ and CUDA operators declared in `setup.py`. Use a CUDA toolkit and compiler compatible with the installed PyTorch build.

## Pretrained weights

For ONCE or KITTI initialization, download the corresponding checkpoint from the upstream project and save it under `pretrained_models/` with the filename below. Random initialization uses a null checkpoint in the model YAML.

| Filename | CNN initialization | Upstream source |
| --- | --- | --- |
| `once_1M_ckpt.pth` | ONCE | [3DTrans AD-PT ONCE PS-1M](https://github.com/PJLab-ADG/3DTrans/blob/master/docs/GETTING_STARTED_PRETRAIN.md#ad-pt-pre-trained-checkpoints) |
| `second_7862.pth` | KITTI SECOND | [OpenPCDet KITTI SECOND model zoo](https://github.com/open-mmlab/OpenPCDet#kitti-3d-object-detection-baselines) |

Checkpoint checksums are available in [SHA256SUMS](pretrained_models/SHA256SUMS).

## Data preparation

TJSens is the three-class LiDAR detection evaluation set used in this study. It draws on recordings collected for the [Cognitive-Drive project](https://github.com/RjieChen/Cognitive-Drive). This repository provides the frame splits and data preparation scripts used in the TWIN experiments.

For each dataset, the validation split stays fixed across training fractions. Use the included frame lists with the downloaded dataset files to prepare the training metadata (info files) and ground-truth (GT) databases.

| Dataset | Full training set | 20% training subset | 50% training subset | Validation set |
| --- | ---: | ---: | ---: | ---: |
| TJSens | 5,813 | 1,174 | 2,913 | 1,321 |
| CMD-M1 | 6,000 | 1,200 | 3,000 | 2,000 |

Counts are in frames. Run the preparation commands below from the repository root after installation.

### TJSens

Place the dataset under `data/tjsens/` alongside the included split lists.

```text
data/tjsens/
├── ImageSets/
│   ├── train.txt
│   ├── val.txt
│   ├── test.txt
│   ├── tjsens_train_temporal_20_offset0.txt
│   └── tjsens_train_temporal_50_offset0.txt
└── training/
    ├── velodyne/
    ├── label_2/
    ├── calib/
    └── image_2/
```

Use `.jpg` or `.jpeg` images under `image_2/`. For training and validation, use the included empty `ImageSets/test.txt`.

Generate the full training and validation infos and the full training GT database.

```bash
python -m pcdet.datasets.tjsens.tjsens_dataset create_tjsens_infos tools/cfgs/dataset_configs/tjsens_dataset.yaml
```

The main outputs are `tjsens_infos_train.pkl`, `tjsens_infos_val.pkl`, `tjsens_dbinfos_train.pkl`, and `gt_database/` under `data/tjsens/`. If the dataset is stored elsewhere, link it to `data/tjsens/` before running the command.

For a limited-label experiment, build the GT database for the desired subset with its included frame list.

```bash
# 20% training subset
python tools/process_dataset/create_tjsens_temporal_split.py --root data/tjsens --period 5 --frame-list data/tjsens/ImageSets/tjsens_train_temporal_20_offset0.txt --create-db

# 50% training subset
python tools/process_dataset/create_tjsens_temporal_split.py --root data/tjsens --period 2 --frame-list data/tjsens/ImageSets/tjsens_train_temporal_50_offset0.txt --create-db
```

The model configurations use the selected frame list and its matching `tjsens_dbinfos_train_temporal_<percentage>_offset0.pkl` for training.

### CMD-M1

Place the RoboSense point clouds and label JSON files under `data/CMD/`, alongside the included `ImageSets/` sequence lists. The preparation script reads point clouds from `seq<id>/robosense/` and labels from `label/seq<id>/`.

Place the ONCE checkpoint in `pretrained_models/` or pass its path with `--once-ckpt` in the first command. Prepare the 20% training subset and validation data first. For the full training set, run the second command afterward.

```bash
python tools/process_dataset/prepare_cmd_m1.py --root data/CMD --split 20
python tools/process_dataset/prepare_cmd_m1.py --root data/CMD --split 100
```

The outputs go to `cmd_m1_20/` and `cmd_m1_100/` under the data root.

## Model configurations

Choose a YAML by dataset, training fraction, fusion method, CNN initialization, and DSVT width. The `gate/` and `static/` directories contain TWIN-G and TWIN-S configurations, respectively.

| Dataset | Training fraction | Fusion | CNN initialization | DSVT width |
| --- | --- | --- | --- | --- |
| CMD-M1 | 20%, 100% | Gate / Static | ONCE / Random | W96 / W192 |
| TJSens | 20%, 50%, 100% | Gate / Static | ONCE / Random / KITTI | W96 / W192 |

Browse the [CMD-M1 configurations](tools/cfgs/cmd_m1_models/), [TJSens configurations](tools/cfgs/tjsens_models/twin_models/), and [configuration index](tools/cfgs/README.md).

## Training and evaluation

Run training and evaluation from `tools/`. Data roots and source checkpoint paths in the model YAML are relative to this directory. If your files are elsewhere, set `DATA_CONFIG.DATA_PATH` and, for pretrained CNN initialization, `MODEL.CNN_BRANCH.PRETRAINED_CKPT` in the selected YAML.

### Train

All configurations use the same `train.py` entry point. From the repository root, run `cd tools` and choose a configuration.

```bash
# CMD-M1: 20% data, TWIN-G, ONCE initialization, W96
python train.py --cfg_file cfgs/cmd_m1_models/split_20/gate/twin_g_once_w96_20.yaml --extra_tag cmd_gate

# TJSens: 50% data, TWIN-G, ONCE initialization, W96
python train.py --cfg_file cfgs/tjsens_models/twin_models/split_50/gate/twin_g_once_w96_50.yaml --random_seed 666 --extra_tag tjsens_gate

# TJSens: 50% data, TWIN-S, random initialization, W192
python train.py --cfg_file cfgs/tjsens_models/twin_models/split_50/static/twin_static_random_w192_50.yaml --batch_size 2 --epochs 80 --workers 4 --random_seed 777 --extra_tag tjsens_static
```

The final example sets the batch size, epoch count, data loader workers, and random seed explicitly. Checkpoints are saved under `output/<config-directory>/<config-name>/<extra-tag>/ckpt/` at the repository root. Run `python train.py --help` for more options.

### Evaluate

Use the same YAML as the training run and replace `/path/to/checkpoint.pth` with the trained checkpoint.

```bash
python test.py --cfg_file cfgs/tjsens_models/twin_models/split_50/gate/twin_g_once_w96_50.yaml --ckpt /path/to/checkpoint.pth --batch_size 2 --extra_tag tjsens_gate
```

Run `python test.py --help` for more options.

## Repository layout

| Path | Contents |
| --- | --- |
| [`pcdet/`](pcdet/) | Model, dataset, evaluation, and CUDA operator code |
| Model implementation | [Dual-branch detector](pcdet/models/detectors/cnn_trans_fusion_detector.py), [branch construction](pcdet/models/branches/configurable_bev_branch.py), [gated fusion](pcdet/models/dual/fusion/bev_multiscale_explicit_cnn_gate_fusion.py), [static fusion](pcdet/models/dual/fusion/bev_multiscale_fusion.py) |
| [`tools/cfgs/`](tools/cfgs/) | Model and dataset configurations |
| [`tools/process_dataset/`](tools/process_dataset/) | Data preparation scripts |
| [`data/`](data/) | Dataset split lists |
| [`pretrained_models/`](pretrained_models/) | Source checkpoint checksum manifest |

## License and acknowledgments

The code is distributed under the [Apache License 2.0](LICENSE). Datasets and pretrained weights are subject to their upstream terms.

This implementation builds on [OpenPCDet](https://github.com/open-mmlab/OpenPCDet) and [DSVT](https://github.com/Haiyang-W/DSVT). We thank the AD-PT authors for releasing the ONCE PS-1M checkpoint used to initialize the CNN branch. [AD-PT pretrained checkpoints](https://github.com/PJLab-ADG/3DTrans/blob/master/docs/GETTING_STARTED_PRETRAIN.md#ad-pt-pre-trained-checkpoints)
