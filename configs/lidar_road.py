"""LitePT-S, road / flat / object, from scratch on FZI-AURA.

Based on LitePT's configs/waymo/semseg-litept-small-v1m1.py.
"""

_base_ = ["../third_party/LitePT/configs/_base_/default_runtime.py"]

# batch_size is the total over all GPUs. tools/train.py scales the learning rate with
# sqrt(batch_size / base_batch_size), so only batch_size needs changing.
batch_size = 4
base_batch_size = 12
scale_lr = True
num_worker = 8
enable_amp = True
clip_grad = 1.0
mix_prob = 0.0  # LitePT uses 0.8 outdoors; overlaying two scenes blurs ground height
enable_wandb = False
save_path = "exp/lidar_road"
train = dict(type="LidarRoadTrainer")  # lidar_road/litept_trainer.py

model = dict(
    type="DefaultSegmentorV2",
    num_classes=3,
    backbone_out_channels=72,
    backbone=dict(
        type="LitePT",
        in_channels=4,
        order=["z", "z-trans", "hilbert", "hilbert-trans"],
        stride=(2, 2, 2, 2),
        enc_depths=(2, 2, 2, 6, 2),
        enc_channels=(36, 72, 144, 252, 504),
        enc_num_head=(2, 4, 8, 14, 28),
        enc_patch_size=(1024, 1024, 1024, 1024, 1024),
        enc_conv=(True, True, True, False, False),
        enc_attn=(False, False, False, True, True),
        enc_rope_freq=(100.0, 100.0, 100.0, 100.0, 100.0),
        dec_depths=(0, 0, 0, 0),
        dec_channels=(72, 72, 144, 252),
        dec_num_head=(4, 4, 8, 14),
        dec_patch_size=(1024, 1024, 1024, 1024),
        dec_conv=(False, False, False, False),
        dec_attn=(False, False, False, False),
        dec_rope_freq=(100.0, 100.0, 100.0, 100.0),
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.3,
        shuffle_orders=True,
        pre_norm=True,
        enc_mode=False,
    ),
    criteria=[
        dict(type="CrossEntropyLoss", loss_weight=1.0, ignore_index=-1),
        dict(type="LovaszLoss", mode="multiclass", loss_weight=1.0, ignore_index=-1),
    ],
)

epoch = 30
eval_epoch = 30
optimizer = dict(type="AdamW", lr=0.002, weight_decay=0.005)
scheduler = dict(
    type="OneCycleLR",
    max_lr=[0.002, 0.0002],
    pct_start=0.04,
    anneal_strategy="cos",
    div_factor=10.0,
    final_div_factor=100.0,
)
param_dicts = [dict(keyword="block", lr=0.0002)]

dataset_type = "LidarRoadDataset"
data_root = "data/aura"
grid_size = 0.05

data = dict(
    num_classes=3,
    ignore_index=-1,
    names=["road", "flat", "object"],  # as in lidar_road/labels.py
    train=dict(
        type=dataset_type,
        split="train",
        data_root=data_root,
        frame_stride=4,  # a quarter of the keyframes per epoch; use 1 for the small pilot
        rotate=True,  # another quarter in the next epoch, so that all are used
        sensor_drop_prob=0.2,
        transform=[
            dict(type="RandomRotate", angle=[-1, 1], axis="z", center=[0, 0, 0], p=0.5),
            # Slopes and vehicle pitch/roll: +-3 degrees (the unit is pi).
            dict(type="RandomRotate", angle=[-1 / 60, 1 / 60], axis="x", center=[0, 0, 0], p=0.5),
            dict(type="RandomRotate", angle=[-1 / 60, 1 / 60], axis="y", center=[0, 0, 0], p=0.5),
            # Mounting height tolerance.
            dict(type="RandomShift", shift=((0, 0), (0, 0), (-0.1, 0.1))),
            dict(type="RandomScale", scale=[0.95, 1.05]),
            dict(type="RandomFlip", p=0.5),
            dict(type="RandomJitter", sigma=0.005, clip=0.02),
            dict(type="GridSample", grid_size=grid_size, hash_type="fnv", mode="train", return_grid_coord=True),
            dict(type="ToTensor"),
            dict(type="Update", keys_dict={"grid_size": grid_size}),
            dict(
                type="Collect",
                keys=("coord", "grid_coord", "segment", "grid_size"),
                feat_keys=("coord", "strength"),
            ),
        ],
        test_mode=False,
        ignore_index=-1,
    ),
    val=dict(
        type=dataset_type,
        split="val",
        data_root=data_root,
        frame_stride=5,
        transform=[
            dict(type="Copy", keys_dict={"segment": "origin_segment"}),
            dict(type="InferenceVoxels", grid_size=grid_size),
            dict(type="ToTensor"),
            dict(
                type="Collect",
                keys=(
                    "coord", "grid_coord", "segment", "inverse",
                    "origin_segment", "origin_class", "origin_range",
                ),
                feat_keys=("coord", "strength"),
            ),
        ],
        test_mode=False,
        ignore_index=-1,
    ),
)

# LitePT's PreciseEvaluator is left out: it runs dozens of passes per frame.
hooks = [
    dict(type="CheckpointLoader"),
    dict(type="ModelHook"),
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter"),
    dict(type="RoadFlatObjectEvaluator"),
    dict(type="CheckpointSaver", save_freq=5),
]
