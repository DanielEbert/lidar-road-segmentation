"""Sanity check: memorise 20 frames. All three IoUs must get close to 1."""

_base_ = ["./lidar_road.py"]

save_path = "exp/overfit"
epoch = 500  # 10 rounds of 50 passes over the 20 frames
eval_epoch = 10
scale_lr = False  # full learning rate, so that slow learning does not look like a broken setup
model = dict(backbone=dict(drop_path=0.0))
grid_size = 0.05

data = dict(
    train=dict(
        limit=20,
        frame_stride=1,
        sensor_drop_prob=0.0,
        transform=[
            dict(type="GridSample", grid_size=grid_size, hash_type="fnv", mode="train", return_grid_coord=True),
            dict(type="ToTensor"),
            dict(type="Update", keys_dict={"grid_size": grid_size}),
            dict(
                type="Collect",
                keys=("coord", "grid_coord", "segment", "grid_size"),
                feat_keys=("coord", "strength"),
            ),
        ],
    ),
    val=dict(split="train", limit=20, frame_stride=1),
)
