"""Train with LitePT's trainer and our dataset, evaluator and config.

    python tools/train.py --config-file configs/lidar_road.py --num-gpus 1 \
        --options save_path=exp/pilot batch_size=2
"""

import lidar_road.litept_path  # noqa: F401  (must be first)

# Imported at module level so that they also register in multi-GPU child processes.
import lidar_road.litept_dataset  # noqa: F401
from engines.defaults import default_argument_parser, default_config_parser, default_setup
from engines.launch import launch
from engines.train import TRAINERS
import lidar_road.litept_evaluator  # noqa: F401
import lidar_road.litept_trainer  # noqa: F401


def scale_learning_rate(cfg):
    """Adapt the learning rates to the batch size. Square root, as is common for AdamW:
    linear scaling would leave a batch of 2 with a sixth of the rate, which may be too little."""
    if not cfg.scale_lr:
        return
    factor = (cfg.batch_size / cfg.base_batch_size) ** 0.5
    cfg.optimizer.lr *= factor
    cfg.scheduler.max_lr = [lr * factor for lr in cfg.scheduler.max_lr]
    for group in cfg.param_dicts:
        group["lr"] *= factor


def main_worker(cfg):
    cfg = default_setup(cfg)
    TRAINERS.build(dict(type=cfg.train.type, cfg=cfg)).train()


def main():
    args = default_argument_parser().parse_args()
    cfg = default_config_parser(args.config_file, args.options)
    scale_learning_rate(cfg)
    launch(
        main_worker,
        num_gpus_per_machine=args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=args.dist_url,
        cfg=(cfg,),
    )


if __name__ == "__main__":
    main()
