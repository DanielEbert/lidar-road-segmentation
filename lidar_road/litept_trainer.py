"""LitePT's trainer with our choice of frames. Import only with LitePT on sys.path."""

import os
from functools import partial

import utils.comm as comm
from datasets import build_dataset, collate_fn, point_collate_fn
from engines.defaults import worker_init_fn
from engines.train import TRAINERS, Trainer
from torch.utils.data import DataLoader

from .sampling import RotatingSampler


@TRAINERS.register_module()
class LidarRoadTrainer(Trainer):
    def build_train_loader(self):
        """As in LitePT, except for the sampler."""
        cfg, data = self.cfg, build_dataset(self.cfg.data.train)
        sampler = RotatingSampler(
            [os.path.dirname(folder) for folder in data.data_list],
            stride=data.frame_stride if data.rotate else 1,
            passes=data.loop,
            seed=cfg.seed,
            rank=comm.get_rank(),
            world_size=comm.get_world_size(),
        )
        self.logger.info(f"Training on {len(sampler) * sampler.world_size} of {len(data)} frames per epoch")
        return DataLoader(
            data,
            batch_size=cfg.batch_size_per_gpu,
            sampler=sampler,
            num_workers=cfg.num_worker_per_gpu,
            collate_fn=partial(point_collate_fn, mix_prob=cfg.mix_prob),
            pin_memory=True,
            worker_init_fn=partial(
                worker_init_fn, num_workers=cfg.num_worker_per_gpu, rank=comm.get_rank(), seed=cfg.seed
            ),
            drop_last=len(sampler) > cfg.batch_size_per_gpu,
            persistent_workers=True,
        )

    def build_val_loader(self):
        """Every frame exactly once. LitePT's sampler repeats some to give all GPUs equally many."""
        if not self.cfg.evaluate:
            return None
        data = build_dataset(self.cfg.data.val)
        return DataLoader(
            data,
            batch_size=self.cfg.batch_size_val_per_gpu,
            sampler=range(comm.get_rank(), len(data), comm.get_world_size()),
            num_workers=self.cfg.num_worker_per_gpu,
            collate_fn=collate_fn,
            pin_memory=True,
        )

    # The loader asks the sampler for frames before LitePT's before_epoch hooks run, so the
    # next epoch is set at the end of the last one.
    def before_train(self):
        super().before_train()  # loads the checkpoint, which sets start_epoch
        self.train_loader.sampler.set_epoch(self.start_epoch)

    def after_epoch(self):
        super().after_epoch()
        self.train_loader.sampler.set_epoch(self.epoch + 1)
