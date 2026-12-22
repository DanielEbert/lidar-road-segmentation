"""Validation after each epoch. Import only with LitePT on sys.path.

The same frames give the same numbers, on any number of GPUs, and the same as tools/evaluate.py:
same voxels (InferenceVoxels in the config), same point orders, same decision as segmenter.py.
"""

import json
import os

import numpy as np
import torch
import torch.distributed as dist

import utils.comm as comm
from engines.hooks.builder import HOOKS
from engines.hooks.default import HookBase

from .labels import AURA_CLASSES, NAMES, ROAD
from .metrics import RANGES, compute
from .segmenter import fixed_orders


class Counts:
    """Point counts, collected at full resolution (not per voxel)."""

    def __init__(self, device):
        bins, classes, n = len(RANGES) - 1, max(AURA_CLASSES) + 1, len(NAMES)
        self.confusion = torch.zeros(bins, n, n, dtype=torch.float64, device=device)  # range, target, pred
        self.per_class = torch.zeros(classes, n, dtype=torch.float64, device=device)  # AURA class, pred

    def add(self, pred, target, class_id, distance):
        n = len(NAMES)
        edges = torch.tensor(RANGES[1:-1], device=pred.device, dtype=distance.dtype)
        bins = torch.bucketize(distance, edges, right=True)
        ok = target >= 0
        self._count(self.confusion, (bins[ok] * n + target[ok]) * n + pred[ok])
        self._count(self.per_class, class_id[ok] * n + pred[ok])

    @staticmethod
    def _count(table, index):
        table += torch.bincount(index, minlength=table.numel()).reshape(table.shape)

    def reduce(self):
        if comm.get_world_size() > 1:
            for table in (self.confusion, self.per_class):
                dist.all_reduce(table)

    def metrics(self):
        return compute(self.confusion.cpu().numpy(), self.per_class.cpu().numpy())


@HOOKS.register_module()
class RoadFlatObjectEvaluator(HookBase):
    def after_epoch(self):
        if not self.trainer.cfg.evaluate:
            return
        trainer, log = self.trainer, self.trainer.logger.info
        trainer.model.eval()
        if comm.get_world_size() > 1:
            # Each GPU has its own batch norm statistics; the checkpoint stores those of the first.
            for buffer in trainer.model.buffers():
                dist.broadcast(buffer, 0)
        device = next(trainer.model.parameters()).device
        counts, loss = Counts(device), torch.zeros(2, dtype=torch.float64, device=device)  # sum, batches
        for batch in trainer.val_loader:
            batch = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            with torch.no_grad(), fixed_orders(trainer.model):
                output = trainer.model(batch)
            # Same rule as segmenter.decide with its default threshold.
            probability = output["seg_logits"].float().softmax(1)
            is_road = probability[:, ROAD] >= 0.5
            probability[:, ROAD] = -1
            pred = torch.where(is_road, ROAD, probability.argmax(1))[batch["inverse"]]
            counts.add(pred, batch["origin_segment"], batch["origin_class"], batch["origin_range"])
            loss += torch.stack([output["loss"].double(), loss.new_ones(())])
        counts.reduce()
        if comm.get_world_size() > 1:
            dist.all_reduce(loss)
        m = counts.metrics()
        epoch = trainer.epoch + 1
        log(f"Val epoch {epoch}: score {m['score']:.4f} | IoU road {m['road_iou']:.4f} flat {m['flat_iou']:.4f} "
            f"object {m['object_iou']:.4f} | people+bikes as road {m['vulnerable_as_road']:.2%}")
        for name, row in {"all": m, **m["by_range"]}.items():
            log(f"  {name:>9}: flat as road {row['flat_as_road']:7.2%}, objects as road {row['object_as_road']:7.2%}, "
                f"road blocked {row['road_blocked']:7.2%}")
        for name, row in sorted(m["wrong_by_class"].items(), key=lambda kv: -np.nan_to_num(kv[1]["wrong"])):
            log(f"  {name:>14}: {row['wrong']:7.2%} wrong of {row['points']} points")
        if trainer.writer is not None:
            trainer.writer.add_scalar("val/loss", float(loss[0] / loss[1]), epoch)
            for key, value in m.items():
                if isinstance(value, float):
                    trainer.writer.add_scalar(f"val/{key}", value, epoch)
        if comm.is_main_process():
            with open(os.path.join(trainer.cfg.save_path, "metrics.jsonl"), "a") as f:
                f.write(json.dumps({"epoch": epoch, **m}) + "\n")
        trainer.comm_info["current_metric_value"] = m["score"]
        trainer.comm_info["current_metric_name"] = "score"
