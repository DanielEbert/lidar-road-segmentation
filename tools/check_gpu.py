"""Run a few real training steps on made-up points: tests the installation, speed and memory.

    python tools/check_gpu.py --batch 2
"""

import argparse
import time

import lidar_road.litept_path as paths  # noqa: F401  (must be first)
import torch
from models import build_model
from utils.config import Config

from lidar_road.preprocess import MAX_RANGE


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--batch", type=int, default=2, help="frames per GPU")
    p.add_argument("--points", type=int, default=200_000, help="points per frame before the voxel grid")
    p.add_argument("--steps", type=int, default=10)
    args = p.parse_args()
    print(f"torch {torch.__version__}, {torch.cuda.get_device_name()}")
    cfg = Config.fromfile(str(paths.ROOT / "configs" / "lidar_road.py"))
    model = build_model(cfg.model).cuda().train()
    print(f"parameters: {sum(x.numel() for x in model.parameters()) / 1e6:.1f} M")

    coords, grids, offsets, total = [], [], [], 0
    for _ in range(args.batch):
        distance = MAX_RANGE * torch.rand(args.points) ** 2
        angle = 2 * torch.pi * torch.rand(args.points)
        height = torch.where(torch.rand(args.points) < 0.4, torch.zeros(args.points), 5 * torch.rand(args.points))
        xyz = torch.stack([distance * angle.cos(), distance * angle.sin(), height], 1)
        grid = torch.floor(xyz / cfg.grid_size).long()
        grid = torch.unique(grid - grid.min(0).values, dim=0)
        total += len(grid)
        grids.append(grid)
        coords.append(grid * cfg.grid_size - torch.tensor([MAX_RANGE, MAX_RANGE, 0.0]))
        offsets.append(total)
    coord = torch.cat(coords).float().cuda()
    segment = torch.where(coord[:, 2] > 0.05, 2, (coord[:, 0] > 0).long())  # object, else flat or road
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda")
    torch.cuda.reset_peak_memory_stats()
    for step in range(args.steps):
        if step == 2:
            torch.cuda.synchronize()
            start = time.perf_counter()
        batch = dict(
            coord=coord, grid_coord=torch.cat(grids).cuda(), segment=segment,
            feat=torch.cat([coord, torch.rand(len(coord), 1).cuda()], 1),
            offset=torch.tensor(offsets).cuda(),
        )
        with torch.amp.autocast("cuda", dtype=torch.float16):
            loss = model(batch)["loss"]
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        print(f"step {step}: loss {loss.item():.4f}")
    torch.cuda.synchronize()
    if args.steps > 2:
        rate = args.batch * (args.steps - 2) / (time.perf_counter() - start)
        print(f"{rate:.1f} frames/s on this GPU (without data loading)")
    print(f"peak memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB for {total:,} voxels")


if __name__ == "__main__":
    main()
