# lidar-road-segmentation

![3D viewer: a labelled LiDAR frame next to its camera photos](docs/viewer.jpg)

*The 3D viewer from step 3, showing training labels, not model output. The screenshot is
from an earlier version with two classes (ground, obstacle); the viewer now shows road,
flat and object. Data and photos: FZI-AURA, CC BY-SA 4.0.*

Labels every LiDAR point as **road**, **flat** (but not road) or **object**. It trains
[LitePT-S](https://github.com/prs-eth/LitePT) from scratch on
[FZI-AURA](https://huggingface.co/datasets/fzi-forschungszentrum-informatik/FZI-AURA).
The label depends only on the AURA class of each point.

Output: a label and three probabilities per point. Clustering, height checks and hulls
happen elsewhere.

**Status:** the data conversion was run on real AURA keyframes, and the geometry code has
tests. The full `prepare` command has not been run to the end. Everything that needs a GPU
(setup script, training, validation, inference) has **not been run yet**. Do steps 1 to 5
in order; each one checks the next.

| Class | AURA labels | Meant for |
|---|---|---|
| 0 road | road | drivable |
| 1 flat | rail track, parking, sidewalk, terrain, AURA's own class "ground" (28) | not road |
| 2 object | everything else: vehicles, people, poles, walls, plants, ... | not road |
| ignored | unlabeled, noise, ego | not used in training |

**What matters is road or not road**, above all near the ground, where height alone cannot
tell a flush sidewalk from the road. Flat and object can be clustered together and split by
height afterwards. The model keeps them apart only because that costs nothing and shows
where its errors are.

Rail tracks are flat, not road: in the frames we checked, they mostly have their own bed
beside the road. Tram tracks set into the road surface are not road either if AURA labels
them as rail track; look for this in step 3 if you drive in such streets.

AURA has no curb class. A curb normally belongs to the area behind it, so it is flat. The
edge between road and flat is less exact than the outline of objects: often there is no
step at all, and AURA's own labels vary there.

## 1. Set up the server

You need:

- Linux and an NVIDIA GPU of the RTX 30xx, RTX 40xx, A100 or H100 generation, ideally
  with 24 GB or more. Older cards lack FlashAttention support; RTX 50xx is too new for
  the pinned PyTorch.
- `g++` (version 13 or older) and conda
- Disk: about 190 GB for the full converted dataset, plus about 40 GB of working space

```bash
# from your Mac (or push it to your own git server and clone it)
rsync -av --exclude .venv --exclude data --exclude exp --exclude third_party \
    ~/P/lidar-road-segmentation/ USER@SERVER:lidar-road-segmentation/

# on the server
cd lidar-road-segmentation
conda create -n aura python=3.10 -y
conda activate aura
conda install -c nvidia/label/cuda-12.4.1 cuda-toolkit -y
bash scripts/setup_server.sh
```

The script downloads LitePT at a fixed commit into `third_party/`, installs pinned
packages, compiles two CUDA modules for your GPU, and ends with a few training steps
on made-up points. It is finished when it prints `Setup complete.`

Then run the tests, and see which batch size fits:

```bash
python -m pytest -q
python tools/check_gpu.py --batch 2      # try 3, 4, ... until memory runs out
```

Note the **frames/s** and **peak memory**. Leave about 25% of the memory free, because
real frames vary in size.

## 2. Convert a pilot dataset

Open the dataset page, accept the terms, then log in and look at the selection:

```bash
hf auth login
python -m lidar_road.prepare --out data/aura --work /scratch/aura \
    --train-blocks 8 --val-blocks 3 --dry-run
```

This selects about 69 GB, spread over the recording days. Remove `--dry-run` to
start. Blocks are downloaded, converted and deleted one at a time, so `--work` never
holds more than one. If it stops, run the same command again; finished blocks are kept.
Frames without a usable vehicle pose or with impossible point times are skipped. They are
printed and listed in the scene's `index.json`; there should be very few.

For each keyframe the converter

1. loads the raw clouds of the four roof-corner LiDARs (front/rear, left/right),
2. moves them into the vehicle frame and removes points on the car itself,
3. compensates the vehicle's motion,
4. removes points beyond 75 m or without a time stamp.

**The model only sees points up to 30 m** from the rear axle, in training, validation and
use. The files keep everything up to 75 m, so you can change `MAX_RANGE` in
`lidar_road/preprocess.py` and train again without a new conversion.

## 3. Look at the labels before training

```bash
python -m lidar_road.report --root data/aura
python -m lidar_road.view3d --root data/aura --cameras --out review/viewer
```

The report shows how common each class is, up to 75 m. The second command builds a 3D viewer with 30
frames and their camera photos. Use `--count` for more, or `--frame SCENE/TIME` for exact
ones. Copy `review/viewer` to your own computer and open `index.html`; it needs no server.

Check that the road is grey, flat areas beside it are blue, and objects are red. To
change which class counts as what, edit `ROAD_IDS`, `FLAT_IDS` or `IGNORE_IDS` in
`lidar_road/labels.py`. The data does not need to be converted again, but a trained
model must be trained again.

## 4. Overfit 20 frames

```bash
python tools/train.py --config-file configs/overfit.py --num-gpus 1 --options batch_size=2
```

All three IoUs must rise well above 0.95. If they do not, something is wrong
with the data or the installation, and a long run would be wasted.

## 5. Pilot training

```bash
python tools/train.py --config-file configs/lidar_road.py --num-gpus 1 \
    --options save_path=exp/pilot batch_size=2 data.train.frame_stride=1
```

- `batch_size` is the **total over all GPUs** and must be divisible by their number.
  The learning rate is scaled automatically, with the square root of the batch size.
- `num_worker` is also a total. Raise it if the GPU waits for data.
- Watch it with `tensorboard --logdir exp`. Nothing is uploaded; Weights & Biases is off.

Validation uses every fifth keyframe of each scene. It treats the points exactly as
`Segmenter` does in use, so the same model always gets the same numbers.

After every epoch, validation prints and saves to `exp/<name>/metrics.jsonl`:

| Number | Meaning | Good |
|---|---|---|
| flat as road | flat points called road; includes most curbs | low |
| people+bikes as road | their points called road | low |
| objects as road | the same for all objects | low |
| road blocked | road points called flat or object; obstacles where nothing is | low |
| IoU road | overall quality of road or not road | high |
| score | picks `model_best.pth`: average of IoU road, (1 - flat as road) and (1 - people+bikes as road) | high |

Do not judge by IoU alone. People and bikes are so few points that it barely moves when
they are missed. IoU flat and object are printed too, but mixing up those two is harmless.
The log also lists the errors by distance and by AURA class.

Go on if the "as road" rates keep falling while "road blocked" stays low.

## 6. Full training

```bash
python -m lidar_road.prepare --out data/aura --work /scratch/aura --all     # 420 GB download
python -m lidar_road.report --root data/aura
python tools/train.py --config-file configs/lidar_road.py --num-gpus 4 \
    --options save_path=exp/full batch_size=8 num_worker=32
```

The full set has 1257 training scenes with about 50,000 keyframes. Neighbouring keyframes
look alike, so each epoch uses every fourth one, about 12,500 frames. The next epoch uses
the ones after them, so four epochs cover all keyframes. Each scene starts at a random
offset. Over 30 epochs that is 375,000 frames. Estimate the time from
the speed you saw in the pilot:

    hours = 375000 / (frames per second over all GPUs) / 3600

Continue an interrupted run:

```bash
python tools/train.py --config-file exp/full/config.py --num-gpus 4 \
    --options save_path=exp/full resume=True weight=exp/full/model/model_last.pth
```

Results are in `exp/full/model/`: `model_best.pth`, `model_last.pth`, and one checkpoint
every 5 epochs.

### If the result is not good enough

| Problem | Try |
|---|---|
| Flat areas or objects called road | raise the threshold first (see below), no training needed |
| Still called road | add `weight=[1.0, 2.0, 1.0]` (flat) or `[1.0, 1.0, 2.0]` (objects) to `CrossEntropyLoss` |
| Too much road blocked | lower the threshold; look at the labels in step 3 |
| Loss becomes NaN | `--options amp_dtype=bfloat16`, then a lower learning rate |
| Out of memory | lower `batch_size`, but keep it divisible by the GPU count |
| More training wanted | `data.train.frame_stride=2` (twice the frames per epoch), or `mix_prob=0.8` (LitePT's outdoor default) |

### Choose the threshold and get the final score

```bash
python tools/evaluate.py --experiment exp/full --root data/aura --split val
```

This compares several road thresholds on the same frames as during training; the row for
0.5 repeats the numbers of the best epoch. Pick the one with low "as road" rates and an
acceptable "road blocked". Only then score that threshold **once** on the
test split, which was never used for any decision:

```bash
python -m lidar_road.prepare --out data/aura --work /scratch/aura --test
python tools/evaluate.py --experiment exp/full --root data/aura --split test --thresholds 0.6
```

## 7. Use the model on your own LiDARs

The input must look like the training data, or the results will be poor:

- **One vehicle frame:** origin at road level below the centre of the **rear axle**,
  x forward, y left, z up. AURA uses the same.
- **Motion compensated:** a spinning LiDAR needs about 0.1 s per turn. At 13 m/s the
  first and last points are 1.3 m apart. Correct this with the per-point timestamps.
  Drop points with time 0 first if your driver uses 0 for "unknown", as in AURA.
- **Your own car removed before motion compensation.** Compensation moves points on the car
  backwards, out of the box around it. At 13 m/s they would look like an obstacle up to
  1.3 m behind the car.
- **All LiDARs at the same moment:** the end of the sweep.
- **Up to 30 m:** `Segmenter` ignores points farther away and gives them the label 255.
- **Reflectivity is not used by default**; the model sees zeros instead. To use it, train
  with `data.train.use_strength=True data.val.use_strength=True`. Your values must then be
  0 to 255, as from Ouster's `reflectivity` field.

```python
import numpy as np
from lidar_road.preprocess import inside
from lidar_road.segmenter import Segmenter
from lidar_road.vehicle import motion_compensate, to_vehicle

MY_CAR = (-1.1, -1.0, -0.5, 3.9, 1.0, 2.0)   # box around your own car: x, y, z min, then max
model = Segmenter("exp/full", ego_box=MY_CAR, threshold=0.5)

parts, reflectivity = [], []
for lidar in lidars:
    xyz = to_vehicle(lidar.xyz, lidar.vehicle_from_sensor)            # 4x4 calibration
    keep = ~inside(xyz, MY_CAR) & (lidar.point_time > 0)              # not the car, time known
    dt = lidar.point_time[keep] - end_of_sweep                        # seconds, negative
    parts.append(motion_compensate(xyz[keep], dt, speed, yaw_rate))   # m/s, rad/s (left +)
    reflectivity.append(lidar.reflectivity[keep])
xyz, reflectivity = np.concatenate(parts), np.concatenate(reflectivity)

label, probability = model(xyz, reflectivity)   # probability: (N, 3) road, flat, object
road = xyz[label == 0]
not_road = xyz[(label == 1) | (label == 2)]     # for clustering; 255 = not evaluated
```

If your LiDAR driver already compensates motion, leave out `motion_compensate`, and let the
driver remove the car's points if it can.

**Threshold:** a point is road only if its road probability reaches the threshold.
Otherwise it is flat or object, whichever is more likely. Raise it from 0.5 (for example to
0.7) to miss fewer curbs and obstacles at the price of more blocked road.

For files with already merged points (`.npy` with x, y, z, reflectivity, or binary `.pcd`):

```bash
python tools/infer.py --experiment exp/full --out results --threshold 0.6 \
    --ego-box -1.1 -1.0 -0.5 3.9 1.0 2.0 cloud.npy
```

`--ego-box` is the box around your own car. Without it, the box of AURA's car is used.

The model was trained with sensors about 1.5 m above the road at the four roof corners.
Other positions may need training with matching data.

## Why we do not use AURA's motion-compensated clouds

`front_left` records only 68 ms of each turn, but the published clouds (v1.0.2) are
corrected as if it took the full sweep. At 13 m/s this shifts its points by up to about
35 cm. We compared the four LiDARs on poles, walls and signs in five frames of one scene:

| Version | Points of two LiDARs within 10 cm |
|---|---|
| AURA motion-compensated | 43% |
| Raw + our compensation | 62% |

## Files

```
lidar_road/labels.py        which AURA class is road, flat, object or ignored
lidar_road/vehicle.py       calibration and motion compensation
lidar_road/prepare.py       download, convert, clean up
lidar_road/convert.py       one AURA scene to .npy files
lidar_road/report.py        label statistics
lidar_road/view3d.py        3D viewer page (viewer.html)
lidar_road/cameras.py       fetches single photos for the viewer
lidar_road/metrics.py       validation numbers and score
lidar_road/segmenter.py     trained model for use in your code
lidar_road/sampling.py      which keyframes each epoch uses
lidar_road/litept_*.py      dataset, trainer and validation, registered in LitePT from outside
configs/                    training settings
tools/                      train, evaluate, infer, check_gpu
```

## Licences

FZI-AURA is CC BY-SA 4.0: credit the authors, and share adapted data under the same
licence. LitePT is MIT.
