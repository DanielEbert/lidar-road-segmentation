"""Bring your own LiDAR data into the frame the model was trained in.

Vehicle frame (same as AURA's base_link): origin below the centre of the rear
axle at road level, x forward, y left, z up. All points as seen at ONE moment.

    parts = []
    for lidar in lidars:
        xyz = to_vehicle(lidar.xyz, lidar.vehicle_from_sensor)
        keep = ~inside(xyz, MY_CAR) & (lidar.point_time > 0)  # inside: see preprocess.py
        dt = lidar.point_time[keep] - reference_time
        parts.append(motion_compensate(xyz[keep], dt, speed, yaw_rate))
    xyz = np.concatenate(parts)

Remove points on your own car BEFORE motion_compensate. It moves them backwards, out of the
box around the car, where they look like an obstacle.
Also drop points with time 0 if your driver writes 0 for "unknown", as in AURA's raw data.
Skip motion_compensate if your driver already does it, or the correction is applied twice.
Use the end of the sweep as reference_time, as AURA does, and the same one for all LiDARs.
"""

import numpy as np


def to_vehicle(xyz, vehicle_from_sensor):
    """Apply a 4x4 extrinsic calibration matrix."""
    matrix = np.asarray(vehicle_from_sensor, dtype=np.float64)
    return np.asarray(xyz, dtype=np.float64) @ matrix[:3, :3].T + matrix[:3, 3]


def motion_compensate(xyz, dt, speed, yaw_rate):
    """Move points measured at reference_time + dt to where they are at reference_time.

    xyz       (N, 3) in the vehicle frame, metres
    dt        (N,) seconds; negative for points measured before the reference
    speed     forward speed of the rear axle, m/s
    yaw_rate  rad/s, positive when turning left

    Assumes constant speed and yaw rate during the sweep. The rear axle has almost no
    sideways motion, which is why it is the origin. Moving objects stay smeared.
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    dt = np.asarray(dt, dtype=np.float64)
    angle = yaw_rate * dt
    cos, sin = np.cos(angle), np.sin(angle)
    # Vehicle position at time dt on its arc; np.sinc keeps this exact for yaw_rate = 0.
    distance = speed * dt * np.sinc(angle / (2 * np.pi))
    return np.stack([
        cos * xyz[:, 0] - sin * xyz[:, 1] + distance * np.cos(angle / 2),
        sin * xyz[:, 0] + cos * xyz[:, 1] + distance * np.sin(angle / 2),
        xyz[:, 2],
    ], axis=1)
