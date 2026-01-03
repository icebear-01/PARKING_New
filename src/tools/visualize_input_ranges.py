import os
import sys
import time
import math
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches

_SRC_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)

from env.car_parking_base import CarParking
from env.env_wrapper import CarParkingWrapper
from configs import OBS_W, OBS_H, K, LIDAR_RANGE, MAP_LEVEL


def _square_poly(center, yaw, half_w, half_h):
    corners = np.array([
        [-half_w, -half_h],
        [half_w, -half_h],
        [half_w, half_h],
        [-half_w, half_h],
    ])
    rot = np.array([
        [math.cos(yaw), -math.sin(yaw)],
        [math.sin(yaw), math.cos(yaw)],
    ])
    return corners @ rot.T + np.array(center)


def _extract_obstacle_coords(obstacle):
    shape = obstacle.shape if hasattr(obstacle, "shape") else obstacle
    if hasattr(shape, "exterior"):
        return np.array(shape.exterior.coords)
    return np.array(shape.coords)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", type=str, default=MAP_LEVEL)
    parser.add_argument("--case_id", type=int, default=None)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    env = CarParkingWrapper(CarParking(render_mode="rgb_array", fps=0, verbose=False))
    obs = env.reset(args.case_id, None, args.level)
    raw_env = env.env if hasattr(env, "env") else env

    vehicle = raw_env.vehicle
    center = (vehicle.state.loc.x, vehicle.state.loc.y)
    heading = vehicle.state.heading

    obs_w = OBS_W / K
    obs_h = OBS_H / K
    img_poly = _square_poly(center, heading, obs_w / 2.0, obs_h / 2.0)

    fig, ax = plt.subplots(figsize=(6, 6))

    for obs_area in raw_env.map.obstacles:
        coords = _extract_obstacle_coords(obs_area)
        ax.fill(coords[:, 0], coords[:, 1], color="0.55", alpha=0.9)

    start_box = np.array(raw_env.map.start_box.coords)
    dest_box = np.array(raw_env.map.dest_box.coords)
    ax.plot(start_box[:, 0], start_box[:, 1], color="#1E90FF", lw=1.2)
    ax.fill(dest_box[:, 0], dest_box[:, 1], color="#9ACD32", alpha=0.8)

    vehicle_box = np.array(vehicle.box.coords)
    ax.fill(vehicle_box[:, 0], vehicle_box[:, 1], color="#4169E1", alpha=0.7)

    ax.add_patch(
        patches.Circle(center, LIDAR_RANGE, fill=False, ls="--", lw=1.2, color="#FF8C00")
    )
    ax.add_patch(
        patches.Polygon(img_poly, closed=True, fill=False, lw=1.5, edgecolor="#00BFFF")
    )

    ax.text(
        center[0],
        center[1],
        "ego",
        fontsize=8,
        ha="center",
        va="center",
        color="white",
    )

    pad = 1.5
    ax.set_aspect("equal")
    ax.set_xlim(raw_env.map.xmin - pad, raw_env.map.xmax + pad)
    ax.set_ylim(raw_env.map.ymin - pad, raw_env.map.ymax + pad)
    ax.axis("off")
    ax.set_title("Lidar range (orange) & image crop (blue)")

    if args.output is None:
        timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        out_dir = os.path.join(_SRC_ROOT, "log", "vis")
        os.makedirs(out_dir, exist_ok=True)
        args.output = os.path.join(out_dir, f"input_ranges_{timestamp}.png")
    else:
        os.makedirs(os.path.dirname(args.output), exist_ok=True)

    plt.tight_layout()
    plt.savefig(args.output, dpi=200)
    plt.close()
    print("saved:", args.output)


if __name__ == "__main__":
    main()
