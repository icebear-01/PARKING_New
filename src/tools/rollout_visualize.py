import argparse
import os
import sys
import time

import numpy as np
from shapely.geometry import Polygon

_SRC_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)

from env.car_parking_base import CarParking
from env.env_wrapper import CarParkingWrapper
from env.vehicle import Status
from model.agent.ppo_agent import PPOAgent as PPO
from model.agent.sac_agent import SACAgent as SAC
from model.agent.parking_agent import ParkingAgent, RsPlanner
from configs import (
    ACTOR_CONFIGS,
    CRITIC_CONFIGS,
    MAP_LEVEL,
    FPS,
    USE_LIDAR,
    USE_IMG,
    USE_ACTION_MASK,
    USE_GLOBAL_IMG,
    USE_POSE,
    USE_REVERSE_MODE,
    VALID_SPEED,
)


def _load_agent(algo, env, ckpt_path, img_ckpt, use_rs):
    configs = {
        "discrete": False,
        "observation_shape": env.observation_shape,
        "action_dim": env.action_space.shape[0],
        "hidden_size": 64,
        "activation": "tanh",
        "dist_type": "gaussian",
        "save_params": False,
        "actor_layers": ACTOR_CONFIGS,
        "critic_layers": CRITIC_CONFIGS,
    }
    if algo == "ppo":
        rl_agent = PPO(configs)
    elif algo == "sac":
        rl_agent = SAC(configs)
    else:
        raise ValueError("Unsupported algo: %s" % algo)

    rl_agent.load(ckpt_path, params_only=True)
    if USE_IMG and img_ckpt and os.path.exists(img_ckpt):
        rl_agent.load_img_encoder(img_ckpt, require_grad=False)

    step_ratio = (
        env.env.vehicle.kinetic_model.step_len
        * env.env.vehicle.kinetic_model.n_step
        * VALID_SPEED[1]
    )
    planner = RsPlanner(step_ratio) if use_rs else None
    return ParkingAgent(rl_agent, planner)


def _slot_iou(raw_env, slot_poly):
    vehicle_poly = Polygon(raw_env.vehicle.box)
    inter = vehicle_poly.intersection(slot_poly).area
    union = vehicle_poly.union(slot_poly).area
    if union <= 1e-8:
        return 0.0
    return float(inter / union)


def main():
    parser = argparse.ArgumentParser(description="Realtime rollout visualization (pygame window).")
    parser.add_argument("ckpt", type=str, help="Path to model checkpoint")
    parser.add_argument("--algo", type=str, default="ppo", choices=["ppo", "sac"])
    parser.add_argument("--img_ckpt", type=str, default=None)
    parser.add_argument("--level", type=str, default=MAP_LEVEL)
    parser.add_argument("--case_id", type=int, default=None)
    parser.add_argument("--max_steps", type=int, default=200)
    parser.add_argument("--fps", type=int, default=FPS)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--use_rs", action="store_true")
    parser.add_argument("--post_proc_action", action="store_true")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--sleep", type=float, default=0.0, help="Extra sleep seconds per step")
    parser.add_argument(
        "--out_iou_done",
        action="store_true",
        help="For reverse-mode park-out rollout, terminate episode when IoU(vehicle,start_slot) < threshold.",
    )
    parser.add_argument(
        "--out_iou_threshold",
        type=float,
        default=0.15,
        help="IoU threshold used with --out_iou_done.",
    )
    args = parser.parse_args()

    env_kwargs = {
        "render_mode": "human",
        "fps": args.fps,
        "verbose": False,
        "use_lidar_observation": USE_LIDAR,
        "use_img_observation": USE_IMG,
        "use_action_mask": USE_ACTION_MASK,
        "use_global_img": USE_GLOBAL_IMG,
        "use_pose_observation": USE_POSE,
        "reverse_mode": args.reverse or USE_REVERSE_MODE,
    }
    env = CarParkingWrapper(CarParking(**env_kwargs))

    agent = _load_agent(args.algo, env, args.ckpt, args.img_ckpt, args.use_rs)

    for ep in range(args.episodes):
        obs = env.reset(args.case_id, None, args.level)
        agent.reset()
        done = False
        steps = 0
        status = None
        start_slot_poly = None
        min_start_slot_iou = None
        if args.reverse and args.out_iou_done:
            start_slot_poly = Polygon(env.env.map.start_box)
            min_start_slot_iou = _slot_iou(env.env, start_slot_poly)

        while not done and steps < args.max_steps:
            if args.post_proc_action:
                action, _ = agent.choose_action(obs)
            else:
                action, _ = agent.get_action(obs)
            obs, reward, done, info = env.step(action)
            if info.get("path_to_dest") is not None:
                agent.set_planner_path(info["path_to_dest"])
            status = info.get("status", None)

            if start_slot_poly is not None:
                curr_iou = _slot_iou(env.env, start_slot_poly)
                min_start_slot_iou = min(min_start_slot_iou, curr_iou)
                if curr_iou < args.out_iou_threshold:
                    status = Status.ARRIVED
                    done = True

            steps += 1
            if args.sleep > 0:
                time.sleep(args.sleep)

        line = [
            "episode", ep,
            "steps", steps,
            "status", status.name if isinstance(status, Status) else status,
        ]
        if start_slot_poly is not None and min_start_slot_iou is not None:
            line.extend(["min_start_slot_iou", round(float(min_start_slot_iou), 4)])
        print(*line)

    env.close()


if __name__ == "__main__":
    main()
