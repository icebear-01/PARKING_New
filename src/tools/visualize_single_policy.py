import os
import sys
import argparse
import time
import math
import numpy as np
from shapely.geometry import Polygon

_SRC_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)

from env.car_parking_base import CarParking
from env.env_wrapper import CarParkingWrapper
from env.vehicle import Status
import env.reeds_shepp as rsCurve
from model.agent.ppo_agent import PPOAgent as PPO
from model.agent.sac_agent import SACAgent as SAC
from model.agent.parking_agent import ParkingAgent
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
    RS_MAX_DIST,
)


def _gear_changes(directions):
    changes = 0
    if not directions:
        return changes
    prev = directions[0]
    for d in directions[1:]:
        if d == 0:
            continue
        if prev == 0:
            prev = d
            continue
        if d != prev:
            changes += 1
            prev = d
    return changes


def _rs_connect_path(env, start_pose, goal_pose, step_size, max_gear_changes):
    maxc = math.tan(env.vehicle.kinetic_model.angle_range[-1]) / env.vehicle.kinetic_model.wheel_base
    paths = rsCurve.calc_all_paths(
        start_pose[0], start_pose[1], start_pose[2],
        goal_pose[0], goal_pose[1], goal_pose[2],
        maxc, step_size
    )
    if not paths:
        return None
    for path in paths:
        if _gear_changes(path.directions) > max_gear_changes:
            continue
        traj = [(path.x[i], path.y[i], path.yaw[i]) for i in range(len(path.x))]
        if env.is_traj_valid(traj):
            return traj
    return None


def _plot_path(env, poses, out_path=None, show=False, title="trajectory"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    raw_env = env.env if hasattr(env, "env") else env

    fig, ax = plt.subplots(figsize=(6, 6))
    # obstacles
    for obs in raw_env.map.obstacles:
        shape = obs.shape if hasattr(obs, "shape") else obs
        coords = np.asarray(shape.coords)
        ax.fill(coords[:, 0], coords[:, 1], color="gray", alpha=0.6)

    # start / goal boxes
    start_coords = np.asarray(raw_env.map.start_box.coords)
    goal_coords = np.asarray(raw_env.map.dest_box.coords)
    ax.plot(start_coords[:, 0], start_coords[:, 1], color="green", linewidth=2)
    ax.plot(goal_coords[:, 0], goal_coords[:, 1], color="red", linewidth=2)

    # trajectory
    traj = np.asarray([(p[0], p[1]) for p in poses])
    ax.plot(traj[:, 0], traj[:, 1], color="blue", linewidth=2)
    ax.scatter(traj[0, 0], traj[0, 1], color="green", s=30)
    ax.scatter(traj[-1, 0], traj[-1, 1], color="red", s=30)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title)
    ax.grid(True, alpha=0.2)

    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        fig.savefig(out_path, dpi=150)
        print("trajectory saved:", out_path)
    if show:
        plt.show()
    plt.close(fig)


def _load_agent(algo, env, ckpt_path, img_ckpt):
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

    if ckpt_path:
        rl_agent.load(ckpt_path, params_only=True)
    if USE_IMG and img_ckpt and os.path.exists(img_ckpt):
        rl_agent.load_img_encoder(img_ckpt, require_grad=False)
    return ParkingAgent(rl_agent, planner=None)


def _slot_iou(raw_env, slot_poly):
    vehicle_poly = Polygon(raw_env.vehicle.box)
    inter = vehicle_poly.intersection(slot_poly).area
    union = vehicle_poly.union(slot_poly).area
    if union <= 1e-8:
        return 0.0
    return float(inter / union)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", type=str, choices=["out", "in"], default="out")
    parser.add_argument("--algo", type=str, default="ppo", choices=["ppo", "sac"])
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--img_ckpt", type=str, default=None)
    parser.add_argument("--level", type=str, default=MAP_LEVEL)
    parser.add_argument("--case_id", type=int, default=None)
    parser.add_argument("--max_steps", type=int, default=200)
    parser.add_argument("--render", type=str, choices=["human", "rgb_array"], default="human")
    parser.add_argument("--fps", type=int, default=FPS)
    parser.add_argument("--success_dist", type=float, default=1.0)
    parser.add_argument(
        "--out_iou_done",
        action="store_true",
        help="For park-out policy, terminate early when IoU(vehicle,start_slot) < threshold.",
    )
    parser.add_argument(
        "--out_iou_threshold",
        type=float,
        default=0.15,
        help="IoU threshold used with --out_iou_done.",
    )
    parser.add_argument("--post_proc_action", action="store_true")
    parser.add_argument("--no_rs", action="store_true")
    parser.add_argument("--rs_check_dist", type=float, default=RS_MAX_DIST)
    parser.add_argument("--rs_step_size", type=float, default=0.2)
    parser.add_argument("--rs_max_gear_changes", type=int, default=1)
    parser.add_argument("--plot_path", action="store_true")
    parser.add_argument("--plot_out", type=str, default=None)
    parser.add_argument("--plot_show", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("HOPE_HEADLESS", "1" if args.render != "human" else "0")

    reverse_mode = True if args.policy == "out" else False
    env = CarParkingWrapper(
        CarParking(
            render_mode=args.render,
            fps=args.fps,
            verbose=False,
            use_lidar_observation=USE_LIDAR,
            use_img_observation=USE_IMG,
            use_action_mask=USE_ACTION_MASK,
            use_global_img=USE_GLOBAL_IMG,
            use_pose_observation=USE_POSE,
            reverse_mode=reverse_mode,
        )
    )
    obs = env.reset(args.case_id, None, args.level)

    agent = _load_agent(args.algo, env, args.ckpt, args.img_ckpt)

    goal_pose = env.env.map.dest.get_pos()
    start_slot_poly = None
    min_start_slot_iou = None
    if args.policy == "out" and args.out_iou_done:
        start_slot_poly = Polygon(env.env.map.start_box)
        min_start_slot_iou = _slot_iou(env.env, start_slot_poly)

    steps = 0
    poses = [env.env.vehicle.state.get_pos()]
    success = False

    while steps < args.max_steps:
        if args.post_proc_action:
            action, _ = agent.choose_action(obs)
        else:
            action, _ = agent.get_action(obs)

        obs, _, done, info = env.step(action)
        status = info.get("status", None)

        curr_pose = env.env.vehicle.state.get_pos()
        poses.append(curr_pose)

        if start_slot_poly is not None:
            curr_iou = _slot_iou(env.env, start_slot_poly)
            min_start_slot_iou = min(min_start_slot_iou, curr_iou)
            if curr_iou < args.out_iou_threshold:
                print(
                    f"park-out success by IoU at step {steps}: "
                    f"start_slot_iou={curr_iou:.4f} < {args.out_iou_threshold:.4f}"
                )
                success = True
                break

        if not args.no_rs:
            dist_to_goal = np.hypot(goal_pose[0] - curr_pose[0], goal_pose[1] - curr_pose[1])
            if dist_to_goal <= args.rs_check_dist:
                rs_path = _rs_connect_path(env.env, curr_pose, goal_pose, args.rs_step_size, args.rs_max_gear_changes)
                if rs_path is not None:
                    print(f"rs connected at step {steps}")
                    poses.extend(rs_path[1:])
                    success = True
                    break

        if status in (Status.COLLIDED, Status.OUTBOUND, Status.OUTTIME):
            print(f"terminated at step {steps}: {status}")
            break

        if np.hypot(goal_pose[0] - curr_pose[0], goal_pose[1] - curr_pose[1]) <= args.success_dist:
            print(f"reached goal within {args.success_dist} at step {steps}")
            success = True
            break

        if done:
            break

        steps += 1
        if args.render == "human":
            time.sleep(0.0)

    if start_slot_poly is not None and min_start_slot_iou is not None:
        print(f"min start-slot IoU: {min_start_slot_iou:.4f}")

    if args.plot_path and success:
        out_path = args.plot_out
        if out_path is None:
            ts = time.strftime("%Y%m%d_%H%M%S")
            out_path = f"./log/{args.policy}_path_{ts}.png"
        _plot_path(env, poses, out_path=out_path, show=args.plot_show, title=f"{args.policy}-policy path")

    env.close()


if __name__ == "__main__":
    main()
