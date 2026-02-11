import argparse
import json
import math
import os
import sys
import time
from copy import deepcopy

import numpy as np
from shapely.geometry import Polygon

_SRC_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)

from env.car_parking_base import CarParking
from env.env_wrapper import CarParkingWrapper
from env.vehicle import State, Status
from model.agent.ppo_agent import PPOAgent as PPO
from model.agent.sac_agent import SACAgent as SAC
from model.agent.parking_agent import ParkingAgent
from evaluation.eval_dlp_cases import snapshot_env, reset_with_snapshot
from evaluation.eval_utils import _snapshot_map
import env.reeds_shepp as rsCurve
from heapdict import heapdict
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
    VALID_STEER,
    WHEEL_BASE,
)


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

    rl_agent.load(ckpt_path, params_only=True)
    if USE_IMG and img_ckpt and os.path.exists(img_ckpt):
        rl_agent.load_img_encoder(img_ckpt, require_grad=False)
    return ParkingAgent(rl_agent, planner=None)


def _smooth_traj_xy(traj, smooth=0.15):
    if not traj:
        return np.zeros((0, 2), dtype=float)
    pts = np.array(traj, dtype=float)
    xy = pts[:, :2]
    if len(xy) < 3 or smooth <= 0.0:
        return xy

    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    s = np.concatenate(([0.0], np.cumsum(seg)))
    total_len = s[-1]
    if total_len < 1e-8:
        return xy

    strength = float(np.clip(smooth, 0.0, 1.0))
    upsample = 2 + int(round(4 * strength))
    n_new = max(len(xy), len(xy) * upsample)
    s_new = np.linspace(0.0, total_len, n_new)
    x = np.interp(s_new, s, xy[:, 0])
    y = np.interp(s_new, s, xy[:, 1])

    window = 3 if strength < 0.25 else 5 if strength < 0.6 else 7
    passes = 1 if strength < 0.7 else 2
    kernel = np.ones(window, dtype=float) / float(window)
    pad = window // 2
    for _ in range(passes):
        x = np.convolve(np.pad(x, (pad, pad), mode="edge"), kernel, mode="valid")
        y = np.convolve(np.pad(y, (pad, pad), mode="edge"), kernel, mode="valid")
        # Keep endpoints fixed to preserve connection semantics.
        x[0], y[0] = xy[0, 0], xy[0, 1]
        x[-1], y[-1] = xy[-1, 0], xy[-1, 1]

    return np.column_stack((x, y))


def _plot_dual(map_data, traj_out, traj_in, rs_traj, out_path, show=False, dpi=200, size=7, smooth=0.15):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.style.use("ggplot")
    fig, ax = plt.subplots(figsize=(size * 1.8, size))
    fig.patch.set_facecolor("#EAEAF2")
    ax.set_facecolor("#EAEAF2")

    # obstacles
    for coords in map_data["obstacles"]:
        ax.fill(coords[:, 0], coords[:, 1], color="#8D8D8D", alpha=0.9, linewidth=0.0, zorder=1)

    # start / dest
    start_box = map_data["start_box"]
    dest_box = map_data["dest_box"]
    ax.plot(start_box[:, 0], start_box[:, 1], color="#2E86F7", lw=1.6, label="start", zorder=4)
    ax.fill(dest_box[:, 0], dest_box[:, 1], color="#A4CF3F", alpha=0.8, label="dest", zorder=3)

    if traj_out:
        pts = _smooth_traj_xy(traj_out, smooth=smooth)
        ax.plot(
            pts[:, 0],
            pts[:, 1],
            color="#E45756",
            lw=2.8,
            label="park-out",
            zorder=7,
            solid_capstyle="round",
            solid_joinstyle="round",
        )
        ax.scatter(traj_out[0][0], traj_out[0][1], color="#E45756", s=24, zorder=8)
    if traj_in:
        pts = _smooth_traj_xy(traj_in, smooth=smooth)
        ax.plot(
            pts[:, 0],
            pts[:, 1],
            color="#4C78A8",
            lw=2.6,
            label="park-in",
            zorder=6,
            solid_capstyle="round",
            solid_joinstyle="round",
        )
        ax.scatter(traj_in[0][0], traj_in[0][1], color="#4C78A8", s=24, zorder=8)
    if rs_traj:
        pts = _smooth_traj_xy(rs_traj, smooth=smooth)
        ax.plot(
            pts[:, 0],
            pts[:, 1],
            color="#72B7B2",
            lw=3.0,
            label="RS connect",
            zorder=9,
            solid_capstyle="round",
            solid_joinstyle="round",
        )

    ax.set_aspect("equal", adjustable="box")
    if "bounds" in map_data:
        xmin, xmax, ymin, ymax = map_data["bounds"]
        pad = 1.5
        ax.set_xlim(xmin - pad, xmax + pad)
        ax.set_ylim(ymin - pad, ymax + pad)
    ax.grid(True, color="#CFCFCF", linewidth=1.0, alpha=0.7)
    legend = ax.legend(loc="upper right", frameon=True)
    legend.get_frame().set_facecolor("#F1F1F1")
    legend.get_frame().set_alpha(0.9)
    legend.get_frame().set_edgecolor("#BFBFBF")
    fig.tight_layout()

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    if show:
        plt.show()
    plt.close(fig)


def _swap_snapshot(snapshot):
    swapped = deepcopy(snapshot)
    swapped["start"], swapped["dest"] = snapshot["dest"], snapshot["start"]
    return swapped


def _state_tuple(state):
    return (float(state.loc.x), float(state.loc.y), float(state.heading))


def _state_from_tuple(tup):
    return State([float(tup[0]), float(tup[1]), float(tup[2]), 0.0, 0.0])


def _selected_in_traj(traj_in, rs_in_idx):
    if rs_in_idx is None:
        return []
    if 0 <= rs_in_idx < len(traj_in):
        return traj_in[: rs_in_idx + 1]
    return []


def _selected_out_traj(traj_out, rs_out_idx):
    if rs_out_idx is None:
        return []
    if 0 <= rs_out_idx < len(traj_out):
        return traj_out[: rs_out_idx + 1]
    return []


def _slot_iou(raw_env, slot_poly):
    vehicle_poly = Polygon(raw_env.vehicle.box)
    inter = vehicle_poly.intersection(slot_poly).area
    union = vehicle_poly.union(slot_poly).area
    if union <= 1e-8:
        return 0.0
    return float(inter / union)


def _compose_final_path(traj_in_prefix, rs_traj, traj_out_prefix):
    final_path = []
    if traj_in_prefix:
        final_path.extend(traj_in_prefix)
    if rs_traj:
        # rs starts from current park-in state; avoid duplicating this joint.
        final_path.extend(rs_traj[1:])
    if traj_out_prefix:
        # park-out is from slot -> outside, so reverse to go outside -> slot.
        reversed_out = list(reversed(traj_out_prefix))
        if reversed_out:
            # First node is RS end joint; skip duplicate.
            final_path.extend(reversed_out[1:])
    return final_path


def _same_pose(p1, p2, eps=1e-6):
    return (
        abs(float(p1[0]) - float(p2[0])) <= eps
        and abs(float(p1[1]) - float(p2[1])) <= eps
        and abs(float(p1[2]) - float(p2[2])) <= eps
    )


def _find_rs_path_between(env, start_state, goal_state):
    radius = math.tan(VALID_STEER[-1]) / WHEEL_BASE
    paths = rsCurve.calc_all_paths(
        start_state.loc.x,
        start_state.loc.y,
        start_state.heading,
        goal_state.loc.x,
        goal_state.loc.y,
        goal_state.heading,
        radius,
        0.1,
    )
    if not paths:
        return None, None

    cost_queue = heapdict()
    for path in paths:
        cost_queue[path] = path.L

    min_path_len = -1.0
    idx = 0
    while len(cost_queue) != 0:
        idx += 1
        path = cost_queue.popitem()[0]
        if min_path_len < 0:
            min_path_len = path.L
        if path.L > 1.6 * min_path_len and idx > 2:
            break
        traj = [(path.x[k], path.y[k], path.yaw[k]) for k in range(len(path.x))]
        if env.is_traj_valid(traj):
            start_pose = _state_tuple(start_state)
            goal_pose = _state_tuple(goal_state)
            if not traj:
                traj = [start_pose, goal_pose]
            else:
                traj[0] = start_pose
                if _same_pose(traj[-1], goal_pose):
                    traj[-1] = goal_pose
                else:
                    traj.append(goal_pose)
            return path, traj
    return None, None


def main():
    parser = argparse.ArgumentParser(
        description="Dual-model inference with RS connector (park-out + park-in)."
    )
    parser.add_argument("park_out_ckpt", type=str, help="Checkpoint for park-out model")
    parser.add_argument("park_in_ckpt", type=str, help="Checkpoint for park-in model")
    parser.add_argument("--algo_out", type=str, default="ppo", choices=["ppo", "sac"])
    parser.add_argument("--algo_in", type=str, default="ppo", choices=["ppo", "sac"])
    parser.add_argument("--img_ckpt", type=str, default=None)
    parser.add_argument("--level", type=str, default=MAP_LEVEL)
    parser.add_argument("--case_id", type=int, default=None)
    parser.add_argument("--max_steps", type=int, default=200)
    parser.add_argument("--max_steps_out", type=int, default=None, help="Park-out rollout steps (defaults to --max_steps).")
    parser.add_argument("--max_steps_in", type=int, default=None, help="Park-in rollout steps (defaults to --max_steps).")
    parser.add_argument(
        "--out_iou_threshold",
        type=float,
        default=0.15,
        help="Park-out is considered detached when IoU(vehicle,start_slot) < threshold.",
    )
    parser.add_argument("--post_proc_action", action="store_true")
    parser.add_argument("--rs_check_interval", type=int, default=1)
    parser.add_argument("--rs_max_dist", type=float, default=RS_MAX_DIST)
    parser.add_argument("--rs_nearest_k", type=int, default=5)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--plot_path", type=str, default=None)
    parser.add_argument("--plot_show", action="store_true")
    parser.add_argument("--plot_dpi", type=int, default=200)
    parser.add_argument("--plot_size", type=float, default=7.0)
    parser.add_argument(
        "--plot_smooth",
        type=float,
        default=0.15,
        help="Line smoothing for plotting only (0 disables, recommended 0.1~0.35).",
    )
    args = parser.parse_args()

    # Build a base scenario (park-in view).
    base_env = CarParkingWrapper(
        CarParking(
            render_mode="rgb_array",
            fps=0,
            verbose=False,
            use_lidar_observation=USE_LIDAR,
            use_img_observation=USE_IMG,
            use_action_mask=USE_ACTION_MASK,
            use_global_img=USE_GLOBAL_IMG,
            use_pose_observation=USE_POSE,
            reverse_mode=False,
        )
    )
    base_env.reset(args.case_id, None, args.level)
    raw_base = base_env.env
    snap_in = snapshot_env(raw_base, args.level, args.case_id, 0)
    snap_out = _swap_snapshot(snap_in)
    map_snap = _snapshot_map(raw_base)

    # Two envs with identical obstacles but swapped start/dest.
    env_in = CarParkingWrapper(
        CarParking(
            render_mode="rgb_array",
            fps=0,
            verbose=False,
            use_lidar_observation=USE_LIDAR,
            use_img_observation=USE_IMG,
            use_action_mask=USE_ACTION_MASK,
            use_global_img=USE_GLOBAL_IMG,
            use_pose_observation=USE_POSE,
            reverse_mode=False,
        )
    )
    env_out = CarParkingWrapper(
        CarParking(
            render_mode="rgb_array",
            fps=0,
            verbose=False,
            use_lidar_observation=USE_LIDAR,
            use_img_observation=USE_IMG,
            use_action_mask=USE_ACTION_MASK,
            use_global_img=USE_GLOBAL_IMG,
            use_pose_observation=USE_POSE,
            reverse_mode=True,
        )
    )

    max_steps_out = args.max_steps if args.max_steps_out is None else args.max_steps_out
    max_steps_in = args.max_steps if args.max_steps_in is None else args.max_steps_in
    max_steps_out = max(1, int(max_steps_out))
    max_steps_in = max(1, int(max_steps_in))

    obs_out = reset_with_snapshot(env_out, snap_out)
    obs_in = reset_with_snapshot(env_in, snap_in)

    agent_out = _load_agent(args.algo_out, env_out, args.park_out_ckpt, args.img_ckpt)
    agent_in = _load_agent(args.algo_in, env_in, args.park_in_ckpt, args.img_ckpt)
    agent_out.reset()
    agent_in.reset()

    traj_out = [_state_tuple(env_out.env.vehicle.state)]
    traj_in = [_state_tuple(env_in.env.vehicle.state)]

    # Stage 1: park-out rollout until detached from slot (IoU < threshold).
    status_out = None
    done_out = False
    steps_out = 0
    out_slot_poly = Polygon(env_out.env.map.start_box)
    out_curr_iou = _slot_iou(env_out.env, out_slot_poly)
    out_min_iou = out_curr_iou
    out_detached = out_curr_iou < args.out_iou_threshold
    if out_detached:
        status_out = Status.ARRIVED

    while steps_out < max_steps_out and not out_detached:
        if args.post_proc_action:
            action_out, _ = agent_out.choose_action(obs_out)
        else:
            action_out, _ = agent_out.get_action(obs_out)
        obs_out, _, done_out, info_out = env_out.step(action_out)
        status_out = info_out.get("status", status_out)
        traj_out.append(_state_tuple(env_out.env.vehicle.state))
        steps_out += 1

        out_curr_iou = _slot_iou(env_out.env, out_slot_poly)
        out_min_iou = min(out_min_iou, out_curr_iou)
        if out_curr_iou < args.out_iou_threshold:
            out_detached = True
            status_out = Status.ARRIVED
            break

        if done_out and status_out is not None and status_out != Status.CONTINUE:
            if status_out == Status.ARRIVED:
                out_detached = True
            break

    # Stage 2: park-in rollout; connect current park-in state to park-out trajectory via RS.
    # Keep trying park-in even when park-out did not reach IoU detachment.
    status_in = None
    done_in = False
    steps_in = 0
    rs_traj = None
    rs_target_out_idx = None
    rs_target_in_idx = None
    rs_target_dist = None
    success = False

    out_failed_continue_in = not out_detached
    connect_targets = list(traj_out)
    if out_failed_continue_in and status_out in (Status.COLLIDED, Status.OUTBOUND):
        # Terminal out point can be invalid; keep earlier nodes for connection attempts.
        if len(connect_targets) > 1:
            connect_targets = connect_targets[:-1]

    if connect_targets:
        while steps_in < max_steps_in and not success:
            if args.post_proc_action:
                action_in, _ = agent_in.choose_action(obs_in)
            else:
                action_in, _ = agent_in.get_action(obs_in)
            obs_in, _, done_in, info_in = env_in.step(action_in)
            status_in = info_in.get("status", status_in)
            traj_in.append(_state_tuple(env_in.env.vehicle.state))
            steps_in += 1

            if steps_in % max(1, args.rs_check_interval) == 0:
                in_state = env_in.env.vehicle.state
                dists = []
                for idx, node in enumerate(connect_targets):
                    dist = math.hypot(in_state.loc.x - node[0], in_state.loc.y - node[1])
                    if args.rs_max_dist > 0 and dist > args.rs_max_dist:
                        continue
                    dists.append((dist, idx, node))
                dists.sort(key=lambda x: x[0])

                max_k = max(1, int(args.rs_nearest_k))
                for dist, idx, node in dists[:max_k]:
                    goal_state = _state_from_tuple(node)
                    path, candidate = _find_rs_path_between(env_in.env, in_state, goal_state)
                    if path is not None:
                        success = True
                        rs_traj = candidate
                        rs_target_out_idx = idx
                        rs_target_in_idx = len(traj_in) - 1
                        rs_target_dist = dist
                        break

            if done_in and status_in is not None and status_in != Status.CONTINUE:
                break

    env_in.close()
    env_out.close()
    base_env.close()

    selected_traj_in = _selected_in_traj(traj_in, rs_target_in_idx) if success else []
    selected_traj_out = _selected_out_traj(traj_out, rs_target_out_idx) if success else []
    final_path = _compose_final_path(selected_traj_in, rs_traj or [], selected_traj_out) if success else []

    status_out_name = status_out.name if isinstance(status_out, Status) else str(status_out)
    status_in_name = status_in.name if isinstance(status_in, Status) else str(status_in)

    meta = {
        "success": success,
        "rs_connected": success,
        "strategy": "out_first_iou_then_in_rs_connect",
        "steps_out": steps_out,
        "steps_in": steps_in,
        "steps_total": steps_out + steps_in,
        "max_steps_out": max_steps_out,
        "max_steps_in": max_steps_in,
        "out_iou_threshold": float(args.out_iou_threshold),
        "out_curr_iou": float(out_curr_iou),
        "out_min_iou": float(out_min_iou),
        "out_detached": bool(out_detached),
        "out_failed_continue_in": bool(out_failed_continue_in),
        "out_connect_target_count": len(connect_targets),
        "out_status": status_out_name,
        "in_status": status_in_name,
        "level": args.level,
        "case_id": args.case_id,
        "rs_max_dist": args.rs_max_dist,
        "rs_nearest_k": args.rs_nearest_k,
        "rs_target_out_idx": rs_target_out_idx,
        "rs_target_in_idx": rs_target_in_idx,
        "rs_target_dist": rs_target_dist,
    }

    if args.output is None:
        timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        out_dir = os.path.join(_SRC_ROOT, "log", "dual_infer")
        os.makedirs(out_dir, exist_ok=True)
        args.output = os.path.join(out_dir, f"dual_{timestamp}.json")
    else:
        out_dir = os.path.dirname(args.output)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

    payload = {
        "meta": meta,
        "traj_out": [{"x": p[0], "y": p[1], "yaw": p[2]} for p in traj_out],
        "traj_in": [{"x": p[0], "y": p[1], "yaw": p[2]} for p in traj_in],
        "selected_traj_out": [{"x": p[0], "y": p[1], "yaw": p[2]} for p in selected_traj_out],
        "selected_traj_in": [{"x": p[0], "y": p[1], "yaw": p[2]} for p in selected_traj_in],
        "rs_traj": [
            {"x": float(p[0]), "y": float(p[1]), "yaw": float(p[2])} for p in (rs_traj or [])
        ],
        "final_path": [
            {"x": float(p[0]), "y": float(p[1]), "yaw": float(p[2])} for p in final_path
        ],
    }
    with open(args.output, "w") as f:
        json.dump(payload, f, indent=2)

    print("saved:", args.output)
    print(
        "success:", success,
        "steps_out:", steps_out,
        "steps_in:", steps_in,
        "steps_total:", steps_out + steps_in,
        "rs_len:", len(rs_traj) if rs_traj else 0,
    )
    print(
        "out_detached:", out_detached,
        "out_failed_continue_in:", out_failed_continue_in,
        "out_curr_iou:", round(float(out_curr_iou), 4),
        "out_min_iou:", round(float(out_min_iou), 4),
    )

    if args.plot:
        # If connected, visualize selected out/in branches; otherwise show full trajectories.
        plot_traj_out = selected_traj_out if success and selected_traj_out else traj_out
        plot_traj_in = selected_traj_in if success and selected_traj_in else traj_in
        if args.plot_path is None:
            base, _ = os.path.splitext(args.output)
            args.plot_path = base + ".png"
        _plot_dual(
            map_snap,
            plot_traj_out,
            plot_traj_in,
            rs_traj if success else [],
            args.plot_path,
            show=args.plot_show,
            dpi=args.plot_dpi,
            size=args.plot_size,
            smooth=args.plot_smooth,
        )
        print("plot:", args.plot_path)


if __name__ == "__main__":
    main()
