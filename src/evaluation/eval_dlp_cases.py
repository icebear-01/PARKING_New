import sys
import os
cur_dir = os.path.abspath(os.path.dirname(__file__))
project_root = os.path.abspath(os.path.join(cur_dir, ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
if cur_dir not in sys.path:
    sys.path.insert(0, cur_dir)

import argparse
import time
import random
import pickle
import json

import numpy as np
import torch
from shapely.geometry import LinearRing

from model.agent.ppo_agent import PPOAgent as PPO
from model.agent.sac_agent import SACAgent as SAC
from model.agent.parking_agent import ParkingAgent, RsPlanner
from env.car_parking_base import CarParking
from env.env_wrapper import CarParkingWrapper
from env.vehicle import VALID_SPEED, Status, State
from env.map_base import Area
from configs import *


def str2bool(v):
    if isinstance(v, bool):
        return v
    v = v.lower()
    if v in ("yes", "true", "t", "1", "y"):
        return True
    if v in ("no", "false", "f", "0", "n"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def parse_case_ids(text):
    tokens = [t.strip() for t in text.replace(" ", "").split(",") if t.strip()]
    case_ids = []
    for token in tokens:
        if "-" in token:
            start_str, end_str = token.split("-", 1)
            start = int(start_str)
            end = int(end_str)
            if end < start:
                start, end = end, start
            for cid in range(start, end + 1):
                if cid not in case_ids:
                    case_ids.append(cid)
        else:
            cid = int(token)
            if cid not in case_ids:
                case_ids.append(cid)
    return case_ids


def normalize_level(level):
    level = level.strip()
    if level.lower() == "dlp":
        return "dlp"
    if level.lower() == "normal":
        return "Normal"
    if level.lower() == "complex":
        return "Complex"
    if level.lower() == "extrem":
        return "Extrem"
    raise ValueError("Unsupported level: %s" % level)


def speed_sign(value, eps=1e-3):
    if value > eps:
        return 1
    if value < -eps:
        return -1
    return 0


def get_dlp_case_count(data_path):
    if data_path:
        with open(data_path, "rb") as f:
            data = pickle.load(f)
        return len(data)
    from env.parking_map_dlp import ParkingMapDLP
    return len(ParkingMapDLP().map_data)


def snapshot_env(raw_env, level, case_id, run_idx):
    m = raw_env.map
    start = m.start.get_pos()
    dest = m.dest.get_pos()
    obstacles = []
    for obst in m.obstacles:
        coords = np.array(obst.shape.coords, dtype=float).tolist()
        obstacles.append(coords)
    bounds = [float(m.xmin), float(m.xmax), float(m.ymin), float(m.ymax)]
    snap = {
        "level": level,
        "case_id": int(case_id) if case_id is not None else None,
        "run_idx": int(run_idx),
        "start": [float(start[0]), float(start[1]), float(start[2])],
        "dest": [float(dest[0]), float(dest[1]), float(dest[2])],
        "obstacles": obstacles,
        "bounds": bounds,
        "map_level": getattr(m, "map_level", None),
    }
    return snap


def snapshot_to_map_data(snapshot):
    start = State(snapshot["start"])
    dest = State(snapshot["dest"])
    start_box = np.array(start.create_box().coords)
    dest_box = np.array(dest.create_box().coords)
    obstacles = [np.array(coords) for coords in snapshot.get("obstacles", [])]
    bounds = snapshot.get("bounds", None)
    if bounds is None:
        xs = [start.loc.x, dest.loc.x]
        ys = [start.loc.y, dest.loc.y]
        for coords in obstacles:
            xs.extend(coords[:, 0])
            ys.extend(coords[:, 1])
        xmin = float(np.floor(min(xs) - 10))
        xmax = float(np.ceil(max(xs) + 10))
        ymin = float(np.floor(min(ys) - 10))
        ymax = float(np.ceil(max(ys) + 10))
        bounds = [xmin, xmax, ymin, ymax]
    return {
        "start_box": start_box,
        "dest_box": dest_box,
        "obstacles": obstacles,
        "bounds": (bounds[0], bounds[1], bounds[2], bounds[3]),
    }


def reset_with_snapshot(env, snapshot):
    raw_env = env.env if hasattr(env, "env") else env
    level = normalize_level(snapshot["level"])
    raw_env.set_level(level)
    raw_env.reward = 0.0
    raw_env.prev_reward = 0.0
    raw_env.accum_arrive_reward = 0.0
    raw_env.t = 0.0

    m = raw_env.map
    m.case_id = snapshot.get("case_id", None)
    m.start = State(snapshot["start"])
    m.dest = State(snapshot["dest"])
    m.start_box = m.start.create_box()
    m.dest_box = m.dest.create_box()
    bounds = snapshot.get("bounds", None)
    if bounds is not None:
        m.xmin, m.xmax, m.ymin, m.ymax = bounds[0], bounds[1], bounds[2], bounds[3]
    obstacles = []
    for coords in snapshot.get("obstacles", []):
        if coords[0] != coords[-1]:
            coords = coords + [coords[0]]
        ring = LinearRing(coords)
        obstacles.append(Area(shape=ring, subtype="obstacle", color=(150, 150, 150, 255)))
    m.obstacles = obstacles
    m.n_obstacle = len(obstacles)
    if snapshot.get("map_level") is not None:
        m.map_level = snapshot["map_level"]
    raw_env.vehicle.reset(m.start)
    raw_env.matrix = raw_env.coord_transform_matrix()
    obs = raw_env.step()[0]
    return env.obs_func(obs)


def load_snapshots(path):
    with open(path, "r") as f:
        data = json.load(f)
    if isinstance(data, dict) and "cases" in data:
        return data["cases"]
    if isinstance(data, list):
        return data
    raise ValueError("Unsupported snapshot format in %s" % path)


def run_one_case(env, agent, case_id, data_path, level, post_proc_action, save_traj, log_dir, run_idx, record_snapshot):
    data_dir = data_path if level == "dlp" else None
    obs = env.reset(case_id, data_dir, level)
    raw_env = env.env if hasattr(env, "env") else env
    snapshot = snapshot_env(raw_env, level, case_id, run_idx) if record_snapshot else None
    if save_traj:
        from evaluation.eval_utils import _snapshot_map, _draw_scene
        import matplotlib.pyplot as plt
        map_snap = _snapshot_map(raw_env)
    else:
        _draw_scene = None
        map_snap = None
        plt = None

    traj_points = [(raw_env.vehicle.state.loc.x, raw_env.vehicle.state.loc.y, raw_env.vehicle.state.heading)]
    agent.reset()
    done = False
    total_reward = 0.0
    step_num = 0
    path_length = 0.0
    shift_count = 0
    last_xy = (raw_env.vehicle.state.loc.x, raw_env.vehicle.state.loc.y)
    last_obs = obs["target"]
    last_sign = speed_sign(raw_env.vehicle.state.speed)

    while not done:
        step_num += 1
        if post_proc_action:
            action, _ = agent.choose_action(obs)
        else:
            action, _ = agent.get_action(obs)
        if (last_obs == obs["target"]).all():
            action = env.action_space.sample()
        last_obs = obs["target"]
        next_obs, reward, done, info = env.step(action)
        total_reward += reward
        obs = next_obs
        curr_xy = (raw_env.vehicle.state.loc.x, raw_env.vehicle.state.loc.y)
        path_length += np.linalg.norm(np.array(last_xy) - np.array(curr_xy))
        last_xy = curr_xy
        traj_points.append((raw_env.vehicle.state.loc.x, raw_env.vehicle.state.loc.y, raw_env.vehicle.state.heading))
        curr_sign = speed_sign(raw_env.vehicle.state.speed)
        if last_sign != 0 and curr_sign != 0 and curr_sign != last_sign:
            shift_count += 1
        if curr_sign != 0:
            last_sign = curr_sign

        if info["path_to_dest"] is not None:
            agent.set_planner_path(info["path_to_dest"])

    status = info.get("status", None)
    success = status == Status.ARRIVED

    if save_traj:
        fig = plt.figure(figsize=(4, 4))
        ax = fig.add_subplot(111)
        fname = "traj_case%s_run%s.png" % (case_id, run_idx)
        _draw_scene(ax, env, traj_points, os.path.join(log_dir, fname), map_data=map_snap)

    return {
        "case_id": case_id,
        "run_idx": run_idx,
        "status": status,
        "success": success,
        "step_num": step_num,
        "reward": total_reward,
        "path_length": path_length,
        "shift_count": shift_count,
    }, snapshot


def run_one_snapshot(env, agent, snapshot, post_proc_action, save_traj, log_dir, replay_idx):
    obs = reset_with_snapshot(env, snapshot)
    raw_env = env.env if hasattr(env, "env") else env
    if save_traj:
        from evaluation.eval_utils import _draw_scene
        import matplotlib.pyplot as plt
        map_snap = snapshot_to_map_data(snapshot)
    else:
        _draw_scene = None
        map_snap = None
        plt = None

    traj_points = [(raw_env.vehicle.state.loc.x, raw_env.vehicle.state.loc.y, raw_env.vehicle.state.heading)]
    agent.reset()
    done = False
    total_reward = 0.0
    step_num = 0
    path_length = 0.0
    shift_count = 0
    last_xy = (raw_env.vehicle.state.loc.x, raw_env.vehicle.state.loc.y)
    last_obs = obs["target"]
    last_sign = speed_sign(raw_env.vehicle.state.speed)

    while not done:
        step_num += 1
        if post_proc_action:
            action, _ = agent.choose_action(obs)
        else:
            action, _ = agent.get_action(obs)
        if (last_obs == obs["target"]).all():
            action = env.action_space.sample()
        last_obs = obs["target"]
        next_obs, reward, done, info = env.step(action)
        total_reward += reward
        obs = next_obs
        curr_xy = (raw_env.vehicle.state.loc.x, raw_env.vehicle.state.loc.y)
        path_length += np.linalg.norm(np.array(last_xy) - np.array(curr_xy))
        last_xy = curr_xy
        traj_points.append((raw_env.vehicle.state.loc.x, raw_env.vehicle.state.loc.y, raw_env.vehicle.state.heading))
        curr_sign = speed_sign(raw_env.vehicle.state.speed)
        if last_sign != 0 and curr_sign != 0 and curr_sign != last_sign:
            shift_count += 1
        if curr_sign != 0:
            last_sign = curr_sign

        if info["path_to_dest"] is not None:
            agent.set_planner_path(info["path_to_dest"])

    status = info.get("status", None)
    success = status == Status.ARRIVED

    case_id = snapshot.get("case_id", replay_idx)
    run_idx = snapshot.get("run_idx", 0)
    if save_traj:
        fig = plt.figure(figsize=(4, 4))
        ax = fig.add_subplot(111)
        fname = "traj_case%s_run%s.png" % (case_id, run_idx)
        _draw_scene(ax, env, traj_points, os.path.join(log_dir, fname), map_data=map_snap)

    return {
        "case_id": case_id,
        "run_idx": run_idx,
        "status": status,
        "success": success,
        "step_num": step_num,
        "reward": total_reward,
        "path_length": path_length,
        "shift_count": shift_count,
    }


def summarize(records):
    by_case = {}
    for rec in records:
        by_case.setdefault(rec["case_id"], []).append(rec)

    lines = []
    for case_id in sorted(by_case.keys()):
        items = by_case[case_id]
        success_rate = np.mean([1 if r["success"] else 0 for r in items])
        avg_reward = np.mean([r["reward"] for r in items])
        avg_steps = np.mean([r["step_num"] for r in items])
        avg_length = np.mean([r["path_length"] for r in items])
        avg_shifts = np.mean([r.get("shift_count", 0) for r in items])
        lines.append(
            "case %s: success %.3f, reward %.3f, steps %.2f, path_len %.2f, shifts %.2f"
            % (case_id, success_rate, avg_reward, avg_steps, avg_length, avg_shifts)
        )
    return lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("ckpt_path", type=str, default=None)
    parser.add_argument("--case_ids", type=str, default=None, help="e.g. 1,2,5-8")
    parser.add_argument("--all_cases", type=str2bool, default=False)
    parser.add_argument("--repeat", type=int, default=1, help="repeat each case id")
    parser.add_argument("--data_path", type=str, default=None, help="override data/dlp.data")
    parser.add_argument("--level", type=str, default="dlp", help="dlp, Normal, Complex, Extrem")
    parser.add_argument("--record_cases", type=str2bool, default=False)
    parser.add_argument("--record_failed_only", type=str2bool, default=False)
    parser.add_argument("--replay_cases", type=str, default=None, help="path to recorded scenarios json")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--verbose", type=str2bool, default=True)
    parser.add_argument("--visualize", type=str2bool, default=True)
    parser.add_argument("--fps", type=int, default=100)
    parser.add_argument("--save_traj", type=str2bool, default=False)
    parser.add_argument("--log_dir", type=str, default=None)
    args = parser.parse_args()

    replay_mode = args.replay_cases is not None
    record_cases = args.record_cases or args.record_failed_only
    if replay_mode and record_cases:
        print("Warning: --record_cases is ignored in replay mode.")
        record_cases = False

    if replay_mode:
        snapshots = load_snapshots(args.replay_cases)
        if not snapshots:
            raise SystemExit("No scenarios loaded from --replay_cases.")
        level = None
    else:
        level = normalize_level(args.level)
        if level != "dlp" and args.data_path:
            print("Warning: --data_path is ignored for non-dlp levels.")
        if level == "Extrem":
            print("Note: Extrem level only generates parallel parking cases; case_id has no effect.")
        elif level in ("Normal", "Complex"):
            print("Note: Normal/Complex use case_id 0 for bay, 1 for parallel; other ids are randomized.")

    if not replay_mode:
        if args.all_cases:
            if level != "dlp":
                raise SystemExit("--all_cases only works for level=dlp.")
            case_count = get_dlp_case_count(args.data_path)
            case_ids = list(range(case_count))
        else:
            if not args.case_ids:
                raise SystemExit("Use --case_ids or --all_cases.")
            case_ids = parse_case_ids(args.case_ids)
            if not case_ids:
                raise SystemExit("No valid case ids parsed from --case_ids.")
    else:
        case_ids = []

    if args.visualize:
        raw_env = CarParking(fps=args.fps, verbose=args.verbose)
    else:
        raw_env = CarParking(fps=args.fps, verbose=args.verbose, render_mode="rgb_array")
    env = CarParkingWrapper(raw_env)

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        env.action_space.seed(args.seed)

    relative_path = "."
    if args.log_dir is None:
        current_time = time.localtime()
        timestamp = time.strftime("%Y%m%d_%H%M%S", current_time)
        if replay_mode:
            log_dir = os.path.join(relative_path, "log", "eval", "replay_cases_%s" % timestamp)
        else:
            log_dir = os.path.join(relative_path, "log", "eval", "%s_cases_%s" % (level, timestamp))
    else:
        log_dir = args.log_dir
    os.makedirs(log_dir, exist_ok=True)

    configs_file = os.path.join(log_dir, "configs.txt")
    with open(configs_file, "w") as f:
        f.write("ckpt: %s\n" % args.ckpt_path)
        f.write("case_ids: %s\n" % ",".join([str(i) for i in case_ids]))
        f.write("all_cases: %s\n" % args.all_cases)
        f.write("repeat: %s\n" % args.repeat)
        f.write("level: %s\n" % (level if level is not None else "replay"))
        f.write("data_path: %s\n" % (args.data_path if args.data_path else "default"))
        f.write("record_cases: %s\n" % record_cases)
        f.write("record_failed_only: %s\n" % args.record_failed_only)
        if args.replay_cases:
            f.write("replay_cases: %s\n" % args.replay_cases)

    Agent_type = PPO if "ppo" in args.ckpt_path.lower() else SAC
    seed = args.seed if args.seed is not None else SEED

    actor_params = ACTOR_CONFIGS
    critic_params = CRITIC_CONFIGS
    configs = {
        "discrete": False,
        "observation_shape": env.observation_shape,
        "action_dim": env.action_space.shape[0],
        "hidden_size": 64,
        "activation": "tanh",
        "dist_type": "gaussian",
        "save_params": False,
        "actor_layers": actor_params,
        "critic_layers": critic_params,
    }

    rl_agent = Agent_type(configs)
    if args.ckpt_path is not None:
        rl_agent.load(args.ckpt_path, params_only=True)
        print("load pre-trained model!")

    step_ratio = env.vehicle.kinetic_model.step_len * env.vehicle.kinetic_model.n_step * VALID_SPEED[1]
    rs_planner = RsPlanner(step_ratio)
    parking_agent = ParkingAgent(rl_agent, rs_planner)

    choose_action = True if isinstance(rl_agent, PPO) else False

    records = []
    snapshots_out = []
    if replay_mode:
        for idx, snapshot in enumerate(snapshots):
            rec = run_one_snapshot(
                env,
                parking_agent,
                snapshot,
                choose_action,
                args.save_traj,
                log_dir,
                idx,
            )
            records.append(rec)
            print(
                "case %s run %s: status=%s, reward=%.3f, steps=%s"
                % (rec["case_id"], rec["run_idx"], rec["status"], rec["reward"], rec["step_num"])
            )
    else:
        for case_id in case_ids:
            for run_idx in range(args.repeat):
                rec, snap = run_one_case(
                    env,
                    parking_agent,
                    case_id,
                    args.data_path,
                    level,
                    choose_action,
                    args.save_traj,
                    log_dir,
                    run_idx,
                    record_cases,
                )
            records.append(rec)
            if record_cases and snap is not None:
                if (not args.record_failed_only) or (not rec["success"]):
                    snapshots_out.append(snap)
            print(
                "case %s run %s: status=%s, reward=%.3f, steps=%s, shifts=%s"
                % (
                    rec["case_id"],
                    rec["run_idx"],
                    rec["status"],
                    rec["reward"],
                    rec["step_num"],
                    rec.get("shift_count", 0),
                )
            )

    summary_lines = summarize(records)
    print("#" * 15)
    print("%s CASE EVAL RESULT:" % (level if level is not None else "replay"))
    for line in summary_lines:
        print(line)

    by_case = {}
    for rec in records:
        by_case.setdefault(rec["case_id"], []).append(rec)
    failed_cases = []
    for case_id in sorted(by_case.keys()):
        items = by_case[case_id]
        if not all(r["success"] for r in items):
            failed_cases.append(case_id)
    failed_path = os.path.join(log_dir, "failed_cases.txt")
    with open(failed_path, "w") as f_fail:
        f_fail.write(",".join([str(i) for i in failed_cases]))
        f_fail.write("\n")

    if record_cases and snapshots_out:
        payload = {
            "meta": {
                "created_at": time.strftime("%Y%m%d_%H%M%S", time.localtime()),
                "ckpt": args.ckpt_path,
                "level": level,
                "record_failed_only": args.record_failed_only,
            },
            "cases": snapshots_out,
        }
        out_name = "failed_scenarios.json" if args.record_failed_only else "scenarios.json"
        with open(os.path.join(log_dir, out_name), "w") as f_json:
            json.dump(payload, f_json, indent=2)

    with open(os.path.join(log_dir, "record.data"), "wb") as f_record:
        pickle.dump(records, f_record)
    with open(os.path.join(log_dir, "result.txt"), "w") as f_txt:
        f_txt.write("\n".join(summary_lines))

    env.close()
