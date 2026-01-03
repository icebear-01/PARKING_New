import sys
sys.path.append("..")
sys.path.append(".")
from typing import DefaultDict
import random
import pickle
SAVE_LOG = False

import os
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
from tqdm import trange

from env.vehicle import Status
from env.map_level import get_map_level
from configs import *


def _smooth_path(points: np.ndarray, s: float = 0.2, num: int = 200) -> np.ndarray:
    """Return a smoothed (x, y) path using B-spline; fallback to raw if it fails."""
    if points.shape[0] < 4:
        return points
    try:
        from scipy.interpolate import splprep, splev

        tck, _ = splprep([points[:, 0], points[:, 1]], s=s)
        t_new = np.linspace(0, 1, num)
        x_new, y_new = splev(t_new, tck)
        return np.stack([x_new, y_new], axis=1)
    except Exception:
        return points


def _car_polygon(x: float, y: float, yaw: float, color, alpha: float = 0.6):
    """Create a matplotlib patch representing the vehicle box at pose (x, y, yaw)."""
    coords = np.array(VehicleBox.coords)[:4]
    rot = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    rotated = coords @ rot.T + np.array([x, y])
    return patches.Polygon(rotated, closed=True, facecolor=color, edgecolor="none", alpha=alpha)


def _snapshot_map(raw_env):
    """Extract lightweight map data for later plotting to keep map/trajectory aligned."""
    m = raw_env.map
    start_box = np.array(m.start_box.coords)
    dest_box = np.array(m.dest_box.coords)
    obstacles = []
    for obst in m.obstacles:
        shape = obst.shape
        coords = np.array(shape.exterior.coords if hasattr(shape, "exterior") else shape.coords)
        obstacles.append(coords)
    return {
        "start_box": start_box,
        "dest_box": dest_box,
        "obstacles": obstacles,
        "bounds": (m.xmin, m.xmax, m.ymin, m.ymax),
    }


def _draw_scene(ax, env, traj: list, save_path: str, map_data: dict = None):
    """Draw map, car poses and smoothed path, then save to `save_path`."""
    raw_env = env.env if hasattr(env, "env") else env
    data = map_data if map_data is not None else _snapshot_map(raw_env)
    # obstacles
    for coords in data["obstacles"]:
        ax.fill(coords[:, 0], coords[:, 1], color="0.55", alpha=0.9)
    # start / dest
    start_box = data["start_box"]
    dest_box = data["dest_box"]
    ax.plot(start_box[:, 0], start_box[:, 1], color="#1E90FF", lw=1.2)
    ax.fill(dest_box[:, 0], dest_box[:, 1], color="#9ACD32", alpha=0.8)
    # raw trajectory snapshots
    if traj:
        idxs = np.linspace(0, len(traj) - 1, num=min(len(traj), 7), dtype=int)
        alphas = np.linspace(0.25, 0.85, len(idxs))
        for idx, a in zip(idxs, alphas):
            x, y, yaw = traj[idx]
            ax.add_patch(_car_polygon(x, y, yaw, color="#1E5AF5", alpha=a))
    # smoothed center line
    points = np.array(traj)[:, :2] if traj else np.empty((0, 2))
    if len(points) > 1:
        smooth_xy = _smooth_path(points)
        ax.plot(smooth_xy[:, 0], smooth_xy[:, 1], color="#FFD400", lw=1.8, alpha=0.9)
        ax.scatter(points[0, 0], points[0, 1], color="#1E90FF", s=18, zorder=3)
        ax.scatter(points[-1, 0], points[-1, 1], color="#32CD32", s=18, zorder=3)
    ax.set_aspect("equal")
    pad = 1.5
    xmin, xmax, ymin, ymax = data["bounds"]
    ax.set_xlim(xmin - pad, xmax + pad)
    ax.set_ylim(ymin - pad, ymax + pad)
    ax.axis("off")
    ax.set_title("Planned trajectory", fontsize=10)
    dirpath = os.path.dirname(save_path)
    if dirpath:
        os.makedirs(dirpath, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

def eval(env, agent, episode=2000, log_path='', multi_level=False, post_proc_action=True):

    succ_rate_case = DefaultDict(list)
    if multi_level:
        succ_rate_level = DefaultDict(list)
        step_num_level = DefaultDict(list)
        path_length_level = DefaultDict(list)
    reward_case = DefaultDict(list)
    reward_record = []
    succ_record = []
    success_step_record = []
    step_record = DefaultDict(list)
    path_length_record = DefaultDict(list)
    eval_record = []

    last_record = None
    success_record = None
    traj_records = []

    for i in trange(episode):
        obs = env.reset(i+1)
        raw_env = env.env if hasattr(env, "env") else env
        map_snap = _snapshot_map(raw_env)
        traj_points = [(raw_env.vehicle.state.loc.x, raw_env.vehicle.state.loc.y, raw_env.vehicle.state.heading)]
        agent.reset()
        done = False
        total_reward = 0
        step_num = 0
        path_length = 0
        last_xy = (env.vehicle.state.loc.x, env.vehicle.state.loc.y)
        last_obs = obs['target']
        while not done:
            step_num += 1
            if post_proc_action:
                action, _ = agent.choose_action(obs)
            else:
                action, _ = agent.get_action(obs)
            if (last_obs == obs['target']).all():
                action = env.action_space.sample()
            last_obs = obs['target']
            next_obs, reward, done, info = env.step(action)
            total_reward += reward
            obs = next_obs
            path_length += np.linalg.norm(np.array(last_xy)-np.array((env.vehicle.state.loc.x, env.vehicle.state.loc.y)))
            last_xy = (env.vehicle.state.loc.x, env.vehicle.state.loc.y)
            traj_points.append((env.vehicle.state.loc.x, env.vehicle.state.loc.y, env.vehicle.state.heading))
            
            if info['path_to_dest'] is not None:
                agent.set_planner_path(info['path_to_dest'])
            if done:
                if info['status']==Status.ARRIVED:
                    succ_record.append(1)
                else:
                    succ_record.append(0)

        reward_record.append(total_reward)
        last_record = {"traj": traj_points, "map": map_snap, "status": info['status'], "case_id": env.map.case_id, "episode": i}
        if succ_record[-1] == 1:
            success_record = last_record
        succ_rate_case[env.map.case_id].append(succ_record[-1])
        if step_num < 200:
            path_length_record[env.map.case_id].append(path_length)
        reward_case[env.map.case_id].append(reward_record[-1])
        if multi_level:
            succ_rate_level[env.map.map_level].append(succ_record[-1])
            if step_num < 200:
                path_length_level[env.map.map_level].append(path_length)
            step_num_level[env.map.map_level].append(step_num)
        if info['status']==Status.OUTBOUND:
            step_record[env.map.case_id].append(200)
        else:
            step_record[env.map.case_id].append(step_num)
        if succ_record[-1] == 1:
            success_step_record.append(step_num)
        eval_record.append({'case_id':env.map.case_id,
                            'status':info['status'],
                            'step_num':step_num,
                            'reward':total_reward,
                            'path_length':path_length,
                            })
        traj_records.append(last_record)

    print('#'*15)
    print('EVALUATE RESULT:')
    print('success rate: ', np.mean(succ_record))
    print('average reward: ', np.mean(reward_record))
    print('-'*10)
    print('success rate per case: ')
    case_ids = [int(k) for k in succ_rate_case.keys()]
    case_ids.sort()
    if len(case_ids) < 10:
        print('-'*10)
        print('average reward per case: ')
        for k in case_ids:
            env.reset(k)
            print('case %s (%s) :'%(k,get_map_level(env.map.start, env.map.dest, env.map.obstacles))\
                , np.mean(succ_rate_case[k]))
        for k in case_ids:
            print('case %s :'%k, np.mean(reward_case[k]), np.mean(step_record[k]), '+-(%s)'%np.std(step_record[k]))

    if multi_level:
        print('success rate per level: ')
        for k in succ_rate_level.keys():
            print('%s (case num %s):'%(k, len(succ_rate_level[k])) + '%s '%np.mean(succ_rate_level[k]))
    
    if log_path is not None:
        def plot_time_ratio(node_list):
            max_node = TOLERANT_TIME
            raw_len = len(node_list)
            filtered_node_list = []
            for n in node_list:
                if n != max_node:
                    filtered_node_list.append(n)
            filtered_node_list.sort()
            if len(filtered_node_list) == 0:
                return
            ratio_list = [i/raw_len for i in range(1,len(filtered_node_list)+1)]
            x = np.array(filtered_node_list, dtype=float)
            y = np.array(ratio_list, dtype=float)
            if len(x) >= 5:
                # light smoothing: short moving-average window
                win = max(3, min(9, (len(x)//4)*2 + 1))  # odd window
                kernel = np.ones(win, dtype=float)/win
                y_pad = np.pad(y, (win//2, win//2), mode="edge")
                y_smooth = np.convolve(y_pad, kernel, mode="valid")
                plt.plot(x, y_smooth, color="#1E90FF", lw=2)
            else:
                plt.plot(x, y, color="#1E90FF", lw=2)
            plt.xlabel('Search node')
            plt.ylabel('Accumulate success rate')
            fig = plt.gcf()
            fig.savefig(log_path+'/success_rate.png')
            plt.close()
        all_step_record = []
        for k in step_record.keys():
            all_step_record.extend(step_record[k])
        plot_time_ratio(all_step_record)

        # save a smoothed trajectory visualization (single default)
        traj_to_draw = success_record if success_record is not None else last_record
        if traj_to_draw is not None:
            _draw_scene(plt.figure(figsize=(4, 4)).add_subplot(111), env, traj_to_draw["traj"],
                        os.path.join(log_path, 'traj_vis.png'), map_data=traj_to_draw["map"])

        # save multiple random trajectories for variety
        pool = [r for r in traj_records if r['traj']]
        success_pool = [r for r in pool if r['status'] == Status.ARRIVED]
        draw_pool = success_pool if len(success_pool) > 0 else pool
        sample_n = min(6, len(draw_pool))
        if sample_n > 0:
            sampled = random.sample(draw_pool, sample_n)
            for rec in sampled:
                fname = f"traj_vis_ep{rec['episode']}_case{rec['case_id']}.png"
                _draw_scene(plt.figure(figsize=(4, 4)).add_subplot(111), env, rec['traj'],
                            os.path.join(log_path, fname), map_data=rec["map"])

        # save eval result
        f_record = open(log_path+'/record.data', 'wb')
        pickle.dump(eval_record, f_record)
        f_record.close()

        f_record_txt = open(log_path+'/result.txt', 'w', newline='')
        f_record_txt.write('success rate: %s\n'%np.mean(succ_record))
        f_record_txt.write('step num: %s '%np.mean(success_step_record)+'+-(%s)\n'%np.std(success_step_record))
        if multi_level:
            f_record_txt.write('\n')
            for k in succ_rate_level.keys():
                f_record_txt.write('%s (case num %s):'%(k, len(succ_rate_level[k])) + '%s \n'%np.mean(succ_rate_level[k]))
                f_record_txt.write('step num: %s '%np.mean(step_num_level[k])+'+-(%s)\n'%np.std(step_num_level[k]))
                f_record_txt.write('path length: %s '%np.mean(path_length_level[k])+'+-(%s)\n'%np.std(path_length_level[k]))
        if len(case_ids) < 10:
            for k in case_ids:
                f_record_txt.write('\ncase %s : '%k + 'success rate: %s \n'%np.mean(succ_rate_case[k]))
                f_record_txt.write('step num: %s '%np.mean(step_record[k])+'+-(%s)\n'%np.std(step_record[k]))
                f_record_txt.write('path length: %s '%np.mean(path_length_record[k])+'+-(%s)\n'%np.std(path_length_record[k]))
        f_record_txt.close()
    
    return np.mean(succ_record)