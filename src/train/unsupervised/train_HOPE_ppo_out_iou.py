import sys
import os
_SRC_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)
import time
import os
import json
import re
from shutil import copyfile
import argparse
import multiprocessing as mp
from collections import OrderedDict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.tensorboard import SummaryWriter
from shapely.geometry import Polygon
from gym import Wrapper

from model.agent.ppo_agent import PPOAgent as PPO
from model.agent.parking_agent import ParkingAgent
from env.car_parking_base import CarParking
from env.env_wrapper import action_rescale, observation_rescale
from env.vehicle import VALID_SPEED,Status
from evaluation.eval_utils import eval
from configs import *


def str2bool(value):
    if isinstance(value, bool):
        return value
    value_lower = value.lower()
    if value_lower in ("yes", "true", "t", "y", "1"):
        return True
    if value_lower in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def _default_env_candidates():
    candidates = [8, 16, 32, 48, 64, 72, 88, 104, 128]
    return candidates


def _parse_env_candidates(value):
    if value is None:
        return _default_env_candidates()
    items = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        items.append(int(part))
    items = [n for n in items if n > 0]
    if not items:
        return _default_env_candidates()
    return sorted(set(items))


def _parse_float_list(value, default):
    if value is None:
        return list(default)
    items = []
    for part in str(value).split(","):
        part = part.strip()
        if not part:
            continue
        items.append(float(part))
    return items if items else list(default)


def _benchmark_num_envs(env_kwargs, wrapper_kwargs, candidates, warmup_steps, steps_per_env):
    results = []
    for n in candidates:
        if n == 1:
            envs = _SingleEnvAdapter(ParkOutIoUWrapper(CarParking(**env_kwargs), **wrapper_kwargs))
        else:
            envs = OutIoUSubprocVecEnv(env_kwargs, wrapper_kwargs, n, headless=True)
        obs_list = envs.reset()
        total_steps = 0
        start = None
        for step_idx in range(warmup_steps + steps_per_env):
            actions = []
            for _ in range(n):
                steer = np.random.uniform(VALID_STEER[0], VALID_STEER[1])
                speed = np.random.uniform(VALID_SPEED[0], VALID_SPEED[1])
                actions.append(np.array([steer, speed], dtype=np.float32))
            obs_list, _, dones, _ = envs.step(actions)
            for i, done in enumerate(dones):
                if done:
                    obs_list[i] = envs.reset_at(i)
            if step_idx == warmup_steps:
                start = time.time()
                total_steps = 0
            total_steps += n
        duration = max(time.time() - start, 1e-6)
        steps_per_sec = total_steps / duration
        results.append((n, steps_per_sec))
        envs.close()
    results.sort(key=lambda x: x[1], reverse=True)
    return results


def _load_resume_episode(log_dir):
    if not log_dir:
        return None
    state_path = os.path.join(log_dir, "train_state.json")
    if not os.path.exists(state_path):
        return None
    try:
        with open(state_path, "r") as f:
            data = json.load(f)
        if "next_episode" in data:
            return int(data["next_episode"])
        if "last_episode" in data:
            return int(data["last_episode"]) + 1
    except (OSError, ValueError, TypeError):
        return None
    return None


def _infer_resume_episode_from_ckpt(ckpt_path):
    if not ckpt_path:
        return None
    name = os.path.basename(ckpt_path)
    match = re.search(r"_(\d+)\.pt$", name)
    if not match:
        return None
    return int(match.group(1)) + 1


def _save_resume_state(log_dir, next_episode):
    if not log_dir:
        return
    state_path = os.path.join(log_dir, "train_state.json")
    payload = {
        "next_episode": int(next_episode),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
    }
    with open(state_path, "w") as f:
        json.dump(payload, f)


def _safe_mean(values, default=0.0):
    if values is None:
        return default
    try:
        if len(values) == 0:
            return default
    except TypeError:
        return float(np.mean(values))
    return float(np.mean(values))


def _normalize_stage_thresholds(thresholds, success_threshold):
    values = [float(v) for v in thresholds if 0.0 < float(v) <= 1.0]
    values.append(float(success_threshold))
    values = sorted(set(values), reverse=True)
    return values


class ParkOutIoUWrapper(Wrapper):
    def __init__(
        self,
        env: CarParking,
        iou_success_threshold: float = 0.15,
        iou_stage_thresholds=None,
        iou_delta_reward_scale: float = 8.0,
        iou_stage_bonus: float = 0.25,
        iou_reward_weight: float = 8.0,
        max_step: int = 100,
        disable_rs: bool = True,
    ):
        super().__init__(env)
        self.action_func = action_rescale
        self.obs_func = observation_rescale
        self.observation_shape = {k: self.env.observation_space[k].shape for k in self.env.observation_space}
        if "img" in self.observation_shape:
            w, h, c = self.observation_shape["img"]
            self.observation_shape["img"] = (c, w, h)

        self.iou_success_threshold = float(iou_success_threshold)
        self.iou_stage_thresholds = _normalize_stage_thresholds(
            iou_stage_thresholds if iou_stage_thresholds is not None else [0.80, 0.60, 0.40, 0.25, 0.15],
            self.iou_success_threshold,
        )
        self.iou_delta_reward_scale = float(iou_delta_reward_scale)
        self.iou_stage_bonus = float(iou_stage_bonus)
        self.iou_reward_weight = float(iou_reward_weight)
        self.max_step = int(max_step)
        self.disable_rs = bool(disable_rs)

        self._step_count = 0
        self._start_slot_poly = None
        self._prev_start_slot_iou = None
        self._crossed_stage_thresholds = set()
        if self.disable_rs:
            self._disable_rs_path()

    def _disable_rs_path(self):
        self.env.find_rs_path = lambda *_args, **_kwargs: None

    def _start_slot_iou(self) -> float:
        if self._start_slot_poly is None:
            return 0.0
        vehicle_box = Polygon(self.env.vehicle.box)
        inter = vehicle_box.intersection(self._start_slot_poly).area
        union = vehicle_box.union(self._start_slot_poly).area
        if union <= 1e-8:
            return 0.0
        return float(inter / union)

    def _calc_iou_depart_reward(self, prev_iou: float, curr_iou: float) -> float:
        reward = max(0.0, prev_iou - curr_iou) * self.iou_delta_reward_scale
        for th in self.iou_stage_thresholds:
            if th in self._crossed_stage_thresholds:
                continue
            if prev_iou >= th and curr_iou < th:
                self._crossed_stage_thresholds.add(th)
                reward += self.iou_stage_bonus
        return float(reward)

    def _build_reward_info(self, reward_info_raw, iou_depart_reward):
        reward_info = OrderedDict()
        for key in REWARD_WEIGHT.keys():
            reward_info[key] = float(reward_info_raw.get(key, 0.0))
        reward_info["rs_dist_reward"] = 0.0
        reward_info["iou_depart_reward"] = float(iou_depart_reward)
        return reward_info

    def _shape_reward(self, status, reward_info):
        if status == Status.CONTINUE:
            reward = 0.0
            for key in REWARD_WEIGHT.keys():
                reward += REWARD_WEIGHT[key] * reward_info[key]
            reward += self.iou_reward_weight * reward_info["iou_depart_reward"]
        elif status == Status.OUTBOUND:
            reward = OUTBOUND_PENALTY
        elif status == Status.OUTTIME:
            reward = OUTTIME_PENALTY
        elif status == Status.ARRIVED:
            reward = ARRIVE_REWARD
        elif status == Status.COLLIDED:
            reward = COLLISION_PENALTY
        else:
            reward = 0.0
        return float(reward * REWARD_RATIO)

    def step(self, action=None):
        if action is None:
            return self.obs_func(self.env.step()[0])

        action = self.action_func(action, self.env.action_space)
        obs_raw, reward_info_raw, status_raw, info_raw = self.env.step(action)
        self._step_count += 1
        curr_iou = self._start_slot_iou()
        prev_iou = curr_iou if self._prev_start_slot_iou is None else self._prev_start_slot_iou
        iou_depart_reward = self._calc_iou_depart_reward(prev_iou, curr_iou)

        status = status_raw
        if status == Status.CONTINUE:
            if self._step_count > 0 and curr_iou < self.iou_success_threshold:
                status = Status.ARRIVED
            elif self._step_count >= self.max_step:
                status = Status.OUTTIME

        reward_info = self._build_reward_info(reward_info_raw, iou_depart_reward)
        reward = self._shape_reward(status, reward_info)

        info = OrderedDict(info_raw)
        info["reward_info"] = reward_info
        info["status"] = status
        info["path_to_dest"] = None
        info["start_slot_iou"] = float(curr_iou)
        info["iou_success_threshold"] = float(self.iou_success_threshold)
        info["iou_depart_reward"] = float(iou_depart_reward)

        self._prev_start_slot_iou = curr_iou
        done = False if status == Status.CONTINUE else True
        return self.obs_func(obs_raw), reward, done, info

    def reset(self, *args):
        obs = self.env.reset(*args)
        if self.disable_rs:
            self._disable_rs_path()
        self._step_count = 0
        self._crossed_stage_thresholds = set()
        self._start_slot_poly = Polygon(self.env.map.start_box)
        self._prev_start_slot_iou = self._start_slot_iou()
        return self.obs_func(obs)


def _worker_out_iou(remote, parent_remote, config, env_index):
    parent_remote.close()
    if config.get("headless"):
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

    env_kwargs = dict(config["env_kwargs"])
    env_kwargs["env_index"] = env_index
    wrapper_kwargs = dict(config["wrapper_kwargs"])
    env = ParkOutIoUWrapper(CarParking(**env_kwargs), **wrapper_kwargs)
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "reset":
                if data is None:
                    obs = env.reset()
                else:
                    obs = env.reset(*data)
                remote.send(obs)
            elif cmd == "step":
                obs, reward, done, info = env.step(data)
                remote.send((obs, reward, done, info))
            elif cmd == "close":
                env.close()
                remote.close()
                break
            else:
                raise RuntimeError("Unknown command: %s" % cmd)
    except KeyboardInterrupt:
        pass


class OutIoUSubprocVecEnv:
    def __init__(self, env_kwargs, wrapper_kwargs, num_envs, headless=True, start_method=None):
        self.num_envs = num_envs
        if start_method is None:
            start_method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
        self.ctx = mp.get_context(start_method)
        self.remotes, self.work_remotes = zip(*[self.ctx.Pipe() for _ in range(num_envs)])
        self.ps = []
        config = {"env_kwargs": env_kwargs, "wrapper_kwargs": wrapper_kwargs, "headless": headless}
        for env_index, (work_remote, remote) in enumerate(zip(self.work_remotes, self.remotes)):
            process = self.ctx.Process(
                target=_worker_out_iou,
                args=(work_remote, remote, config, env_index),
                daemon=True,
            )
            process.start()
            work_remote.close()
            self.ps.append(process)

    def reset(self, reset_args_list=None):
        if reset_args_list is not None and len(reset_args_list) != self.num_envs:
            raise ValueError("reset_args_list length must match num_envs")
        for i, remote in enumerate(self.remotes):
            args = None if reset_args_list is None else reset_args_list[i]
            remote.send(("reset", args))
        return [remote.recv() for remote in self.remotes]

    def reset_at(self, index, *args):
        self.remotes[index].send(("reset", args))
        return self.remotes[index].recv()

    def step(self, actions):
        if len(actions) != self.num_envs:
            raise ValueError("actions length must match num_envs")
        for remote, action in zip(self.remotes, actions):
            remote.send(("step", action))
        results = [remote.recv() for remote in self.remotes]
        obs, rewards, dones, infos = zip(*results)
        return list(obs), list(rewards), list(dones), list(infos)

    def close(self):
        for remote in self.remotes:
            remote.send(("close", None))
        for process in self.ps:
            process.join()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class _SingleEnvAdapter:
    def __init__(self, env):
        self.env = env
        self.num_envs = 1

    def reset(self, reset_args_list=None):
        args = None if reset_args_list is None else reset_args_list[0]
        if args is None:
            obs = self.env.reset()
        else:
            obs = self.env.reset(*args)
        return [obs]

    def reset_at(self, index, *args):
        if index != 0:
            raise IndexError("SingleEnvAdapter only supports index 0")
        return self.env.reset(*args)

    def step(self, actions):
        obs, reward, done, info = self.env.step(actions[0])
        return [obs], [reward], [done], [info]

    def close(self):
        self.env.close()


class SceneChoose():
    def __init__(self) -> None:
        if USE_DLP:
            self.scene_types = {
                0: 'Normal',
                1: 'Complex',
                2: 'Extrem',
                3: 'dlp',
            }
            self.target_success_rate = np.array([0.95, 0.95, 0.9, 0.99])
        else:
            self.scene_types = {
                0: 'Normal',
                1: 'Complex',
                2: 'Extrem',
            }
            self.target_success_rate = np.array([0.95, 0.95, 0.9])
        self.success_record = {}
        for scene_name in self.scene_types:
            self.success_record[scene_name] = []
        self.scene_record = []
        self.history_horizon = 200
        
        
    def choose_case(self,):
        if len(self.scene_record) < self.history_horizon:
            scene_chosen = self._choose_case_uniform()
        else:
            if np.random.random() > 0.5:
                scene_chosen = self._choose_case_worst_perform()
            else:
                scene_chosen = self._choose_case_uniform()
        self.scene_record.append(scene_chosen)
        return self.scene_types[scene_chosen]
    
    def update_success_record(self, success:int):
        self.success_record[self.scene_record[-1]].append(success)

    def update_success_record_by_scene(self, scene_name: str, success: int):
        for scene_id, name in self.scene_types.items():
            if name == scene_name:
                self.success_record[scene_id].append(success)
                return
        raise ValueError("Unknown scene name: %s" % scene_name)

    def _choose_case_uniform(self,):
        case_count = np.zeros(len(self.scene_types))
        for i in range(min(len(self.scene_record), self.history_horizon)):
            scene_id = self.scene_record[-(i+1)]
            case_count[scene_id] += 1
        return np.argmin(case_count)
    
    def _choose_case_worst_perform(self,):
        success_rate = []
        for i in self.success_record.keys():
            idx = int(i)
            recent_success_record = self.success_record[idx][-min(250, len(self.success_record[idx])):]
            if len(recent_success_record) == 0:
                return self._choose_case_uniform()
            success_rate.append(np.sum(recent_success_record) / len(recent_success_record))
        fail_rate = self.target_success_rate - np.array(success_rate)
        fail_rate = np.clip(fail_rate, 0.01, 1)
        total = np.sum(fail_rate)
        if not np.isfinite(total) or total <= 0:
            return self._choose_case_uniform()
        fail_rate = fail_rate / total
        return np.random.choice(np.arange(len(fail_rate)), p=fail_rate)

class DlpCaseChoose():
    def __init__(self) -> None:
        self.dlp_case_num = 248
        self.case_record = []
        self.case_success_rate = {}
        for i in range(self.dlp_case_num):
            self.case_success_rate[str(i)] = []
        self.horizon = 500
    
    def choose_case(self,):
        if np.random.random()<0.2 or len(self.case_record)<self.horizon:
            return np.random.randint(0, self.dlp_case_num)
        success_rate = []
        for i in range(self.dlp_case_num):
            idx = str(i)
            if len(self.case_success_rate[idx]) <= 1:
                success_rate.append(0)
            else:
                recent_success_record = self.case_success_rate[idx][-min(10, len(self.case_success_rate[idx])):]
                success_rate.append(np.sum(recent_success_record)/len(recent_success_record))
        fail_rate = 1-np.array(success_rate)
        fail_rate = np.clip(fail_rate, 0.005, 1)
        fail_rate = fail_rate/np.sum(fail_rate)
        return np.random.choice(np.arange(len(fail_rate)), p=fail_rate)
    
    def update_success_record(self, success:int, case_id:int):
        self.case_success_rate[str(case_id)].append(success)
        self.case_record.append(case_id)
        

if __name__=="__main__":
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--agent_ckpt', type=str, default=None) # './model/ckpt/PPO.pt'
    parser.add_argument('--img_ckpt', type=str, default='./model/ckpt/autoencoder.pt')
    parser.add_argument('--train_episode', type=int, default=100000)
    parser.add_argument('--eval_episode', type=int, default=2000)
    parser.add_argument('--verbose', type=str2bool, nargs='?', const=True, default=True)
    parser.add_argument('--visualize', type=str2bool, nargs='?', const=True, default=True)
    parser.add_argument('--reverse_mode', type=str2bool, nargs='?', const=True, default=True)
    parser.add_argument('--max_step', type=int, default=100)
    parser.add_argument('--iou_success_threshold', type=float, default=0.15)
    parser.add_argument('--iou_stage_thresholds', type=str, default="0.8,0.6,0.4,0.25,0.15")
    parser.add_argument('--iou_delta_reward_scale', type=float, default=8.0)
    parser.add_argument('--iou_stage_bonus', type=float, default=0.25)
    parser.add_argument('--iou_reward_weight', type=float, default=8.0)
    parser.add_argument('--disable_rs', type=str2bool, nargs='?', const=True, default=True)
    parser.add_argument('--num_envs', type=int, default=1)
    parser.add_argument('--auto_num_envs', type=str2bool, nargs='?', const=True, default=False)
    parser.add_argument('--auto_envs', type=str, default=None)
    parser.add_argument('--auto_warmup', type=int, default=50)
    parser.add_argument('--auto_steps', type=int, default=200)
    parser.add_argument('--log_dir', type=str, default=None)
    parser.add_argument('--resume_episode', type=int, default=None)
    parser.add_argument('--critic_only', type=str2bool, nargs='?', const=True, default=False)
    parser.add_argument('--behavior', type=str, default='policy', choices=['policy', 'random'])
    args = parser.parse_args()

    verbose = args.verbose
    critic_only = args.critic_only
    behavior = args.behavior
    reverse_mode = bool(args.reverse_mode)
    if not reverse_mode:
        print("reverse_mode is forced to True for park-out IoU training.")
        reverse_mode = True

    iou_stage_thresholds = _parse_float_list(
        args.iou_stage_thresholds,
        [0.98, 0.95, 0.90, args.iou_success_threshold],
    )
    wrapper_kwargs = {
        "iou_success_threshold": args.iou_success_threshold,
        "iou_stage_thresholds": iou_stage_thresholds,
        "iou_delta_reward_scale": args.iou_delta_reward_scale,
        "iou_stage_bonus": args.iou_stage_bonus,
        "iou_reward_weight": args.iou_reward_weight,
        "max_step": args.max_step,
        "disable_rs": args.disable_rs,
    }
    # Keep RS-related reward term disabled to avoid RS distance computation.
    REWARD_WEIGHT["rs_dist_reward"] = 0.0

    num_envs = max(1, args.num_envs)
    if args.auto_num_envs:
        candidates = _parse_env_candidates(args.auto_envs)
        bench_env_kwargs = {
            "render_mode": "rgb_array",
            "fps": 0,
            "verbose": False,
            "use_lidar_observation": USE_LIDAR,
            "use_img_observation": USE_IMG,
            "use_action_mask": USE_ACTION_MASK,
            "use_global_img": USE_GLOBAL_IMG,
            "use_pose_observation": USE_POSE,
            "reverse_mode": reverse_mode,
        }
        results = _benchmark_num_envs(
            bench_env_kwargs,
            wrapper_kwargs,
            candidates,
            warmup_steps=args.auto_warmup,
            steps_per_env=args.auto_steps,
        )
        num_envs = results[0][0]
        print("auto_num_envs results (steps/sec):", results)
        print("auto_num_envs selected:", num_envs)
    visualize = args.visualize and num_envs == 1

    render_mode = None if visualize else "rgb_array"
    env_index = 0 if num_envs == 1 else "main"
    env_kwargs = {
        "render_mode": render_mode,
        "fps": FPS if visualize else 0,
        "verbose": verbose,
        "use_lidar_observation": USE_LIDAR,
        "use_img_observation": USE_IMG,
        "use_action_mask": USE_ACTION_MASK,
        "use_global_img": USE_GLOBAL_IMG,
        "use_pose_observation": USE_POSE,
        "reverse_mode": reverse_mode,
        "env_index": env_index,
    }
    env = ParkOutIoUWrapper(CarParking(**env_kwargs), **wrapper_kwargs)
    if num_envs == 1:
        envs = _SingleEnvAdapter(env)
    else:
        envs = OutIoUSubprocVecEnv(env_kwargs, wrapper_kwargs, num_envs, headless=True)
    if critic_only:
        print("critic_only enabled: actor will not be updated.")
        if behavior == "random":
            print("behavior policy: random actions for data collection.")
    scene_chooser = SceneChoose()
    dlp_case_chooser = DlpCaseChoose() if USE_DLP else None

    # the path to log and save model
    relative_path = '.'
    if args.log_dir:
        save_path = args.log_dir
    else:
        current_time = time.localtime()
        timestamp = time.strftime("%Y%m%d_%H%M%S", current_time)
        save_path = relative_path+'/log/exp/ppo_out_iou_%s/' % timestamp
    os.makedirs(save_path, exist_ok=True)
    resume_episode = args.resume_episode
    if resume_episode is None:
        resume_episode = _load_resume_episode(save_path)
    if resume_episode is None:
        resume_episode = _infer_resume_episode_from_ckpt(args.agent_ckpt)
    if resume_episode is None:
        resume_episode = 0
    max_episode = resume_episode + args.train_episode
    if resume_episode > 0:
        print("Resume training from episode %s, target %s" % (resume_episode, max_episode))
    writer = SummaryWriter(save_path)
    # configs log
    copyfile(os.path.join(os.path.dirname(__file__), '..', '..', 'configs.py'),
             os.path.join(save_path, 'configs.txt'))
    with open(os.path.join(save_path, 'configs.txt'), 'a') as f_cfg:
        f_cfg.write("\n# park-out iou training overrides\n")
        f_cfg.write("reverse_mode=%s\n" % reverse_mode)
        f_cfg.write("max_step=%s\n" % args.max_step)
        f_cfg.write("iou_success_threshold=%s\n" % args.iou_success_threshold)
        f_cfg.write("iou_stage_thresholds=%s\n" % ",".join([str(v) for v in iou_stage_thresholds]))
        f_cfg.write("iou_delta_reward_scale=%s\n" % args.iou_delta_reward_scale)
        f_cfg.write("iou_stage_bonus=%s\n" % args.iou_stage_bonus)
        f_cfg.write("iou_reward_weight=%s\n" % args.iou_reward_weight)
        f_cfg.write("disable_rs=%s\n" % args.disable_rs)
    print("You can track the training process by command 'tensorboard --log-dir %s'" % save_path)

    seed = SEED
    # env.seed(seed)
    env.action_space.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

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

    rl_agent = PPO(configs)
    checkpoint_path = args.agent_ckpt
    if checkpoint_path is not None:
        rl_agent.load(checkpoint_path, params_only=True)
        print('load pre-trained model!')
    img_encoder_checkpoint =  args.img_ckpt if USE_IMG else None
    if img_encoder_checkpoint is not None and os.path.exists(img_encoder_checkpoint):
        rl_agent.load_img_encoder(img_encoder_checkpoint, require_grad=UPDATE_IMG_ENCODE)
    else:
        print('not load img encoder')

    parking_agents = [ParkingAgent(rl_agent, planner=None) for _ in range(num_envs)]

    reward_list = []
    reward_per_state_list = []
    reward_info_list = []
    case_id_list = []
    status_list = []
    succ_record = []
    episode_time_list = []
    best_success_rate = [0 for _ in range(len(scene_chooser.scene_types))]

    def sample_case():
        scene = scene_chooser.choose_case()
        if scene == 'dlp' and dlp_case_chooser is not None:
            case_id = dlp_case_chooser.choose_case()
        else:
            case_id = None
        return scene, case_id

    reward_info_keys = list(REWARD_WEIGHT.keys()) + ["iou_depart_reward"]
    reward_info_dim = len(reward_info_keys)
    episode_rewards = [0.0 for _ in range(num_envs)]
    episode_steps = [0 for _ in range(num_envs)]
    reward_info_sums = [np.zeros(reward_info_dim) for _ in range(num_envs)]
    episode_start_times = [time.time() for _ in range(num_envs)]
    scene_for_env = []
    case_id_for_env = []
    reset_args_list = []
    for i in range(num_envs):
        scene, case_id = sample_case()
        scene_for_env.append(scene)
        case_id_for_env.append(case_id)
        reset_args_list.append((case_id, None, scene))
        parking_agents[i].reset()
    obs_list = envs.reset(reset_args_list)

    episode_idx = resume_episode
    while episode_idx < max_episode:
        actions = []
        log_probs = []
        for i in range(num_envs):
            if critic_only and behavior == "random":
                action = env.action_space.sample()
                log_prob = np.zeros_like(action, dtype=np.float32)
            else:
                action, log_prob = parking_agents[i].choose_action(obs_list[i])
            actions.append(action)
            log_probs.append(log_prob)

        next_obs_list, rewards, dones, infos = envs.step(actions)

        for i in range(num_envs):
            episode_steps[i] += 1
            episode_rewards[i] += rewards[i]
            reward_per_state_list.append(rewards[i])
            reward_values = [infos[i]['reward_info'].get(k, 0.0) for k in reward_info_keys]
            reward_info_sums[i] += np.array(reward_values)
            parking_agents[i].push_memory(
                (obs_list[i], actions[i], rewards[i], dones[i], log_probs[i], next_obs_list[i])
            )

            if dones[i]:
                episode_duration = time.time() - episode_start_times[i]
                episode_time_list.append(episode_duration)
                success = 1 if infos[i]['status'] == Status.ARRIVED else 0
                succ_record.append(success)
                status_list.append(infos[i]['status'].name)
                scene_chooser.update_success_record_by_scene(scene_for_env[i], success)
                if scene_for_env[i] == 'dlp' and dlp_case_chooser is not None:
                    dlp_case_chooser.update_success_record(success, case_id_for_env[i])

                writer.add_scalar("total_reward", episode_rewards[i], episode_idx)
                writer.add_scalar("avg_reward", np.mean(reward_per_state_list[-1000:]), episode_idx)
                writer.add_scalar(
                    "action_std0",
                    parking_agents[0].log_std.detach().cpu().numpy().reshape(-1)[0],
                    episode_idx,
                )
                writer.add_scalar(
                    "action_std1",
                    parking_agents[0].log_std.detach().cpu().numpy().reshape(-1)[1],
                    episode_idx,
                )
                for type_id in scene_chooser.scene_types:
                    recent_success = scene_chooser.success_record[type_id][-100:]
                    writer.add_scalar(
                        "success_rate_%s" % scene_chooser.scene_types[type_id],
                        _safe_mean(recent_success, default=0.0),
                        episode_idx,
                    )
                writer.add_scalar("step_num", episode_steps[i], episode_idx)

                reward_list.append(episode_rewards[i])
                reward_info = np.round(reward_info_sums[i], 2)
                reward_info_list.append(list(reward_info))
                case_id_list.append(case_id_for_env[i])

                if verbose and episode_idx % 10 == 0 and episode_idx > 0:
                    overall_success_rate = np.mean(succ_record) if succ_record else 0.0
                    recent_success_rate = np.mean(succ_record[-200:]) if succ_record else 0.0
                    print(
                        'success rate: %s / %s (overall %.3f, last200 %.3f)' % (
                            np.sum(succ_record),
                            len(succ_record),
                            overall_success_rate,
                            recent_success_rate,
                        )
                    )
                    print(parking_agents[0].log_std.detach().cpu().numpy().reshape(-1))
                    print(
                        "episode:%s  average reward:%s  episode_time:%.2fs" % (
                            episode_idx,
                            np.mean(reward_list[-50:]),
                            episode_time_list[-1] if episode_time_list else 0.0,
                        )
                    )
                    actor_losses = parking_agents[0].actor_loss_list[-100:]
                    critic_losses = parking_agents[0].critic_loss_list[-100:]
                    print(
                        _safe_mean(actor_losses, default=float("nan")),
                        _safe_mean(critic_losses, default=float("nan")),
                    )
                    print(", ".join(reward_info_keys))
                    tail_len = min(
                        10,
                        len(reward_list),
                        len(case_id_list),
                        len(status_list),
                        len(succ_record),
                        len(reward_info_list),
                    )
                    for j in range(tail_len):
                        idx = -tail_len + j
                        print(
                            case_id_list[idx],
                            reward_list[idx],
                            status_list[idx],
                            'succ=%s' % succ_record[idx],
                            reward_info_list[idx],
                        )
                    print("")

                success_rates = []
                for scene_id in range(len(scene_chooser.scene_types)):
                    success_rates.append(
                        _safe_mean(scene_chooser.success_record[scene_id][-100:], default=0.0)
                    )
                if episode_idx > 100 and all(
                    rate >= best_success_rate[i] for i, rate in enumerate(success_rates)
                ):
                    raw_best_success_rate = np.array(success_rates)
                    best_success_rate = list(
                        np.minimum(raw_best_success_rate, scene_chooser.target_success_rate)
                    )
                    parking_agents[0].save("%s/PPO_best.pt" % (save_path),params_only=True)
                    f_best_log = open(save_path+'best.txt', 'w')
                    f_best_log.write(
                        'epoch: %s, success rate: %s' % (
                            episode_idx + 1,
                            " ".join(["%.3f" % r for r in raw_best_success_rate]),
                        )
                    )
                    f_best_log.close()
                if (episode_idx+1) % 2000 == 0:
                    parking_agents[0].save("%s/PPO2_%s.pt" % (save_path, episode_idx),params_only=True)

                if verbose and episode_idx % 20 == 0:
                    episodes = [j for j in range(len(reward_list))]
                    mean_reward = [np.mean(reward_list[max(0,j-50):j+1]) for j in range(len(reward_list))]
                    plt.plot(episodes,reward_list)
                    plt.plot(episodes,mean_reward)
                    plt.xlabel('episodes')
                    plt.ylabel('reward')
                    f = plt.gcf()
                    f.savefig('%s/reward.png'%save_path)
                    f.clear()

                episode_idx += 1
                _save_resume_state(save_path, episode_idx)
                if episode_idx >= max_episode:
                    break

                scene, case_id = sample_case()
                scene_for_env[i] = scene
                case_id_for_env[i] = case_id
                obs_list[i] = envs.reset_at(i, case_id, None, scene)
                parking_agents[i].reset()
                episode_rewards[i] = 0.0
                episode_steps[i] = 0
                reward_info_sums[i] = np.zeros(reward_info_dim)
                episode_start_times[i] = time.time()
            else:
                obs_list[i] = next_obs_list[i]

        if len(parking_agents[0].memory) >= parking_agents[0].configs.batch_size:
            if verbose:
                print("Updating the agent.")
            actor_loss, critic_loss = parking_agents[0].update(critic_only=critic_only)
            writer.add_scalar("actor_loss", actor_loss, episode_idx)
            writer.add_scalar("critic_loss", critic_loss, episode_idx)

    envs.close()

    # evaluation
    eval_env_kwargs = {
        "render_mode": "rgb_array",
        "fps": 0,
        "verbose": verbose,
        "use_lidar_observation": USE_LIDAR,
        "use_img_observation": USE_IMG,
        "use_action_mask": USE_ACTION_MASK,
        "use_global_img": USE_GLOBAL_IMG,
        "use_pose_observation": USE_POSE,
        "reverse_mode": reverse_mode,
    }
    eval_env = ParkOutIoUWrapper(CarParking(**eval_env_kwargs), **wrapper_kwargs)
    eval_agent = ParkingAgent(rl_agent, planner=None)
    eval_episode = args.eval_episode
    choose_action = True
    with torch.no_grad():
        if USE_DLP:
            # eval on dlp
            eval_env.set_level('dlp')
            log_path = save_path+'/dlp'
            if not os.path.exists(log_path):
                os.makedirs(log_path)
            eval(eval_env, eval_agent, episode=eval_episode, log_path=log_path, post_proc_action=choose_action)
        
        # eval on extreme
        eval_env.set_level('Extrem')
        log_path = save_path+'/extreme'
        if not os.path.exists(log_path):
            os.makedirs(log_path)
        eval(eval_env, eval_agent, episode=eval_episode, log_path=log_path, post_proc_action=choose_action)
        
        # eval on complex
        eval_env.set_level('Complex')
        log_path = save_path+'/complex'
        if not os.path.exists(log_path):
            os.makedirs(log_path)
        eval(eval_env, eval_agent, episode=eval_episode, log_path=log_path, post_proc_action=choose_action)
        
        # eval on normalize
        eval_env.set_level('Normal')
        log_path = save_path+'/normalize'
        if not os.path.exists(log_path):
            os.makedirs(log_path)
        eval(eval_env, eval_agent, episode=eval_episode, log_path=log_path, post_proc_action=choose_action)

    eval_env.close()
