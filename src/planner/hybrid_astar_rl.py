import heapq
import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import pygame

from env.vehicle import State
from env.reeds_shepp import calc_optimal_path
from configs import (
    NUM_STEP,
    STEP_LENGTH,
    VALID_SPEED,
    VALID_STEER,
    REWARD_WEIGHT,
    RS_MAX_DIST,
    WHEEL_BASE,
    WIN_W,
    WIN_H,
    BG_COLOR,
)


def _wrap_angle(theta: float) -> float:
    return math.atan2(math.sin(theta), math.cos(theta))


def _angle_diff(a: float, b: float) -> float:
    return abs(_wrap_angle(a - b))


@dataclass(order=True)
class _PrioritizedNode:
    priority: float
    count: int
    node: "Node" = field(compare=False)


@dataclass
class Node:
    x: float
    y: float
    yaw: float
    g: float
    h: float
    parent: Optional["Node"] = None
    traj_from_parent: Optional[List[Tuple[float, float, float]]] = None
    steer: float = 0.0
    speed: float = 0.0

    @property
    def f(self) -> float:
        return self.g + self.h

    def key(self, xy_res: float, yaw_res: float) -> Tuple[int, int, int]:
        ix = int(round(self.x / xy_res))
        iy = int(round(self.y / xy_res))
        iyaw = int(round(_wrap_angle(self.yaw) / yaw_res))
        return ix, iy, iyaw


class HybridAStarRLPlanner:
    def __init__(
        self,
        env,
        agent=None,
        xy_res: float = 0.5,
        yaw_res: float = math.radians(15),
        goal_tolerance: float = 1.0,
        yaw_tolerance: float = math.radians(20),
        max_iter: int = 20000,
        rs_dist: float = RS_MAX_DIST,
        h_weight: float = 1.0,
        record_search: bool = False,
        record_limit: int = 50000,
        speed_list: Optional[List[float]] = None,
    ) -> None:
        self.env = env
        self.agent = agent
        self.xy_res = xy_res
        self.yaw_res = yaw_res
        self.goal_tolerance = goal_tolerance
        self.yaw_tolerance = yaw_tolerance
        self.max_iter = max_iter
        self.rs_dist = rs_dist
        self.h_weight = h_weight
        self._surface = None
        self.record_search = record_search
        self.record_limit = record_limit
        self.speed_list = None
        if speed_list:
            # store as positive magnitudes
            self.speed_list = [abs(s) for s in speed_list if abs(s) > 1e-6]
            self.speed_list = sorted(set(self.speed_list), reverse=True)
        self._reset_records()

        if not pygame.get_init():
            pygame.init()

    def plan(self, start: State, goal: State) -> Optional[List[Tuple[float, float, float]]]:
        open_heap: List[_PrioritizedNode] = []
        closed = {}
        counter = 0
        self._reset_records()

        h0 = self._heuristic(start)
        start_node = Node(start.loc.x, start.loc.y, start.heading, g=0.0, h=h0)
        heapq.heappush(open_heap, _PrioritizedNode(start_node.f, counter, start_node))
        counter += 1

        iter_count = 0
        while open_heap and iter_count < self.max_iter:
            current = heapq.heappop(open_heap).node
            iter_count += 1
            self._record_expand(current)

            key = current.key(self.xy_res, self.yaw_res)
            if key in closed and closed[key] <= current.g:
                continue
            closed[key] = current.g

            if self._is_goal(current, goal):
                return self._reconstruct_path(current)

            rs_node = self._try_rs_connect(current, goal)
            if rs_node is not None:
                return self._reconstruct_path(rs_node)

            for action in self._motion_set():
                next_state, traj = self._simulate(current, action)
                if not traj:
                    continue
                if not self.env.is_traj_valid(traj):
                    continue

                cost = self._edge_cost(current, action, traj)
                g = current.g + cost
                h = self._heuristic(State([next_state[0], next_state[1], next_state[2], 0, 0]))
                node = Node(
                    next_state[0],
                    next_state[1],
                    next_state[2],
                    g=g,
                    h=h,
                    parent=current,
                    traj_from_parent=traj,
                    steer=action[0],
                    speed=action[1],
                )
                self._record_edge(current, node)
                heapq.heappush(open_heap, _PrioritizedNode(node.f, counter, node))
                counter += 1

        return None

    def _motion_set(self):
        # discrete_actions already in configs
        from configs import discrete_actions, VALID_STEER, PRECISION, VALID_SPEED
        if not self.speed_list:
            return discrete_actions
        steers = np.arange(
            VALID_STEER[-1],
            -(VALID_STEER[-1] + VALID_STEER[-1] / PRECISION),
            -VALID_STEER[-1] / PRECISION,
        )
        actions = []
        for v in self.speed_list:
            v = np.clip(v, VALID_SPEED[0], VALID_SPEED[1])
            if v <= 0:
                continue
            for s in steers:
                actions.append([float(s), float(v)])
        for v in self.speed_list:
            v = np.clip(v, VALID_SPEED[0], VALID_SPEED[1])
            if v <= 0:
                continue
            for s in steers:
                actions.append([float(s), float(-v)])
        return actions if actions else discrete_actions

    def _simulate(self, node: Node, action: List[float]):
        x, y, yaw = node.x, node.y, node.yaw
        temp_state = State([x, y, yaw, 0, 0])
        traj = []
        for _ in range(NUM_STEP):
            temp_state = self.env.vehicle.kinetic_model.step(temp_state, action, step_time=1)
            traj.append((temp_state.loc.x, temp_state.loc.y, temp_state.heading))
        return (temp_state.loc.x, temp_state.loc.y, temp_state.heading), traj

    def _edge_cost(self, node: Node, action: List[float], traj: List[Tuple[float, float, float]]):
        path_len = 0.0
        if len(traj) >= 2:
            pts = np.array(traj)
            diffs = pts[1:, :2] - pts[:-1, :2]
            path_len = float(np.sum(np.linalg.norm(diffs, axis=1)))
        else:
            path_len = 0.0

        reverse_cost = path_len if action[1] < -1e-3 else 0.0
        steer_cost = abs(action[0])
        steer_change_cost = abs(action[0] - node.steer)
        gear_switch_cost = 1.0 if (node.speed * action[1] < -1e-3) else 0.0

        # convert reward weights (negative) to positive costs (fallback if keys absent)
        w_path = abs(REWARD_WEIGHT.get("path_len_cost", 1.0))
        w_reverse = abs(REWARD_WEIGHT.get("reverse_cost", 1.0))
        w_steer = abs(REWARD_WEIGHT.get("steer_cost", 0.0))
        w_steer_change = abs(REWARD_WEIGHT.get("steer_change_cost", 0.0))
        w_gear = abs(REWARD_WEIGHT.get("gear_switch_cost", 0.0))
        cost = 0.0
        cost += w_path * path_len
        cost += w_reverse * reverse_cost
        cost += w_steer * steer_cost
        cost += w_steer_change * steer_change_cost
        cost += w_gear * gear_switch_cost
        return cost

    def _heuristic(self, state: State) -> float:
        if self.agent is None:
            return self._rs_heuristic(state)
        obs = self._build_obs(state)
        h = self.agent.get_cost_to_go(obs)
        if not np.isfinite(h):
            return self._rs_heuristic(state)
        return self.h_weight * h

    def _rs_heuristic(self, state: State) -> float:
        radius = math.tan(VALID_STEER[-1]) / WHEEL_BASE
        try:
            path = calc_optimal_path(
                state.loc.x,
                state.loc.y,
                state.heading,
                self.env.map.dest.loc.x,
                self.env.map.dest.loc.y,
                self.env.map.dest.heading,
                radius,
                0.2,
            )
            return path.L
        except Exception:
            return float("inf")

    def _rs_cost(self, path) -> float:
        traj = list(zip(path.x, path.y, path.yaw))
        if len(traj) < 2:
            return 0.0
        pts = np.array(traj)
        diffs = pts[1:, :2] - pts[:-1, :2]
        seg_len = np.linalg.norm(diffs, axis=1)
        path_len = float(np.sum(seg_len))
        reverse_len = 0.0
        gear_switch = 0.0
        directions = np.array(path.directions) if hasattr(path, "directions") else None
        if directions is not None:
            if len(directions) == len(seg_len) + 1:
                dirs = directions[1:]
            elif len(directions) == len(seg_len):
                dirs = directions
            else:
                dirs = None
            if dirs is not None and len(dirs) == len(seg_len):
                reverse_len = float(np.sum(seg_len[dirs < 0]))
                signs = np.sign(dirs)
                signs[signs == 0] = 1
                if len(signs) >= 2:
                    gear_switch = float(np.sum(signs[1:] * signs[:-1] < 0))

        w_path = abs(REWARD_WEIGHT.get("path_len_cost", 1.0))
        w_reverse = abs(REWARD_WEIGHT.get("reverse_cost", 1.0))
        w_gear = abs(REWARD_WEIGHT.get("gear_switch_cost", 0.0))
        cost = 0.0
        cost += w_path * path_len
        cost += w_reverse * reverse_len
        cost += w_gear * gear_switch
        return cost

    def _try_rs_connect(self, node: Node, goal: State) -> Optional[Node]:
        if math.hypot(node.x - goal.loc.x, node.y - goal.loc.y) > self.rs_dist:
            return None
        radius = math.tan(VALID_STEER[-1]) / WHEEL_BASE
        try:
            path = calc_optimal_path(node.x, node.y, node.yaw, goal.loc.x, goal.loc.y, goal.heading, radius, 0.2)
        except Exception:
            return None
        traj = list(zip(path.x, path.y, path.yaw))
        if not traj:
            return None
        if not self.env.is_traj_valid(traj):
            return None
        g = node.g + self._rs_cost(path)
        goal_node = Node(goal.loc.x, goal.loc.y, goal.heading, g=g, h=0.0, parent=node, traj_from_parent=traj)
        return goal_node

    def _is_goal(self, node: Node, goal: State) -> bool:
        dist = math.hypot(node.x - goal.loc.x, node.y - goal.loc.y)
        yaw_diff = _angle_diff(node.yaw, goal.heading)
        return dist <= self.goal_tolerance and yaw_diff <= self.yaw_tolerance

    def _build_obs(self, state: State):
        env = self.env
        saved_state = env.vehicle.state
        saved_box = env.vehicle.box
        saved_traj = env.vehicle.trajectory

        env.vehicle.state = state
        env.vehicle.box = state.create_box()
        env.vehicle.trajectory = [state]

        if self._surface is None:
            self._surface = pygame.Surface((WIN_W, WIN_H), flags=pygame.SRCALPHA)
        surface = self._surface
        surface.fill(BG_COLOR)
        env._render(surface)

        obs = {"img": None, "lidar": None, "target": None, "action_mask": None, "pose": None}
        if env.use_img_observation:
            raw_img = env._get_img_observation(surface)
            obs["img"] = env._process_img_observation(raw_img)
        if env.use_lidar_observation:
            obs["lidar"] = env._get_lidar_observation()
        if env.use_action_mask:
            obs["action_mask"] = env.action_filter.get_steps(obs["lidar"])
        if env.use_pose_observation:
            obs["pose"] = env._get_pose_repr()
        obs["target"] = env._get_targt_repr()

        if obs["img"] is not None:
            obs["img"] = obs["img"].transpose((2, 0, 1))

        env.vehicle.state = saved_state
        env.vehicle.box = saved_box
        env.vehicle.trajectory = saved_traj
        return obs

    def _reconstruct_path(self, node: Node) -> List[Tuple[float, float, float]]:
        path = [(node.x, node.y, node.yaw)]
        current = node
        while current.parent is not None:
            if current.traj_from_parent:
                seg = current.traj_from_parent
                if seg:
                    path = seg[:-1] + path
            current = current.parent
        if current is not node:
            path = [(current.x, current.y, current.yaw)] + path
        return path

    def _reset_records(self):
        self._expanded = []
        self._edges = []
        self._record_truncated = False
        self.expand_count = 0
        self.edge_count = 0

    def _record_expand(self, node: Node):
        self.expand_count += 1
        if not self.record_search or self._record_truncated:
            return
        if len(self._expanded) >= self.record_limit:
            self._record_truncated = True
            return
        self._expanded.append((node.x, node.y, node.yaw, node.g, node.h))

    def _record_edge(self, parent: Node, child: Node):
        self.edge_count += 1
        if not self.record_search or self._record_truncated:
            return
        if len(self._edges) >= self.record_limit:
            self._record_truncated = True
            return
        self._edges.append((parent.x, parent.y, child.x, child.y))

    def search_records(self):
        return {
            "expanded": list(self._expanded),
            "edges": list(self._edges),
            "truncated": bool(self._record_truncated),
            "expanded_count": int(self.expand_count),
            "edge_count": int(self.edge_count),
        }
