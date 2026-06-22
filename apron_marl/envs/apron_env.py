import gymnasium as gym
import numpy as np
from typing import List, Optional, Set
from envs.path_planner import TIntersectionGeometry, PathPlanner


class Vehicle:
    """路径参数化车辆"""

    def __init__(self, vid, pos, heading, speed, start_port, goal_port,
                 goal_pos, path):
        self.id = vid
        self.start_port = start_port
        self.goal_port = goal_port
        self.goal_pos = goal_pos.copy()
        self.path = path.copy()
        self.total_path_length = path[-1, 4]

        self.path_distance = 0.0
        self.prev_path_distance = 0.0
        self.speed = speed
        self.lateral_offset = 0.0
        self.pos = pos.copy()
        self.heading = heading
        self.prev_pos = pos.copy()
        self.path_index = 0

        self.active = True
        self.reached_goal = False
        self.collided = False
        self.steps_alive = 0
        self.min_neighbor_dist = float('inf')
        self.prev_speed_action = 0.0
        self.prev_lateral_action = 0.0
        self._cur_speed_action = 0.0
        self._cur_lateral_action = 0.0

        # 预计算到交叉口的路径距离
        center = np.array([0.0, 0.0])
        min_d = float('inf')
        self.dist_to_intersection = self.total_path_length / 2  # 默认值
        for i in range(len(self.path)):
            d = np.linalg.norm(self.path[i, :2] - center)
            if d < min_d:
                min_d = d
                self.dist_to_intersection = self.path[i, 4]

    def update(self, speed_action, lateral_action, dt, max_speed):
        self.prev_pos = self.pos.copy()
        self.prev_path_distance = self.path_distance
        self.prev_speed_action = getattr(self, '_cur_speed_action', 0.0)
        self.prev_lateral_action = getattr(self, '_cur_lateral_action', 0.0)
        self._cur_speed_action = speed_action
        self._cur_lateral_action = lateral_action

        min_speed = 1.0
        target_speed = min_speed + (speed_action + 1.0) / 2.0 * (max_speed - min_speed)

        max_accel = 4.0
        speed_diff = np.clip(target_speed - self.speed,
                             -max_accel * dt, max_accel * dt)
        self.speed = np.clip(self.speed + speed_diff, min_speed, max_speed)

        self.path_distance += self.speed * dt
        self.path_distance = np.clip(self.path_distance, 0, self.total_path_length)

        max_lateral = 2.5
        target_lateral = lateral_action * max_lateral
        self.lateral_offset += np.clip(target_lateral - self.lateral_offset, -2.0 * dt, 2.0 * dt)

        base_pos, heading = self._interpolate_path(self.path_distance)
        perp = np.array([-np.sin(heading), np.cos(heading)])
        self.pos = base_pos + self.lateral_offset * perp
        self.heading = heading

        self.path_index = int(np.clip(
            np.searchsorted(self.path[:, 4], self.path_distance),
            0, len(self.path) - 1))
        self.steps_alive += 1

    def _interpolate_path(self, distance):
        cum = self.path[:, 4]
        distance = np.clip(distance, 0, cum[-1])
        idx = np.clip(np.searchsorted(cum, distance), 1, len(self.path) - 1)
        d0, d1 = cum[idx - 1], cum[idx]
        t = (distance - d0) / (d1 - d0 + 1e-8)
        t = np.clip(t, 0, 1)
        pos = self.path[idx - 1, :2] * (1 - t) + self.path[idx, :2] * t
        h0, h1 = self.path[idx - 1, 2], self.path[idx, 2]
        dh = h1 - h0
        while dh > np.pi:
            dh -= 2 * np.pi
        while dh < -np.pi:
            dh += 2 * np.pi
        heading = h0 + t * dh
        return pos, heading

    def get_progress(self):
        return self.path_distance / max(self.total_path_length, 1e-6)

    def get_eta_to_intersection(self):
        """预计到达交叉口的时间(秒)"""
        remaining = self.dist_to_intersection - self.path_distance
        if remaining <= 0:
            return 0.0
        return remaining / max(self.speed, 0.1)


class ApronIntersectionEnv(gym.Env):
    """T型机坪交叉口多智能体环境"""

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.max_num_agents = args.max_num_agents
        self.dt = args.dt
        self.max_speed = args.max_speed
        self.episode_length = args.episode_length
        self.collision_dist = args.collision_dist
        self.safety_margin = args.safety_margin
        self.spawn_interval = args.spawn_interval
        self.max_spawn = args.max_spawn_agents
        self.min_agents = args.min_agents

        self.geometry = TIntersectionGeometry(
            args.road_width_main, args.road_width_branch,
            args.road_length, getattr(args, 'bottom_length', 20.0))
        self.planner = PathPlanner(
            self.geometry, args.path_resolution, args.num_path_points)

        self.vehicles: List[Optional[Vehicle]] = [None] * self.max_num_agents
        self.step_count = 0
        self.next_vehicle_id = 0

        # 预定义一组典型冲突场景
        self.scenarios = self._build_scenarios()

        # 观测维度
        self.N_neighbor = min(6, self.max_num_agents - 1)
        self.ego_dim = 6       # speed, progress, lateral, curvature, eta_intersection, heading
        self.neighbor_dim = 5 * self.N_neighbor  # dx, dy, dspeed, dist, neighbor_progress
        self.goal_dim = 1
        self.active_dim = 1
        self.obs_dim = self.ego_dim + self.neighbor_dim + self.goal_dim + self.active_dim

        self.global_dim = self.max_num_agents * 5 + self.max_num_agents
        self.share_obs_dim = self.obs_dim + self.global_dim

        args.obs_dim = self.obs_dim
        args.share_obs_dim = self.share_obs_dim

        self.action_space = gym.spaces.Box(
            low=np.array([-1.0, -1.0]), high=np.array([1.0, 1.0]),
            dtype=np.float32)

    def _build_scenarios(self):
        """每个端口最多1辆车，保证不初始碰撞"""
        scenarios = [
            [(0, 1), (1, 0), (2, 0)],     # 三方交汇
            [(0, 2), (1, 0), (2, 1)],     # 全部转弯
            [(0, 1), (2, 0)],             # 直行+左转
            [(1, 0), (2, 1)],             # 直行+右转
            [(0, 2), (1, 2)],             # 两车都往下
            [(0, 1), (1, 2), (2, 0)],     # 循环冲突
        ]
        return scenarios

    def reset(self):
        self.vehicles = [None] * self.max_num_agents
        self.step_count = 0
        self.next_vehicle_id = 0
        self._episode_info = {
            'collisions': 0,
            'goals_reached': 0,
            'total_spawned': 0,
            'completed_travel_times': [],
            'collision_ids': [],
            'goal_ids': [],
        }

        # 初始生成：随机选场景的一部分
        scenario = self.scenarios[np.random.randint(len(self.scenarios))]
        n = min(len(scenario), self.min_agents)
        for i, (s_port, g_port) in enumerate(scenario[:n]):
            self._try_spawn(slot=i, start_port=s_port, goal_port=g_port)

        self._episode_info['total_spawned'] = n

        obs = self._get_all_obs()
        share_obs = self._get_all_share_obs(obs)
        active_mask = self._get_active_mask()
        return obs, share_obs, active_mask

    def step(self, actions):
        self.step_count += 1
        rewards = np.zeros((self.max_num_agents, 1), dtype=np.float32)
        dones = np.zeros((self.max_num_agents, 1), dtype=np.float32)

        # 1. 执行动作
        for i, v in enumerate(self.vehicles):
            if v is not None and v.active:
                v.update(float(actions[i, 0]), float(actions[i, 1]),
                         self.dt, self.max_speed)

        # 2. 邻居距离
        self._compute_neighbor_distances()

        # 3. 检测事件
        collision_set = self._check_collisions()
        goal_set = self._check_goals()
        oob_set = self._check_out_of_bounds()

        # 4. 奖励
        for i, v in enumerate(self.vehicles):
            if v is not None and v.active:
                rewards[i, 0] = self._compute_reward(
                    v, i, collision_set, goal_set, oob_set)

        # 5. 处理终止
        for i in goal_set:
            v = self.vehicles[i]
            if v is not None and v.active:
                v.reached_goal = True
                v.active = False
                dones[i, 0] = 1.0
                self._episode_info['goals_reached'] += 1
                self._episode_info['completed_travel_times'].append(v.steps_alive)
                self._episode_info['goal_ids'].append(v.id)

        for i in collision_set:
            v = self.vehicles[i]
            if v is not None and v.active:
                v.collided = True
                v.active = False
                dones[i, 0] = 1.0
                self._episode_info['collisions'] += 1
                self._episode_info['collision_ids'].append(v.id)

        for i in oob_set:
            v = self.vehicles[i]
            if v is not None and v.active:
                v.active = False
                dones[i, 0] = 1.0

        # 6. 清理已终止车辆的slot（释放给新车）
        for i, v in enumerate(self.vehicles):
            if v is not None and not v.active:
                self.vehicles[i] = None

        # 7. 动态生成新车
        if self.step_count % self.spawn_interval == 0:
            active_count = sum(1 for v in self.vehicles if v is not None and v.active)
            if active_count < self.max_num_agents - 2:
                n_new = np.random.randint(1, self.max_spawn + 1)
                for _ in range(n_new):
                    self._try_spawn()

        # 8. episode结束
        episode_done = self.step_count >= self.episode_length
        if episode_done:
            dones[:] = 1.0

        obs = self._get_all_obs()
        share_obs = self._get_all_share_obs(obs)
        active_mask = self._get_active_mask()

        infos = {
            'episode_info': self._episode_info.copy(),
            'episode_done': episode_done,
            'safety_costs': np.zeros((self.max_num_agents, 1), dtype=np.float32),
        }
        return obs, share_obs, rewards, dones, active_mask, infos

    def _try_spawn(self, slot=None, start_port=None, goal_port=None):
        """生成车辆, 不指定参数则自动随机选择"""
        # 找slot
        if slot is None:
            for i in range(self.max_num_agents):
                if self.vehicles[i] is None:
                    slot = i
                    break
            if slot is None:
                return False

        # 选端口
        if start_port is None:
            start_port = np.random.choice([0, 1, 2])
        if goal_port is None:
            goal_port = np.random.choice([p for p in [0, 1, 2] if p != start_port])

        noise = np.random.uniform(-0.5, 0.5)
        pos, heading = self.geometry.get_spawn_position(start_port, noise)

        # 防碰撞
        for v in self.vehicles:
            if v is not None and v.active:
                if np.linalg.norm(pos - v.pos) < self.collision_dist * 3:
                    return False

        goal_pos = self.geometry.get_goal_position(goal_port, noise)
        path = self.planner.plan_path(pos, heading, goal_pos, start_port, goal_port)

        self.vehicles[slot] = Vehicle(
            self.next_vehicle_id, pos, heading,
            np.random.uniform(2.0, 4.0),
            start_port, goal_port, goal_pos, path)
        self.next_vehicle_id += 1
        self._episode_info['total_spawned'] += 1
        return True

    def _compute_neighbor_distances(self):
        active = [(i, v) for i, v in enumerate(self.vehicles)
                  if v is not None and v.active]
        for _, v in active:
            v.min_neighbor_dist = float('inf')
        for a in range(len(active)):
            for b in range(a + 1, len(active)):
                d = float(np.linalg.norm(active[a][1].pos - active[b][1].pos))
                active[a][1].min_neighbor_dist = min(active[a][1].min_neighbor_dist, d)
                active[b][1].min_neighbor_dist = min(active[b][1].min_neighbor_dist, d)

    def _check_collisions(self) -> Set[int]:
        collided = set()
        active = [(i, v) for i, v in enumerate(self.vehicles)
                  if v is not None and v.active]
        for a in range(len(active)):
            for b in range(a + 1, len(active)):
                if np.linalg.norm(active[a][1].pos - active[b][1].pos) < self.collision_dist:
                    collided.add(active[a][0])
                    collided.add(active[b][0])
        return collided

    def _check_goals(self) -> Set[int]:
        reached = set()
        for i, v in enumerate(self.vehicles):
            if v is not None and v.active:
                if v.get_progress() >= 0.90:
                    reached.add(i)
        return reached

    def _check_out_of_bounds(self) -> Set[int]:
        oob = set()
        for i, v in enumerate(self.vehicles):
            if v is not None and v.active:
                if not self.geometry.is_in_road(v.pos):
                    oob.add(i)
        return oob

    # ====================================
    #    奖励函数
    # ====================================
    def _compute_reward(self, v: Vehicle, idx: int,
                        collisions: Set[int], goals: Set[int],
                        oob: Set[int]) -> float:
        """
        多目标平衡奖励函数

        稀疏奖励：终止事件（到达/碰撞/出界）
        稠密奖励：进度 + 速度调节 + 安全距离 + 横向偏离 + 操控平滑 + 时间

        设计原则：
        - 无威胁时快速通行是最优（进度奖励 + 低速惩罚）
        - 有威胁时减速让行是最优（安全奖励 > 进度损失）
        - 横向保持在路径中心
        - 控制量平滑变化
        """

        # ============================================================
        #  稀疏奖励（终止事件，立即返回）
        # ============================================================
        if idx in collisions:
            return -100.0

        if idx in goals:
            # 基础到达奖励 + 效率奖励（越快到越多）
            time_ratio = v.steps_alive / self.episode_length
            return 25.0 + 5.0 * max(1.0 - time_ratio, 0)

        if idx in oob:
            return -15.0

        # ============================================================
        #  稠密奖励（每步计算）
        # ============================================================
        reward = 0.0

        # ---- 1. 进度奖励 [0, +0.20] ----
        # 沿路径前进越多越好，直接与速度挂钩
        delta_dist = v.path_distance - v.prev_path_distance
        r_progress = 8.0 * delta_dist / v.total_path_length
        # max_speed=8, dt=0.2 → delta=1.6 → 8*1.6/80=0.16
        # min_speed=1, dt=0.2 → delta=0.2 → 8*0.2/80=0.02
        reward += r_progress

        # ---- 2. 速度调节 [-0.15, +0.05] ----
        # 核心：无威胁时鼓励高速，有威胁时鼓励减速
        speed_ratio = v.speed / self.max_speed
        has_threat = v.min_neighbor_dist < self.safety_margin

        if has_threat:
            # 有威胁时：低速得正奖励（主动让行）
            if speed_ratio < 0.4:
                r_speed = 0.05  # 减速让行奖励
            else:
                r_speed = -0.10  # 有威胁还快速→冒险惩罚
        else:
            # 无威胁时：高速得正奖励
            if speed_ratio > 0.5:
                r_speed = 0.05  # 正常通行奖励
            elif speed_ratio < 0.3:
                r_speed = -0.15  # 无故低速重罚
            else:
                r_speed = 0.0  # 中等速度中性
        reward += r_speed

        # ---- 3. 安全距离 [-2.0, 0] ----
        # 非线性：远处几乎无罚，近处急剧增大
        if v.min_neighbor_dist < self.safety_margin:
            danger = 1.0 - v.min_neighbor_dist / self.safety_margin
            r_safety = -3.0 * danger ** 2
            # d=safety_margin: 0
            # d=safety/2:     -0.5
            # d=safety/4:     -1.125
            # d=0:            -2.0
        else:
            r_safety = 0.0
        reward += r_safety

        # ---- 4. 横向偏离 [-0.15, 0] ----
        # 偏离路径中心越远惩罚越大
        max_lateral = 1.5
        lat_ratio = abs(v.lateral_offset) / max_lateral
        r_lateral = -0.15 * lat_ratio ** 2
        # offset=0:   0
        # offset=0.75: -0.0375
        # offset=1.5:  -0.15
        reward += r_lateral

        # ---- 5. 操控平滑性 [-0.10, 0] ----
        # 惩罚动作的急剧变化（减少抖动）
        speed_jerk = abs(v._cur_speed_action - v.prev_speed_action)
        lateral_jerk = abs(v._cur_lateral_action - v.prev_lateral_action)
        r_smooth = -0.05 * (speed_jerk ** 2 + lateral_jerk ** 2)
        # 两个动作都突变2.0时: -0.05*(4+4) = -0.40 → clamp
        r_smooth = max(r_smooth, -0.10)
        reward += r_smooth

        # ---- 6. 时间惩罚 [-0.02] ----
        reward -= 0.02

        return float(reward)
    # ====================================
    #    观测
    # ====================================

    def _get_single_obs(self, idx: int) -> np.ndarray:
        obs = np.zeros(self.obs_dim, dtype=np.float32)
        v = self.vehicles[idx]
        if v is None or not v.active:
            return obs

        p = 0
        # 自身 (6)
        obs[p] = v.speed / self.max_speed
        obs[p + 1] = v.get_progress()
        obs[p + 2] = v.lateral_offset / 2.5
        cur_idx = min(v.path_index, len(v.path) - 1)
        obs[p + 3] = v.path[cur_idx, 3] * 5.0  # curvature
        obs[p + 4] = np.clip(v.get_eta_to_intersection() / 10.0, 0, 2)  # ETA
        obs[p + 5] = np.sin(v.heading)
        p += self.ego_dim

        # 邻居 (N × 5)
        neighbors = []
        for j, vj in enumerate(self.vehicles):
            if j != idx and vj is not None and vj.active:
                dist = np.linalg.norm(v.pos - vj.pos)
                neighbors.append((dist, vj))
        neighbors.sort(key=lambda x: x[0])

        for k in range(self.N_neighbor):
            base = p + k * 5
            if k < len(neighbors):
                dist, vj = neighbors[k]
                obs[base] = (vj.pos[0] - v.pos[0]) / 30.0
                obs[base + 1] = (vj.pos[1] - v.pos[1]) / 30.0
                obs[base + 2] = (vj.speed - v.speed) / self.max_speed
                obs[base + 3] = np.clip(dist / self.safety_margin, 0, 3)
                obs[base + 4] = vj.get_progress()
        p += self.neighbor_dim

        # 目标 (1)
        obs[p] = 1.0 - v.get_progress()
        p += self.goal_dim

        # 活跃 (1)
        obs[p] = 1.0
        return obs

    def _get_all_obs(self):
        obs = np.zeros((self.max_num_agents, self.obs_dim), dtype=np.float32)
        for i in range(self.max_num_agents):
            obs[i] = self._get_single_obs(i)
        return obs

    def _get_global_state(self):
        state = np.zeros(self.global_dim, dtype=np.float32)
        for i, v in enumerate(self.vehicles):
            if v is not None and v.active:
                b = i * 5
                state[b] = v.pos[0] / (self.geometry.length / 2)
                state[b + 1] = v.pos[1] / (self.geometry.length / 2)
                state[b + 2] = v.speed / self.max_speed
                state[b + 3] = v.get_progress()
                state[b + 4] = np.clip(v.get_eta_to_intersection() / 10.0, 0, 2)
                state[self.max_num_agents * 5 + i] = 1.0
        return state

    def _get_all_share_obs(self, obs):
        gs = self._get_global_state()
        so = np.zeros((self.max_num_agents, self.share_obs_dim), dtype=np.float32)
        for i in range(self.max_num_agents):
            so[i] = np.concatenate([obs[i], gs])
        return so

    def _get_active_mask(self):
        m = np.zeros((self.max_num_agents, 1), dtype=np.float32)
        for i, v in enumerate(self.vehicles):
            if v is not None and v.active:
                m[i, 0] = 1.0
        return m

    def get_vehicle_states(self):
        states = []
        for v in self.vehicles:
            if v is not None:
                states.append({
                    'id': v.id, 'pos': v.pos.copy(),
                    'heading': v.heading, 'speed': v.speed,
                    'active': v.active, 'path': v.path.copy(),
                    'path_index': v.path_index,
                    'reached_goal': v.reached_goal,
                    'collided': v.collided,
                    'goal_pos': v.goal_pos.copy(),
                    'start_port': v.start_port, 'goal_port': v.goal_port,
                })
            else:
                states.append(None)
        return states

    def seed(self, s=None):
        np.random.seed(s)
