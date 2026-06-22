import numpy as np
from typing import Tuple
from scipy.interpolate import CubicSpline


class TIntersectionGeometry:
    """
    双车道T型交叉口几何结构

    坐标系: 交叉口中心为原点

    水平路段: y ∈ [-wb/2, +wb/2], x ∈ [-L/2, +L/2]
      上车道(→): y = +wb/4    下车道(←): y = -wb/4

    下方主路: x ∈ [-wm/2, +wm/2], y ∈ [-B, +wb/2]  (B=bottom_length)
      左车道(↑): x = -wm/4    右车道(↓): x = +wm/4
    """

    def __init__(self, road_width_main: float, road_width_branch: float,
                 road_length: float, bottom_length: float = 20.0):
        self.w_main = road_width_main  # 16m
        self.w_branch = road_width_branch  # 10m
        self.length = road_length  # 80m
        self.bottom_length = bottom_length  # 20m

        # 车道中心线位置
        self.lane_h_right = -self.w_branch / 4  # -2.5 下车道(→)
        self.lane_h_left = self.w_branch / 4  # +2.5 上车道(←)
        self.lane_v_up = -self.w_main / 4  # -3.5 左车道(↑)
        self.lane_v_down = self.w_main / 4  # +3.5 右车道(↓)

        # 车道宽度
        self.lane_width_h = self.w_branch / 2  # 5m
        self.lane_width_v = self.w_main / 2  # 8m

        # 三个端口: 每个端口有进出两条车道
        # 进=从该端口出发, 出=以该端口为目标
        self.ports = {
            0: {  # 左端
                'spawn_pos': np.array([-self.length / 2, self.lane_h_right]),
                'spawn_heading': 0.0,  # →
                'goal_pos': np.array([-self.length / 2, self.lane_h_left]),
                'name': 'left'
            },
            1: {  # 右端
                'spawn_pos': np.array([self.length / 2, self.lane_h_left]),
                'spawn_heading': np.pi,  # ←
                'goal_pos': np.array([self.length / 2, self.lane_h_right]),
                'name': 'right'
            },
            2: {  # 下端
                'spawn_pos': np.array([self.lane_v_up, -self.bottom_length]),
                'spawn_heading': np.pi / 2,  # ↑
                'goal_pos': np.array([self.lane_v_down, -self.bottom_length]),
                'name': 'bottom'
            },
        }

    def get_spawn_position(self, port_id: int,
                           noise: float = 0.0) -> Tuple[np.ndarray, float]:
        """获取端口的出发位置和朝向（在正确车道上）"""
        port = self.ports[port_id]
        pos = port['spawn_pos'].copy()
        # 在车道内加微小随机偏移
        if port_id in [0, 1]:
            pos[1] += noise * self.lane_width_h * 0.15
        else:
            pos[0] += noise * self.lane_width_v * 0.15
        return pos, port['spawn_heading']

    def get_goal_position(self, port_id: int,
                          noise: float = 0.0) -> np.ndarray:
        """获取端口的目标位置（在正确车道上）"""
        port = self.ports[port_id]
        pos = port['goal_pos'].copy()
        if port_id in [0, 1]:
            pos[1] += noise * self.lane_width_h * 0.15
        else:
            pos[0] += noise * self.lane_width_v * 0.15
        return pos

    def is_in_road(self, pos: np.ndarray) -> bool:
        x, y = pos[0], pos[1]
        margin = 1.5
        # 水平路段
        if abs(y) <= self.w_branch / 2 + margin:
            if abs(x) <= self.length / 2 + margin:
                return True
        # 下方主路（只到-bottom_length）
        if abs(x) <= self.w_main / 2 + margin:
            if -self.bottom_length - margin <= y <= self.w_branch / 2 + margin:
                return True
        return False

    def get_road_boundary_distance(self, pos: np.ndarray) -> float:
        if not self.is_in_road(pos):
            return -1.0
        x, y = pos[0], pos[1]
        dists = []
        # 判断所在区域
        in_horizontal = abs(y) <= self.w_branch / 2 and abs(x) <= self.length / 2
        in_bottom = (abs(x) <= self.w_main / 2 and
                     -self.bottom_length <= y <= self.w_branch / 2)
        in_intersection = (abs(x) <= self.w_main / 2 and
                           abs(y) <= self.w_branch / 2)

        if in_intersection:
            dists.append(self.w_main / 2 - abs(x))
            dists.append(self.w_branch / 2 - abs(y))
        elif in_horizontal and not in_intersection:
            dists.append(self.w_branch / 2 - abs(y))
        elif in_bottom and not in_intersection:
            dists.append(self.w_main / 2 - abs(x))
            dists.append(y + self.bottom_length)

        return min(dists) if dists else 0.0

    def get_lane_center(self, pos: np.ndarray) -> Tuple[float, str]:
        """获取最近车道中心位置和名称"""
        x, y = pos[0], pos[1]
        lanes = [
            (abs(y - self.lane_h_right), self.lane_h_right, 'h_right'),
            (abs(y - self.lane_h_left), self.lane_h_left, 'h_left'),
            (abs(x - self.lane_v_up), self.lane_v_up, 'v_up'),
            (abs(x - self.lane_v_down), self.lane_v_down, 'v_down'),
        ]
        lanes.sort(key=lambda t: t[0])
        return lanes[0][1], lanes[0][2]


class PathPlanner:
    """车道感知路径规划器"""

    def __init__(self, geometry: TIntersectionGeometry,
                 path_resolution: float = 1.0,
                 num_path_points: int = 80):
        self.geo = geometry
        self.num_points = num_path_points

    def plan_path(self, start_pos, start_heading, goal_pos,
                  start_port, goal_port):
        waypoints = self._generate_waypoints(start_pos, goal_pos,
                                             start_port, goal_port)
        path_xy = self._smooth_path(waypoints)
        path_xy = self._clamp_to_road(path_xy)
        path = self._compute_path_attributes(path_xy)
        return path

    def _generate_waypoints(self, start, goal, s_port, g_port):
        """根据起终端口和车道规则生成路径关键点"""
        geo = self.geo
        # 车道中心线
        hr = geo.lane_h_right  # +2.5 (→)
        hl = geo.lane_h_left  # -2.5 (←)
        vu = geo.lane_v_up  # -3.5 (↑)
        vd = geo.lane_v_down  # +3.5 (↓)
        # 交叉口边界
        wm2 = geo.w_main / 2  # 7
        wb2 = geo.w_branch / 2  # 5
        L2 = geo.length / 2  # 40
        B = geo.bottom_length  # 20

        wps = [start.copy()]

        if s_port == 0 and g_port == 1:
            # 左→右: 上车道直行
            wps.extend([
                np.array([-20, hr]),
                np.array([0, hr]),
                np.array([20, hr]),
            ])

        elif s_port == 1 and g_port == 0:
            # 右→左: 下车道直行
            wps.extend([
                np.array([20, hl]),
                np.array([0, hl]),
                np.array([-20, hl]),
            ])

        elif s_port == 0 and g_port == 2:
            # 左→下: 在上车道行驶，右转进下行车道
            wps.extend([
                np.array([-15, hr]),
                np.array([-wm2 + 1, hr]),  # 交叉口入口
                np.array([-1, hr - 1]),  # 开始转弯
                np.array([vd - 1, 0]),  # 转弯中
                np.array([vd, -wb2 + 1]),  # 进入下方路段
                np.array([vd, -B * 0.5]),
            ])

        elif s_port == 2 and g_port == 1:
            # 下→右: 在上行车道行驶，右转进右行车道
            wps.extend([
                np.array([vu, -B * 0.5]),
                np.array([vu, -wb2 + 1]),  # 接近交叉口
                np.array([vu + 1, 0]),  # 开始转弯
                np.array([1, hr - 1]),  # 转弯中
                np.array([wm2 - 1, hr]),  # 进入水平路段
                np.array([20, hr]),
            ])

        elif s_port == 2 and g_port == 0:
            # 下→左: 在上行车道行驶，左转进左行车道
            wps.extend([
                np.array([vu, -B * 0.5]),
                np.array([vu, -wb2 + 1]),  # 接近交叉口
                np.array([vu, 0]),  # 交叉口内
                np.array([vu - 2, hl + 1]),  # 开始左转
                np.array([-wm2 - 1, hl]),  # 进入水平路段
                np.array([-20, hl]),
            ])

        elif s_port == 1 and g_port == 2:
            # 右→下: 在下车道行驶，左转进下行车道
            wps.extend([
                np.array([20, hl]),
                np.array([wm2 + 1, hl]),  # 接近交叉口
                np.array([vd + 2, hl]),  # 交叉口内
                np.array([vd, -1]),  # 左转
                np.array([vd, -wb2 - 1]),  # 进入下方路段
                np.array([vd, -B * 0.5]),
            ])

        else:
            wps.append(np.array([0, 0]))

        wps.append(goal.copy())
        return np.array(wps)

    def _smooth_path(self, waypoints):
        dists = np.zeros(len(waypoints))
        for i in range(1, len(waypoints)):
            dists[i] = dists[i - 1] + np.linalg.norm(waypoints[i] - waypoints[i - 1])
        if dists[-1] < 1e-3:
            return np.tile(waypoints[0], (self.num_points, 1))
        t = dists / dists[-1]
        cs_x = CubicSpline(t, waypoints[:, 0], bc_type='clamped')
        cs_y = CubicSpline(t, waypoints[:, 1], bc_type='clamped')
        t_fine = np.linspace(0, 1, self.num_points)
        return np.column_stack([cs_x(t_fine), cs_y(t_fine)])

    def _clamp_to_road(self, path_xy):
        """将路径裁剪到道路边界内"""
        wm2 = self.geo.w_main / 2
        wb2 = self.geo.w_branch / 2
        B = self.geo.bottom_length
        margin = 0.5

        for i in range(len(path_xy)):
            x, y = path_xy[i]
            if y >= -wb2:
                # 水平路段区域
                y = np.clip(y, -wb2 + margin, wb2 - margin)
            if y < -wb2:
                # 下方主路
                x = np.clip(x, -wm2 + margin, wm2 - margin)
                y = np.clip(y, -B + margin, -wb2 + wm2)
            # 交叉口区域 x也要限制
            if abs(y) <= wb2 and abs(x) > self.geo.length / 2:
                pass  # 在水平路段，x可以大
            elif y < -wb2:
                x = np.clip(x, -wm2 + margin, wm2 - margin)

            path_xy[i] = [x, y]
        return path_xy

    def _compute_path_attributes(self, path_xy):
        n = len(path_xy)
        headings = np.zeros(n)
        curvatures = np.zeros(n)
        cum_dist = np.zeros(n)

        for i in range(n):
            if i < n - 1:
                diff = path_xy[i + 1] - path_xy[i]
                headings[i] = np.arctan2(diff[1], diff[0])
            else:
                headings[i] = headings[i - 1]
            if i > 0:
                cum_dist[i] = cum_dist[i - 1] + np.linalg.norm(
                    path_xy[i] - path_xy[i - 1])

        for i in range(1, n - 1):
            ds = np.linalg.norm(path_xy[i + 1] - path_xy[i - 1]) + 1e-6
            dh = headings[i + 1] - headings[i - 1]
            while dh > np.pi:
                dh -= 2 * np.pi
            while dh < -np.pi:
                dh += 2 * np.pi
            curvatures[i] = dh / ds

        return np.column_stack([path_xy, headings, curvatures, cum_dist])
