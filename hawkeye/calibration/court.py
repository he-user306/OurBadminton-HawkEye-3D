"""标准 BWF 羽毛球场几何模型（场角右手坐标系：原点在近左下双打角）。

坐标系定义（单位：米）：
- 原点 (0, 0, 0)：近侧左下角双打外边线外沿与底线外沿交点；
- X 轴（场宽，短边）：沿近底线向右，双打外沿 [0.00, 6.10]，单打外沿 [0.46, 5.64]；
- Y 轴（场长，长边）：沿左边线向远场延伸，底线外沿 [0.00, 13.40]，球网中线 Y = 6.70；
- Z 轴（竖直向上）：地面 Z = 0.00，两根网柱顶 Z = 1.55，网中央顶 Z = 1.524。

说明：
- BWF 标准线宽为 0.04 m（40 mm），全部边线归入界内区域。
- 标定角点默认采用白色油漆线中心线交点（与人工点击或亚像素白线中心提取一致），
  同时提供名义外沿边界坐标供落点界内外判定使用。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


# BWF 官方尺寸常量（单位：米）
COURT_WIDTH_DOUBLES: float = 6.10
COURT_WIDTH_SINGLES: float = 5.18
COURT_LENGTH: float = 13.40
COURT_HALF_LENGTH: float = 6.70
LINE_WIDTH: float = 0.04
HALF_LINE: float = LINE_WIDTH * 0.5  # 0.02 m

SINGLES_INSET: float = 0.46          # (6.10 - 5.18) / 2
DOUBLES_LONG_SERVICE_INSET: float = 0.76
SHORT_SERVICE_FROM_NET: float = 1.98
NET_POST_HEIGHT: float = 1.55
NET_CENTER_HEIGHT: float = 1.524
NET_BOTTOM_HEIGHT: float = 0.79      # 标准球网下沿离地约 0.79 m（网带宽 0.76 m）
SHUTTLE_CORK_RADIUS: float = 0.0065  # 软木球头接触半径（默认 6.5 mm，兼容球头半径配置）

# 白色边线中心线 X / Y 坐标（米）
X_LEFT_DOUBLES: float = HALF_LINE                                 # 0.02
X_LEFT_SINGLES: float = SINGLES_INSET + HALF_LINE                 # 0.48
X_CENTER: float = COURT_WIDTH_DOUBLES * 0.5                       # 3.05
X_RIGHT_SINGLES: float = COURT_WIDTH_DOUBLES - SINGLES_INSET - HALF_LINE  # 5.62
X_RIGHT_DOUBLES: float = COURT_WIDTH_DOUBLES - HALF_LINE          # 6.08

Y_NEAR_BASE: float = HALF_LINE                                    # 0.02
Y_NEAR_LONG_SRV: float = DOUBLES_LONG_SERVICE_INSET - HALF_LINE   # 0.74
Y_NEAR_SHORT_SRV: float = COURT_HALF_LENGTH - SHORT_SERVICE_FROM_NET - HALF_LINE  # 4.70
Y_NET: float = COURT_HALF_LENGTH                                  # 6.70
Y_FAR_SHORT_SRV: float = COURT_HALF_LENGTH + SHORT_SERVICE_FROM_NET + HALF_LINE   # 8.70
Y_FAR_LONG_SRV: float = COURT_LENGTH - DOUBLES_LONG_SERVICE_INSET + HALF_LINE     # 12.66
Y_FAR_BASE: float = COURT_LENGTH - HALF_LINE                      # 13.38


def build_court_keypoints(use_line_center: bool = True) -> Dict[str, Tuple[float, float, float]]:
    """返回标准羽毛球场命名三维特征点字典 {name: (X, Y, Z)}。"""
    if use_line_center:
        xs = {
            "ld": X_LEFT_DOUBLES,
            "ls": X_LEFT_SINGLES,
            "c": X_CENTER,
            "rs": X_RIGHT_SINGLES,
            "rd": X_RIGHT_DOUBLES,
        }
        ys = {
            "near_base": Y_NEAR_BASE,
            "near_long": Y_NEAR_LONG_SRV,
            "near_short": Y_NEAR_SHORT_SRV,
            "net": Y_NET,
            "far_short": Y_FAR_SHORT_SRV,
            "far_long": Y_FAR_LONG_SRV,
            "far_base": Y_FAR_BASE,
        }
    else:
        xs = {
            "ld": 0.0,
            "ls": SINGLES_INSET,
            "c": X_CENTER,
            "rs": COURT_WIDTH_DOUBLES - SINGLES_INSET,
            "rd": COURT_WIDTH_DOUBLES,
        }
        ys = {
            "near_base": 0.0,
            "near_long": DOUBLES_LONG_SERVICE_INSET,
            "near_short": COURT_HALF_LENGTH - SHORT_SERVICE_FROM_NET,
            "net": COURT_HALF_LENGTH,
            "far_short": COURT_HALF_LENGTH + SHORT_SERVICE_FROM_NET,
            "far_long": COURT_LENGTH - DOUBLES_LONG_SERVICE_INSET,
            "far_base": COURT_LENGTH,
        }

    pts: Dict[str, Tuple[float, float, float]] = {}

    # 地面横向线 × 纵向线交点（Z = 0）
    x_names = [
        ("ld", "left_doubles"),
        ("ls", "left_singles"),
        ("c", "center"),
        ("rs", "right_singles"),
        ("rd", "right_doubles"),
    ]
    y_rows = [
        ("near_base", "near_base"),
        ("near_long", "near_long"),
        ("near_short", "near_short"),
        ("far_short", "far_short"),
        ("far_long", "far_long"),
        ("far_base", "far_base"),
    ]
    for yk, yname in y_rows:
        for xk, xname in x_names:
            pts[f"{yname}_{xname}"] = (xs[xk], ys[yk], 0.0)

    # 球网柱脚（Z = 0）与球网柱顶 / 网中央顶（Z = 1.55 / 1.524）
    pts["net_left_base"] = (xs["ld"], ys["net"], 0.0)
    pts["net_right_base"] = (xs["rd"], ys["net"], 0.0)
    pts["net_left_top"] = (xs["ld"], ys["net"], NET_POST_HEIGHT)
    pts["net_right_top"] = (xs["rd"], ys["net"], NET_POST_HEIGHT)
    pts["net_center_top"] = (xs["c"], ys["net"], NET_CENTER_HEIGHT)
    pts["net_left_singles_base"] = (xs["ls"], ys["net"], 0.0)
    pts["net_right_singles_base"] = (xs["rs"], ys["net"], 0.0)
    return pts


COURT_KEYPOINTS_3D: Dict[str, Tuple[float, float, float]] = build_court_keypoints(use_line_center=True)


def get_court_ground_lines(use_line_center: bool = True) -> List[Tuple[Tuple[float, float, float], Tuple[float, float, float]]]:
    """返回标准球场地面白线线段列表 [(p1, p2), ...]，用于 3D 绘图和 2D 重投影检验。"""
    kp = build_court_keypoints(use_line_center=use_line_center)
    lines = [
        # 4 条纵向边线（双打左右、单打左右）
        (kp["near_base_left_doubles"], kp["far_base_left_doubles"]),
        (kp["near_base_left_singles"], kp["far_base_left_singles"]),
        (kp["near_base_right_singles"], kp["far_base_right_singles"]),
        (kp["near_base_right_doubles"], kp["far_base_right_doubles"]),
        # 2 段中线（仅连接发球线到底线，不穿过前发球区）
        (kp["near_base_center"], kp["near_short_center"]),
        (kp["far_short_center"], kp["far_base_center"]),
        # 6 条横向线（近底线、近双打后发球线、近前发球线、远前发球线、远双打后发球线、远底线）
        (kp["near_base_left_doubles"], kp["near_base_right_doubles"]),
        (kp["near_long_left_doubles"], kp["near_long_right_doubles"]),
        (kp["near_short_left_doubles"], kp["near_short_right_doubles"]),
        (kp["far_short_left_doubles"], kp["far_short_right_doubles"]),
        (kp["far_long_left_doubles"], kp["far_long_right_doubles"]),
        (kp["far_base_left_doubles"], kp["far_base_right_doubles"]),
    ]
    return lines


def get_net_lines(use_line_center: bool = True) -> List[Tuple[Tuple[float, float, float], Tuple[float, float, float]]]:
    """返回球网立柱、上沿白带（含中央微垂 1.524m）及下沿线段。"""
    kp = build_court_keypoints(use_line_center=use_line_center)
    x_l = kp["net_left_base"][0]
    x_r = kp["net_right_base"][0]
    y_n = kp["net_left_base"][1]
    return [
        # 左右网柱
        ((x_l, y_n, 0.0), (x_l, y_n, NET_POST_HEIGHT)),
        ((x_r, y_n, 0.0), (x_r, y_n, NET_POST_HEIGHT)),
        # 网顶白带（左柱顶 -> 中央 1.524 -> 右柱顶）
        ((x_l, y_n, NET_POST_HEIGHT), (X_CENTER, y_n, NET_CENTER_HEIGHT)),
        ((X_CENTER, y_n, NET_CENTER_HEIGHT), (x_r, y_n, NET_POST_HEIGHT)),
        # 网下沿
        ((x_l, y_n, NET_BOTTOM_HEIGHT), (x_r, y_n, NET_BOTTOM_HEIGHT)),
        # 地面球网投影参考线
        ((x_l, y_n, 0.0), (x_r, y_n, 0.0)),
    ]


@dataclass(frozen=True)
class BoundaryEvaluation:
    """落点相对球场外沿边界的几何评测。"""

    signed_distance_m: float          # < 0 为界内（含 40mm 线宽），> 0 为界外，0 在边线外沿
    nearest_line: str                 # left_sideline | right_sideline | near_baseline | far_baseline
    outward_normal: Tuple[float, float]  # 指向界外的单位法向量 (nx, ny)
    mode: str                         # doubles | singles
    x_min: float
    x_max: float
    y_min: float
    y_max: float


def court_bounds(mode: str = "doubles") -> Tuple[float, float, float, float]:
    """返回有效界内外沿矩形 (x_min, x_max, y_min, y_max)，单位米。"""
    m = mode.strip().lower()
    if m == "doubles":
        return (0.0, COURT_WIDTH_DOUBLES, 0.0, COURT_LENGTH)
    if m == "singles":
        return (SINGLES_INSET, COURT_WIDTH_DOUBLES - SINGLES_INSET, 0.0, COURT_LENGTH)
    raise ValueError(f"不支持的赛制模式: {mode}（仅支持 doubles 或 singles）")


def evaluate_court_boundary(x: float, y: float, *, mode: str = "doubles") -> BoundaryEvaluation:
    """计算地面点 (x, y) 相对球场外沿边界的有符号距离与指向界外法向。

    约定（与 BWF 规则及前期方案一致）：
    - 40 mm 边线整带归界内；外沿以内 d <= 0（IN），外沿以外 d > 0（OUT）。
    - 在矩形外部角点区，采用到矩形区域的欧氏距离（正值）及由最近点指向 (x, y) 的外法向；
      在矩形内部，取到 4 条外沿边的最小距离的相反数（负值）及对应边的外法向。
    """
    x_min, x_max, y_min, y_max = court_bounds(mode)
    dx_left = x_min - x       # > 0 表示在左边线外
    dx_right = x - x_max      # > 0 表示在右边线外
    dy_near = y_min - y       # > 0 表示在近底线外
    dy_far = y - y_max        # > 0 表示在远底线外

    outside_x = max(dx_left, dx_right, 0.0)
    outside_y = max(dy_near, dy_far, 0.0)

    if outside_x > 0.0 or outside_y > 0.0:
        dist = float(np.hypot(outside_x, outside_y))
        nx = (-dx_left if dx_left > 0.0 else (dx_right if dx_right > 0.0 else 0.0))
        ny = (-dy_near if dy_near > 0.0 else (dy_far if dy_far > 0.0 else 0.0))
        norm = float(np.hypot(nx, ny))
        normal = (nx / norm, ny / norm) if norm > 1e-12 else (1.0, 0.0)
        # 标注主导越界边
        candidates = [
            (dx_left, "left_sideline"),
            (dx_right, "right_sideline"),
            (dy_near, "near_baseline"),
            (dy_far, "far_baseline"),
        ]
        nearest_line = max(candidates, key=lambda item: item[0])[1]
        return BoundaryEvaluation(
            signed_distance_m=dist,
            nearest_line=nearest_line,
            outward_normal=normal,
            mode=mode,
            x_min=x_min,
            x_max=x_max,
            y_min=y_min,
            y_max=y_max,
        )

    # 位于外沿矩形内部或恰在外沿上：四条边的有符号距离均为 <= 0，取最大（绝对值最小）者
    edges = [
        (dx_left, "left_sideline", (-1.0, 0.0)),
        (dx_right, "right_sideline", (1.0, 0.0)),
        (dy_near, "near_baseline", (0.0, -1.0)),
        (dy_far, "far_baseline", (0.0, 1.0)),
    ]
    signed_d, line_name, normal = max(edges, key=lambda item: item[0])
    return BoundaryEvaluation(
        signed_distance_m=float(signed_d),
        nearest_line=line_name,
        outward_normal=normal,
        mode=mode,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
    )
