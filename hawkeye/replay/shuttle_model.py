"""国际标准（BWF Law 2.2）十六羽羽毛球三维几何模型、姿态对齐与 OBJ/MTL 导出。

BWF 国际羽联官方标准规格（Law 2.2 Feathered Shuttle）：
- 羽毛数量：固定 16 根（周向均匀间隔 22.5°），带自然微倾叠瓦角；
- 球托（软木球头）：直径 25–28 mm（默认 26.5 mm，半径 13.25 mm），底部半球形，上部带包皮环带；
- 羽毛长度（球托顶面至羽尖）：62–70 mm（默认 65.0 mm），整球总长约 90 mm；
- 羽尖圆口直径（裙口）：58–68 mm（默认 63.0 mm，半径 31.5 mm）；
- 线圈：两道编织固定棉线（下圈与上圈）。

局部坐标系约定（单位：米）：
- 原点 (0, 0, 0) 位于软木球头半球球心；
- -Z 方向为球头前端（飞行前进方向，球头最前端顶点在 z = -cork_radius）；
- +Z 方向为 16 根羽毛裙口张开方向（羽尖圆口位于 z ≈ +cork_collar_h + feather_axial_len）。
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np


@dataclass(frozen=True)
class BWFShuttleSpec:
    """国际标准十六羽羽毛球尺寸参数（严格满足 BWF Law 2.2）。"""

    num_feathers: int = 16
    cork_diameter_mm: float = 26.5        # BWF: 25–28 mm
    cork_collar_height_mm: float = 12.0   # 半球以上直筒/微锥软木段高度（总球托高 ≈ 25.25 mm）
    feather_length_mm: float = 65.0       # BWF: 62–70 mm（从球托顶面到羽尖的斜长）
    skirt_diameter_mm: float = 63.0       # BWF: 58–68 mm（16 根羽尖围成圆的直径）
    cork_insert_radius_mm: float = 11.2   # 羽杆插入软木顶面的分布半径
    ring1_frac: float = 0.22              # 第一道固定线圈沿羽杆位置比例（约 14 mm）
    ring2_frac: float = 0.40              # 第二道固定线圈沿羽杆位置比例（约 26 mm）
    vane_start_frac: float = 0.34         # 羽片起始位置（下部为裸羽杆，上部展开为扇形鹅毛片）
    vane_max_width_mm: float = 14.5       # 单片鹅毛最大宽度（16 片形成自然叠瓦闭合裙面）
    feather_cant_deg: float = 16.0        # 真实十六羽羽毛球的单向顺时针叠瓦倾角（度）

    def validate_bwf(self) -> None:
        if self.num_feathers != 16:
            raise ValueError(f"国际标准羽毛球应为 16 羽，当前为 {self.num_feathers}")
        if not (25.0 <= self.cork_diameter_mm <= 28.0):
            raise ValueError(f"球托直径 {self.cork_diameter_mm} mm 超出 BWF [25, 28] mm 标准")
        if not (62.0 <= self.feather_length_mm <= 70.0):
            raise ValueError(f"羽毛长度 {self.feather_length_mm} mm 超出 BWF [62, 70] mm 标准")
        if not (58.0 <= self.skirt_diameter_mm <= 68.0):
            raise ValueError(f"裙口直径 {self.skirt_diameter_mm} mm 超出 BWF [58, 68] mm 标准")

    @property
    def cork_radius_m(self) -> float:
        return self.cork_diameter_mm * 0.5e-3

    @property
    def cork_collar_m(self) -> float:
        return self.cork_collar_height_mm * 1e-3

    @property
    def skirt_radius_m(self) -> float:
        return self.skirt_diameter_mm * 0.5e-3

    @property
    def insert_radius_m(self) -> float:
        return self.cork_insert_radius_mm * 1e-3

    @property
    def feather_length_m(self) -> float:
        return self.feather_length_mm * 1e-3

    @property
    def feather_axial_height_m(self) -> float:
        dr = self.skirt_radius_m - self.insert_radius_m
        L = self.feather_length_m
        if dr >= L:
            raise ValueError("裙口半径差大于羽杆长度，几何不可行")
        return math.sqrt(L * L - dr * dr)

    @property
    def total_length_m(self) -> float:
        return self.cork_radius_m + self.cork_collar_m + self.feather_axial_height_m


@dataclass
class ShuttleMesh:
    """十六羽羽毛球三维网格与线框结构（局部坐标系，单位米）。"""

    spec: BWFShuttleSpec
    cork_faces: List[np.ndarray]          # 软木底部半球与圆柱面（每项为 (K, 3) 顶点）
    band_faces: List[np.ndarray]          # 球托口红/金色包皮装饰带
    vane_faces: List[np.ndarray]          # 16 片叠瓦羽片面片（每片多段微弯四边形）
    shaft_segments: List[np.ndarray]      # 16 根羽杆中心脊线（每项为 (2, 3)）
    ring_polylines: List[np.ndarray]      # 两道编织固定线圈 + 球托口环（每项为 (M, 3)）

    def summary(self) -> Dict[str, Any]:
        return {
            "num_feathers": self.spec.num_feathers,
            "cork_diameter_mm": self.spec.cork_diameter_mm,
            "feather_length_mm": self.spec.feather_length_mm,
            "skirt_diameter_mm": self.spec.skirt_diameter_mm,
            "total_length_mm": round(self.spec.total_length_m * 1000.0, 2),
            "cork_faces": len(self.cork_faces),
            "band_faces": len(self.band_faces),
            "vane_faces": len(self.vane_faces),
            "shaft_count": len(self.shaft_segments),
            "ring_count": len(self.ring_polylines),
        }

    def to_compact_json_dict(self) -> Dict[str, Any]:
        """导出为轻量 JSON 结构（毫米级四舍五入），供离线 HTML 3D 核验台直接渲染。"""
        def pack_polys(polys: List[np.ndarray]) -> List[List[List[float]]]:
            return [[[round(float(c), 5) for c in pt] for pt in poly] for poly in polys]

        return {
            "spec": self.summary(),
            "corkFaces": pack_polys(self.cork_faces),
            "bandFaces": pack_polys(self.band_faces),
            "vaneFaces": pack_polys(self.vane_faces),
            "shafts": pack_polys(self.shaft_segments),
            "rings": pack_polys(self.ring_polylines),
        }


def build_shuttlecock_mesh(
    spec: Optional[BWFShuttleSpec] = None,
    *,
    cork_lat_steps: int = 6,
    cork_lon_steps: int = 16,
    vane_length_steps: int = 6,
) -> ShuttleMesh:
    """按 BWF Law 2.2 标准构造精确的十六羽羽毛球三维网格模型。"""
    sp = spec if spec is not None else BWFShuttleSpec()
    sp.validate_bwf()

    r_cork = sp.cork_radius_m
    h_col = sp.cork_collar_m
    r_ins = sp.insert_radius_m
    r_tip = sp.skirt_radius_m
    h_ax = sp.feather_axial_height_m
    cant = math.radians(sp.feather_cant_deg)

    cork_faces: List[np.ndarray] = []
    band_faces: List[np.ndarray] = []
    vane_faces: List[np.ndarray] = []
    shaft_segments: List[np.ndarray] = []
    ring_polylines: List[np.ndarray] = []

    # 1. 软木底部半球（z 从 -r_cork 到 0）
    phis = np.linspace(-0.5 * math.pi, 0.0, cork_lat_steps + 1)
    thetas = np.linspace(0.0, 2.0 * math.pi, cork_lon_steps + 1)
    for i in range(cork_lat_steps):
        p0, p1 = float(phis[i]), float(phis[i + 1])
        r0, z0 = r_cork * math.cos(p0), r_cork * math.sin(p0)
        r1, z1 = r_cork * math.cos(p1), r_cork * math.sin(p1)
        for j in range(cork_lon_steps):
            t0, t1 = float(thetas[j]), float(thetas[j + 1])
            if i == 0:
                # 底部极点三角形
                poly = np.array(
                    [
                        [0.0, 0.0, -r_cork],
                        [r1 * math.cos(t1), r1 * math.sin(t1), z1],
                        [r1 * math.cos(t0), r1 * math.sin(t0), z1],
                    ],
                    dtype=np.float64,
                )
            else:
                poly = np.array(
                    [
                        [r0 * math.cos(t0), r0 * math.sin(t0), z0],
                        [r0 * math.cos(t1), r0 * math.sin(t1), z0],
                        [r1 * math.cos(t1), r1 * math.sin(t1), z1],
                        [r1 * math.cos(t0), r1 * math.sin(t0), z1],
                    ],
                    dtype=np.float64,
                )
            cork_faces.append(poly)

    # 2. 软木上部柱状段（0 -> h_col*0.65 为白皮球托，h_col*0.65 -> h_col 为标牌色带）
    z_band0 = h_col * 0.62
    z_top = h_col
    r_top = r_cork * 0.96
    for j in range(cork_lon_steps):
        t0, t1 = float(thetas[j]), float(thetas[j + 1])
        r_mid = r_cork * 0.985
        cork_faces.append(
            np.array(
                [
                    [r_cork * math.cos(t0), r_cork * math.sin(t0), 0.0],
                    [r_cork * math.cos(t1), r_cork * math.sin(t1), 0.0],
                    [r_mid * math.cos(t1), r_mid * math.sin(t1), z_band0],
                    [r_mid * math.cos(t0), r_mid * math.sin(t0), z_band0],
                ],
                dtype=np.float64,
            )
        )
        band_faces.append(
            np.array(
                [
                    [r_mid * math.cos(t0), r_mid * math.sin(t0), z_band0],
                    [r_mid * math.cos(t1), r_mid * math.sin(t1), z_band0],
                    [r_top * math.cos(t1), r_top * math.sin(t1), z_top],
                    [r_top * math.cos(t0), r_top * math.sin(t0), z_top],
                ],
                dtype=np.float64,
            )
        )

    # 球托顶盖（防止从后方俯视裙口内部看到镂空）
    cap_pts = np.array([[r_top * math.cos(t), r_top * math.sin(t), z_top] for t in thetas[:-1]], dtype=np.float64)
    cork_faces.append(cap_pts)

    # 3. 十六根标准鹅毛（羽杆 + 叠瓦羽片）
    s_start = sp.vane_start_frac
    w_max = sp.vane_max_width_mm * 1e-3

    def _vane_half_widths(s: float) -> Tuple[float, float]:
        """真实比赛用 16 羽鹅毛片轮廓：下部窄腰，中上部宽大丰满，顶端呈饱满圆弧桨形（非尖刺）。"""
        u = (s - s_start) / max(1e-6, 1.0 - s_start)
        u = max(0.0, min(1.0, u))
        if u < 0.78:
            # 羽片根部到中上部：平滑展开并保持饱满宽度
            t = u / 0.78
            profile = 0.28 + 0.72 * (math.sin(0.5 * math.pi * t) ** 0.75)
        else:
            # 羽片顶部（最后 22%）：真实鹅毛圆弧修剪帽（在 u=0.95 仍保持饱满圆润，u=1.0 圆弧收口）
            t = (u - 0.78) / 0.22
            profile = 0.26 + 0.74 * math.sqrt(max(0.0, 1.0 - t * t))
        w = w_max * profile
        # 不对称分配：鹅毛宽侧 60%，窄侧 40%
        return (0.40 * w, 0.60 * w)

    for k in range(sp.num_feathers):
        theta = 2.0 * math.pi * k / sp.num_feathers
        ct, st = math.cos(theta), math.sin(theta)
        e_rad = np.array([ct, st, 0.0], dtype=np.float64)
        e_tan = np.array([-st, ct, 0.0], dtype=np.float64)
        e_z = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        p_base = r_ins * e_rad + z_top * e_z
        # 羽杆根部略微向内插入软木 3 mm，顶端到裙口圆周
        p_root = (r_ins * 0.92) * e_rad + (z_top - 0.002) * e_z
        p_tip = r_tip * e_rad + (z_top + h_ax) * e_z
        shaft_segments.append(np.vstack([p_root, p_tip]))

        # 羽片宽度方向：沿切向为主，绕羽杆轴旋转 cant 角实现 16 羽顺时针叠瓦
        shaft_dir = p_tip - p_base
        shaft_dir /= float(np.linalg.norm(shaft_dir))
        e_out = np.cross(e_tan, shaft_dir)
        e_out /= max(1e-12, float(np.linalg.norm(e_out)))
        vane_dir = math.cos(cant) * e_tan + math.sin(cant) * e_out

        s_vals = np.linspace(s_start, 1.0, vane_length_steps + 1)
        for seg in range(vane_length_steps):
            s0, s1 = float(s_vals[seg]), float(s_vals[seg + 1])
            c0 = p_base + s0 * (p_tip - p_base)
            c1 = p_base + s1 * (p_tip - p_base)
            wl0, wr0 = _vane_half_widths(s0)
            wl1, wr1 = _vane_half_widths(s1)
            quad = np.array(
                [
                    c0 - wl0 * vane_dir,
                    c0 + wr0 * vane_dir,
                    c1 + wr1 * vane_dir,
                    c1 - wl1 * vane_dir,
                ],
                dtype=np.float64,
            )
            vane_faces.append(quad)

    # 4. 两道编织固定线圈 + 羽根胶圈
    ring_thetas = np.linspace(0.0, 2.0 * math.pi, 33)
    for frac in (sp.ring1_frac, sp.ring2_frac):
        rr = r_ins + frac * (r_tip - r_ins) + 0.0004
        zz = z_top + frac * h_ax
        pts = np.column_stack([rr * np.cos(ring_thetas), rr * np.sin(ring_thetas), np.full_like(ring_thetas, zz)])
        ring_polylines.append(pts)

    return ShuttleMesh(
        spec=sp,
        cork_faces=cork_faces,
        band_faces=band_faces,
        vane_faces=vane_faces,
        shaft_segments=shaft_segments,
        ring_polylines=ring_polylines,
    )


def shuttle_rotation_from_velocity(
    velocity_3d: Optional[Sequence[float]],
    *,
    z_height_m: float = 1.0,
    fallback_forward: Tuple[float, float, float] = (0.0, 1.0, -0.35),
) -> np.ndarray:
    """根据三维瞬时速度计算羽毛球姿态旋转矩阵 R_local_to_world (3, 3)。

    物理规律：高阻力羽毛球受气动力矩稳定，球头（局部 -Z）始终指向飞行速度方向 v/||v||，
    十六羽裙口（局部 +Z）沿 -v/||v|| 拖尾；触地静止时自然斜躺于地面（球头触地、羽裙微翘 ~38°）。
    """
    fwd: Optional[np.ndarray] = None
    if velocity_3d is not None:
        v = np.asarray(velocity_3d, dtype=np.float64).reshape(3)
        spd = float(np.linalg.norm(v))
        if spd >= 0.85:
            fwd = v / spd
        elif z_height_m < 0.14 and float(np.hypot(v[0], v[1])) > 0.05:
            # 触地低速滚动/静止：保持水平来向，球头压低着地，羽裙抬起约 38°
            h_dir = np.array([v[0], v[1], 0.0], dtype=np.float64)
            h_dir /= float(np.linalg.norm(h_dir))
            tilt = math.radians(38.0)
            fwd = math.cos(tilt) * h_dir + np.array([0.0, 0.0, -math.sin(tilt)])
    if fwd is None:
        f0 = np.asarray(fallback_forward, dtype=np.float64)
        fwd = f0 / max(1e-12, float(np.linalg.norm(f0)))

    # 局部 +Z（羽裙轴线）指向 -fwd
    z_axis = -fwd
    z_axis /= max(1e-12, float(np.linalg.norm(z_axis)))

    up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(z_axis, up_ref))) > 0.96:
        up_ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    x_axis = np.cross(up_ref, z_axis)
    x_axis /= max(1e-12, float(np.linalg.norm(x_axis)))
    y_axis = np.cross(z_axis, x_axis)
    return np.column_stack([x_axis, y_axis, z_axis])


def transform_mesh_to_world(
    mesh: ShuttleMesh,
    position_3d: Sequence[float],
    velocity_3d: Optional[Sequence[float]] = None,
    *,
    scale: float = 1.0,
) -> Dict[str, List[np.ndarray]]:
    """将十六羽标准模型按指定位置、速度姿态与缩放比例变换到场地世界坐标系。"""
    pos = np.asarray(position_3d, dtype=np.float64).reshape(3)
    R = shuttle_rotation_from_velocity(velocity_3d, z_height_m=float(pos[2]))
    s = float(scale)

    def xform(arr_list: List[np.ndarray]) -> List[np.ndarray]:
        return [(a * s) @ R.T + pos[None, :] for a in arr_list]

    return {
        "cork_faces": xform(mesh.cork_faces),
        "band_faces": xform(mesh.band_faces),
        "vane_faces": xform(mesh.vane_faces),
        "shaft_segments": xform(mesh.shaft_segments),
        "ring_polylines": xform(mesh.ring_polylines),
    }


def export_shuttlecock_obj(
    out_obj_path: Path,
    *,
    spec: Optional[BWFShuttleSpec] = None,
    unit_scale: float = 1000.0,
) -> Tuple[Path, Path]:
    """将 BWF 十六羽标准羽毛球导出为标准 Wavefront OBJ + MTL 三维模型文件（默认单位 mm，可直接用 3D 查看器/Blender 打开）。"""
    mesh = build_shuttlecock_mesh(spec)
    obj_path = Path(out_obj_path)
    obj_path.parent.mkdir(parents=True, exist_ok=True)
    mtl_path = obj_path.with_suffix(".mtl")

    mtl_lines = [
        "# BWF Standard 16-Feather Shuttlecock Materials",
        "newmtl cork_leather",
        "Kd 0.96 0.94 0.89",
        "Ks 0.15 0.15 0.15",
        "Ns 40.0",
        "",
        "newmtl cork_band",
        "Kd 0.78 0.14 0.16",
        "Ks 0.25 0.25 0.25",
        "Ns 60.0",
        "",
        "newmtl goose_feather",
        "Kd 0.98 0.99 1.00",
        "Ks 0.20 0.20 0.20",
        "Ns 50.0",
        "",
        "newmtl shaft_quill",
        "Kd 0.88 0.85 0.78",
        "Ks 0.15 0.15 0.15",
        "Ns 30.0",
        "",
        "newmtl binding_thread",
        "Kd 0.86 0.88 0.92",
        "Ks 0.10 0.10 0.10",
        "Ns 20.0",
    ]
    mtl_path.write_text("\n".join(mtl_lines) + "\n", encoding="utf-8")

    verts: List[Tuple[float, float, float]] = []
    groups: List[Tuple[str, str, List[Tuple[int, ...]]]] = []

    def add_group(name: str, mat: str, polys: List[np.ndarray], double_sided: bool = False) -> None:
        faces_idx: List[Tuple[int, ...]] = []
        for poly in polys:
            start = len(verts) + 1
            for pt in poly:
                verts.append((float(pt[0] * unit_scale), float(pt[1] * unit_scale), float(pt[2] * unit_scale)))
            n = len(poly)
            # 扇形三角化确保所有 3D 软件兼容
            for k in range(1, n - 1):
                faces_idx.append((start, start + k, start + k + 1))
                if double_sided:
                    faces_idx.append((start, start + k + 1, start + k))
        groups.append((name, mat, faces_idx))

    add_group("cork_base", "cork_leather", mesh.cork_faces)
    add_group("cork_band", "cork_band", mesh.band_faces)
    add_group("feathers_16_vanes", "goose_feather", mesh.vane_faces, double_sided=True)

    # 将 16 根羽杆构造为细棱柱实体，保证在任意 3D 查看器中都能立体可见
    shaft_polys: List[np.ndarray] = []
    r_q0, r_q1 = 0.0009, 0.00045
    sides = 6
    for seg in mesh.shaft_segments:
        a, b = seg[0], seg[1]
        ax = b - a
        ax /= max(1e-12, float(np.linalg.norm(ax)))
        ref = np.array([1.0, 0.0, 0.0]) if abs(ax[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = np.cross(ax, ref)
        u /= float(np.linalg.norm(u))
        v = np.cross(ax, u)
        for s_i in range(sides):
            t0 = 2.0 * math.pi * s_i / sides
            t1 = 2.0 * math.pi * (s_i + 1) / sides
            d0 = math.cos(t0) * u + math.sin(t0) * v
            d1 = math.cos(t1) * u + math.sin(t1) * v
            shaft_polys.append(np.array([a + r_q0 * d0, a + r_q0 * d1, b + r_q1 * d1, b + r_q1 * d0]))
    add_group("feathers_16_shafts", "shaft_quill", shaft_polys)

    # 将两道编织线圈构造为环管实体
    ring_polys: List[np.ndarray] = []
    r_th = 0.00055
    for poly in mesh.ring_polylines:
        for i in range(len(poly) - 1):
            p0, p1 = poly[i], poly[i + 1]
            tang = p1 - p0
            tang /= max(1e-12, float(np.linalg.norm(tang)))
            ez = np.array([0.0, 0.0, 1.0])
            er = np.cross(tang, ez)
            er /= max(1e-12, float(np.linalg.norm(er)))
            for s_i in range(6):
                a0 = 2.0 * math.pi * s_i / 6
                a1 = 2.0 * math.pi * (s_i + 1) / 6
                o0 = r_th * (math.cos(a0) * er + math.sin(a0) * ez)
                o1 = r_th * (math.cos(a1) * er + math.sin(a1) * ez)
                ring_polys.append(np.array([p0 + o0, p0 + o1, p1 + o1, p1 + o0]))
    add_group("binding_rings", "binding_thread", ring_polys)

    lines = [
        "# BWF Official Standard 16-Feather Shuttlecock 3D Model (Law 2.2)",
        f"# Cork diameter: {mesh.spec.cork_diameter_mm} mm | Feather length: {mesh.spec.feather_length_mm} mm | "
        f"Skirt diameter: {mesh.spec.skirt_diameter_mm} mm | Total length: {mesh.spec.total_length_m*1000:.2f} mm",
        f"# Units: {'millimeters' if abs(unit_scale - 1000.0) < 1e-6 else f'scale={unit_scale}'}",
        f"mtllib {mtl_path.name}",
    ]
    for vx, vy, vz in verts:
        lines.append(f"v {vx:.4f} {vy:.4f} {vz:.4f}")
    for gname, mat, faces in groups:
        lines.append(f"g {gname}")
        lines.append(f"usemtl {mat}")
        for f in faces:
            lines.append("f " + " ".join(str(idx) for idx in f))
    obj_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return obj_path, mtl_path


def render_shuttlecock_blueprint(out_path: Path, *, spec: Optional[BWFShuttleSpec] = None) -> Path:
    """渲染十六羽标准羽毛球三视图核验图（3D 立体斜视 / 侧视 BWF 毫米尺寸标注 / 顶部 16 羽冠口视图）。"""
    mesh = build_shuttlecock_mesh(spec)
    sp = mesh.spec
    scale_mm = 1000.0

    fig = plt.figure(figsize=(15, 5.6), dpi=160)
    fig.patch.set_facecolor("#0F172A")

    def draw_into_3d(ax, elev: float, azim: float, title: str) -> None:
        ax.set_facecolor("#111827")
        cork_p = [f * scale_mm for f in mesh.cork_faces]
        band_p = [f * scale_mm for f in mesh.band_faces]
        vane_p = [f * scale_mm for f in mesh.vane_faces]
        ax.add_collection3d(Poly3DCollection(cork_p, facecolor="#F5F0E6", edgecolor="#CBD5E1", linewidths=0.25, alpha=0.98))
        ax.add_collection3d(Poly3DCollection(band_p, facecolor="#DC2626", edgecolor="#991B1B", linewidths=0.25, alpha=0.98))
        ax.add_collection3d(Poly3DCollection(vane_p, facecolor="#F8FAFC", edgecolor="#94A3B8", linewidths=0.35, alpha=0.88))
        for seg in mesh.shaft_segments:
            s = seg * scale_mm
            ax.plot(s[:, 0], s[:, 1], s[:, 2], color="#E2E8F0", lw=1.0)
        for ring in mesh.ring_polylines:
            r = ring * scale_mm
            ax.plot(r[:, 0], r[:, 1], r[:, 2], color="#38BDF8", lw=1.2)
        lim = 42.0
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_zlim(-18.0, 82.0)
        ax.set_box_aspect((1, 1, 1.18))
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(title, color="#F8FAFC", fontsize=11, fontweight="bold", pad=8)
        ax.tick_params(colors="#94A3B8", labelsize=7)
        ax.set_xlabel("X (mm)", color="#94A3B8", fontsize=8)
        ax.set_ylabel("Y (mm)", color="#94A3B8", fontsize=8)
        ax.set_zlabel("Z (mm)", color="#94A3B8", fontsize=8)
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False

    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    draw_into_3d(ax1, elev=24, azim=-48, title="3D Isometric View (16-Feather BWF)")

    ax2 = fig.add_subplot(1, 3, 2, projection="3d")
    draw_into_3d(ax2, elev=3, azim=0, title="Side Elevation (BWF Law 2.2 Dimensions)")

    ax3 = fig.add_subplot(1, 3, 3, projection="3d")
    draw_into_3d(ax3, elev=88, azim=-90, title="Top Crown View (16 Feathers @ 22.5°)")

    fig.suptitle(
        f"BWF Official 16-Feather Shuttlecock 3D Model  |  Cork Ø{sp.cork_diameter_mm:.1f} mm  |  "
        f"Feather Length {sp.feather_length_mm:.1f} mm  |  Skirt Ø{sp.skirt_diameter_mm:.1f} mm  |  "
        f"Total {sp.total_length_m*1000:.1f} mm",
        color="#38BDF8",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out), dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out
