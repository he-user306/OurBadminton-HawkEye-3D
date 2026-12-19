"""原视频回看、3D->2D 重投影叠加、BWF 十六羽标准球模型与交互式 3D 核验模块。"""
from .shuttle_model import (
    BWFShuttleSpec,
    ShuttleMesh,
    build_shuttlecock_mesh,
    export_shuttlecock_obj,
    render_shuttlecock_blueprint,
    shuttle_rotation_from_velocity,
    transform_mesh_to_world,
)
from .viewer3d import (
    SOURCE_COLORS_BGR,
    SOURCE_COLORS_HEX,
    export_interactive_3d_html,
    render_reprojection_video,
    render_verification_plots,
)

__all__ = [
    "BWFShuttleSpec",
    "SOURCE_COLORS_BGR",
    "SOURCE_COLORS_HEX",
    "ShuttleMesh",
    "build_shuttlecock_mesh",
    "export_interactive_3d_html",
    "export_shuttlecock_obj",
    "render_reprojection_video",
    "render_shuttlecock_blueprint",
    "render_verification_plots",
    "shuttle_rotation_from_velocity",
    "transform_mesh_to_world",
]
