# OurBadminton-HawkEye-3D

多相机羽毛球三维轨迹重建、独立落点判线与离线 3D 核验回放核心代码库（严格按有效观测相机台数 $n$ 分层求解）。

> **与 `NefelibataH/OurBadminton` 的关系说明**：二维羽毛球检测模块（`hawkeye/detection2d/`、`scripts/run_2d.py`）及模型权重（`weights/best.pt`）与主仓库 `NefelibataH/OurBadminton` 完全一致、未作任何修改，因此本仓库仅包含独立可运行的三维标定、三维重建、独立落点判线、16 羽 BWF 球模与 3D 核验回放核心代码（无需 PyTorch / YOLO 权重即可运行全部 3D 重建与仿真测试）。

---

## 核心模块结构

```text
.
├── README.md
├── requirements.txt
├── VERIFICATION_GUIDE.md                      # 四步三维重建核验指南
├── configs/
│   ├── calibration_court19_20261211.json      # 19 号场双机联合自标定参数 (RMSE 2.22/2.53 px)
│   └── court19_keypoints_20261211.json        # 24 个亚像素白线交点标定配置
├── hawkeye/
│   ├── __init__.py
│   ├── calibration/                           # BWF 场角右手坐标系、棋盘格与球场白线联合自标定
│   ├── reconstruction/                        # 核心引擎：n>=2 三角化 / n=1 竖直运动平面 / n=0 RK4 气动补全 / 脉冲感知 MAP 平滑
│   ├── adjudication/                          # 独立落点判线 (raw_xyz + H_cork 单应逆方差融合 + 2D 反弹拐点 + R95)
│   └── replay/                                # BWF Law 2.2 十六羽 3D 球模 + 右手系交互 3D 网页 + 反向重投影视频
├── scripts/
│   ├── __init__.py
│   ├── run_calibrate.py                       # 棋盘格 / 球场白线标定 CLI
│   ├── run_3d.py                              # 三维重建 + 判线 + 网页/诊断图/重投影视频一键 CLI
│   └── run_viewer.py                          # 打开离线 3D 核验台 CLI
└── tests/
    ├── test_reconstruction.py                 # 13 项标定、重建、判线与右手系 3D 网页回归测试
    └── benchmark_reconstruction.py            # 实拍 8/12 帧遮挡留一基准与合成 3D 缺口评测
```

---

## 快速开始

### 1. 安装依赖（Python 3.9+）

```powershell
pip install -r requirements.txt
```

### 2. 零视频 15 秒自检

```powershell
# 运行全部 13 项三维核心自动化测试
python -m pytest tests/test_reconstruction.py -v

# 运行内置高阻力空气动力学仿真，一键生成 3D 轨迹、落点判罚、四联图与离线 3D 核验台
python -m scripts.run_3d `
  --calibration configs/calibration_court19_20261211.json `
  --synthetic clear `
  --output-dir runs/demo_sim

# 打开离线交互式 3D 核验台（或直接双击 runs/demo_sim/viewer_3d.html）
python -m scripts.run_viewer --run-dir runs/demo_sim
```

### 3. 对接真实多机同步录像与二维观测

使用主仓库 `NefelibataH/OurBadminton` 的二维检测脚本生成各相机 `observations.csv` 后，运行：

```powershell
python -m scripts.run_3d `
  --calibration configs/calibration_court19_20261211.json `
  --session-dir <同步录像会话目录> `
  --obs-dir <各相机二维观测目录> `
  --output-dir runs/reconstruction/my_clip
```

如换新球场或挪动三脚架，请用 `python -m scripts.run_calibrate court` 重新标定，详见 [VERIFICATION_GUIDE.md](VERIFICATION_GUIDE.md)。
