# 羽毛球三维重建核验指南（VERIFICATION_GUIDE）

本文档说明如何使用 `Hawk-Eye_System` 完成标定检验、批量二维检测、多相机三维重建、独立落点判定，以及通过 4 种直观手段对整个三维重建结果进行全面核验。

---

## 一、世界坐标系约定（全系统统一）

- **原点 `(0, 0, 0)`**：近侧左下角双打外边线外沿与近底线外沿交点（右手坐标系，单位：米）。
- **`+X` 轴（场宽）**：沿近底线向右，`[0.00, 6.10]` m（单打外沿 `[0.46, 5.64]` m）。
- **`+Y` 轴（场长）**：沿左边线向远场延伸，`[0.00, 13.40]` m（球网中线 `Y = 6.70` m）。
- **`+Z` 轴（高度）**：竖直向上，地面 `Z = 0.00` m，网柱顶 `Z = 1.55` m。
- **界内外规则**：BWF 40 mm 边线整带归界内；有符号距离 `d <= 0` 为界内、`d > 0` 为界外，结合协方差沿边线法向投影的 `R95` 输出 `IN / OUT / REVIEW（待复核）`。

---

## 二、如何核验已经跑好的三维重建（推荐 4 步核验法）

以任一重建输出目录（例如 `runs/reconstruction/real_072900_far_right`）为例：

### 核验 1：看 3D 球场标定准不准（源头把关）
打开 `runs/calibration/court19_20261211/rig_verify_sheet.jpg`（或 `verify_DB2954574.jpg`、`verify_DB3031707.jpg`）：
- **怎么看**：绿色线框是标准 `6.10 m × 13.40 m` 球场 3D 模型投影回原图，青色线框是 `1.55 m` 高球网投影，顶部横幅显示焦距 `f`、畸变 `k1`、相机光心 `C` 与 `RMSE`。
- **合格标准**：绿线紧贴真实白线（全场地 RMSE 2~3 px 以内），青色网顶白带与真实球网顶重合，两台相机光心高度与场地相对位置符合物理常识。

### 核验 2：在浏览器里 360° 交互查看三维轨迹（`viewer_3d.html`）
在 `Hawk-Eye_System` 目录下执行：
```powershell
python -m scripts.run_viewer --run-dir runs/reconstruction/real_072900_far_right
```
（或者直接双击该目录下的 `viewer_3d.html`，纯离线无需联网。）
- **操作方式**：
  - 左键拖动：360° 自由旋转观察球场与三维弧线；滚轮缩放；右键拖动平移；
  - 右侧预设视角：一键切换「3D 斜视 / 顶视俯拍 / 侧面高度 / 底线后视 / 聚焦落点」；
  - 底部进度条与方向键 `←` / `→` / 空格：逐帧播放回放；
  - 右侧实时面板：逐帧核对 `(X, Y, Z)`、速度 `|v|`、求解分支（青色 `TRIANGULATED` / 橙色 `PLANE_INTERSECT` / 紫色 `INTERPOLATED` / 红色 `EXTRAPOLATED`）、重投影误差、射线公垂线距离、交会角、1σ 空间精度和落点 `IN / OUT / REVIEW` 判罚。
- 如习惯 Matplotlib 原生 3D 交互窗口，可加 `--matplotlib`：
  ```powershell
  python -m scripts.run_viewer --run-dir runs/reconstruction/real_072900_far_right --matplotlib --calibration configs/calibration_court19_20261211.json
  ```

### 核验 3：看「双机 3D→2D 反向重投影叠加视频」（最硬核的真伪检验）
直接用系统播放器打开 `reproj_verify.mp4`（或先看静态关键帧拼图 `reproj_keyframes.jpg`）：
- **怎么看**：左右并排播放两路原始同步视频；**黄色圆圈**是原 2D 检测坐标，**彩色十字与拖尾**是三维重建后的 3D 点再投影回画面的位置，旁边实时标注残差 `e=?.?px`。
- **最关键核验点**：
  1. 在 `TRIANGULATED (n=2)` 帧：彩色十字应与两路画面里的真实白色球影严丝合缝（通常 `< 2 px`）；
  2. 在 `PLANE_INTERSECT (n=1)` 帧：即使其中一路相机 2D 漏检（无黄圈），三维重建投回那一路画面的橙色 `+` 十字仍应准确落在真实球影上——这直接证明单视竖直运动平面求解可靠！

### 核验 4：看 4 联静态诊断报表与逐帧数据表
- 打开 `verification_summary.png` 检查四张图：
  1. 左上 3D 弧线是否光滑连贯、无穿地或空间暴跳；
  2. 右上俯视图中 `TRIANGULATED`、`PLANE_INTERSECT` 是否共面顺滑，落点红星与 95% 误差椭圆相对边线位置是否合理；
  3. 左下 `Z(t)` 高度曲线能否清晰看到过网高度（`> 1.55 m`）、首次触地拐点（`Z ≈ 0.03~0.08 m`）及触地后真实反弹弧线；
  4. 右下重投影误差（px）、两射线公垂线距离（cm）与交会角（deg）是否稳定。
- 需要定量分析或二次开发时，直接读取 `trajectory_3d.csv`、`trajectory_3d.json` 与 `landing_result.json`。

---

## 三、对任意新录像从零跑通整条链路（3 条命令）

在 `Hawk-Eye_System` 目录下执行：

```powershell
# 1. 对任意多机同步采集会话批量运行二维检测（生成 runs/multi2d/<会话名>/<相机ID>/observations.csv）
python -m scripts.run_multi_2d --session-dir ..\..\land\behind\session_20261211_070230 --mode yolo

# 2. 运行三维重建 + 独立落点判定 + 自动生成全部核验产物
python -m scripts.run_3d `
  --calibration configs/calibration_court19_20261211.json `
  --session-dir ..\..\land\behind\session_20261211_070230 `
  --obs-dir runs/multi2d/session_20261211_070230 `
  --output-dir runs/reconstruction/my_verify_run

# 3. 一键在浏览器中打开交互式 3D 核验台
python -m scripts.run_viewer --run-dir runs/reconstruction/my_verify_run
```

> 也可以随时跑物理仿真基准（无需实拍视频即可回归检验全分支精度）：
> ```powershell
> python -m scripts.run_3d --calibration configs/calibration_court19_20261211.json --synthetic clear --output-dir runs/reconstruction/demo_synthetic_clear
> ```

---

## 四、后续补拍棋盘格内参时的无缝升级命令

1. 直接打印已生成的 `runs/calibration/checkerboard_9x6_25mm_A4.png`（100% 原比例，A4 纸，9×6 内角点，单格 25 mm），严实贴在平整硬板上；
2. 保持镜头焦距与对焦环不变，用采集台「抓拍标定 (`Space`)」各拍 15~25 张不同角度照片，得到 `calib_manifest.csv`；
3. 按顺序执行两句即可升级高精度内参标定文件：
```powershell
python -m scripts.run_calibrate checkerboard --manifest <path/to/calib_manifest.csv> --cols 9 --rows 6 --square-mm 25 --output configs/intrinsics_checkerboard.json
python -m scripts.run_calibrate court --keypoints configs/court19_keypoints_20261211.json --intrinsics configs/intrinsics_checkerboard.json --output configs/calibration_court19_checkerboard.json --session-dir ..\..\land\session_20261211_072900_far_right
```
