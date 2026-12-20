# 动衡 MotionLab 0.3 · 家庭生物力学实验室

使用 Windows x64 安装包 `MotionLab-Setup-x64.exe`，安装后从桌面或开始菜单启动。首次选择数据目录时，可选择同时包含 `projects` 和 `outputs` 的已有工作区。主程序保留 `环境 → 项目 → 校准 → 视频 → 参数 → 运行` 的使用顺序。初次体验可载入四机位示例。

- [桌面版入门](docs/动衡使用说明.md) · [安装、换机与离线模型](docs/安装与迁移.md)
- [多机位预览、角速度与空间速度](docs/实时分析.md) · [Kineo 人体自标定](docs/Kineo说明.md)
- [逐帧校对与手动标点](docs/标点校对.md) · [关节方向、模型约束与空间指标](docs/关节指标.md)

「环境」分别检查基础分析与可选组件。进入「视频」可检查本地设备、导入录像或校对任意帧。「运行 → 骨架与速度」可直接拖动时间轴、组合机位、切换骨架和同时观察多个关节。OpenSim 回放需要配套模型、运动文件及几何资源。

开发环境可用 `python -m pose2sim_pipeline_gui.desktop`。独立解释器通过 `POSE2SIM_GUI_PYTHON` 指定，数据目录通过 `POSE2SIM_WORKSPACE` 指定。旧版界面仍可用 `launch_pose2sim_gui.bat` 启动。

## 数据目录

- `projects/`：用户项目、原始视频、校准视频、Pose2Sim 中间结果。
- `outputs/`：最终报告和 Pose2Sim 结果副本。

这些目录默认不会上传到 GitHub。

## 源码模式的原有环境

默认使用：

`D:\Application\Anaconda\envs\sports3d\python.exe`

该环境需要能导入 Pose2Sim、OpenSim、customtkinter、plotly、openpyxl，并可调用 ffmpeg。GUI 的环境页也提供“一键更新 Pose2Sim”和可见更新日志。

当前验证组合为 Python 3.11.15、Pose2Sim 0.10.51、OpenSim 4.5.2。0.10.50 起使用官方内参视频抽帧，旧项目仍支持普通棋盘格和已保存的场景点。默认不自动打开姿态编辑器，也不生成此组合下可能静止的 BVH 动画。OpenSim 模型、运动文件及中文报告照常输出。

详细操作见 [中文使用说明](docs/中文使用说明.md)。

## 可选的 ForcePose 受力估算

入口为 `运行 → 受力估算`，支持选择试次、机位、实际体重和时间范围，以及中文报告和 OpenSim 数据包导出。使用独立的 `sports3d_forcepose` 环境，不升级或重复安装主环境里的 Pose2Sim、Sports2D、OpenSim。

已通过作者历史官方链接取得并校验权重，在 510 帧单人动作上完成推理、原版代码数值对照和 OpenSim 数据回读。尚无测力台对照验证。另机首次使用时需准备独立环境和权重，缺少模型或检查未通过时禁止开始估算。

操作与维护见 [ForcePose 接入说明](docs/ForcePose接入说明.md)。
