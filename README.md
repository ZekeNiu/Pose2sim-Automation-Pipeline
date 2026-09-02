# Pose2Sim 中文自动化流水线

双击 `launch_pose2sim_gui.bat` 启动中文图形界面。该工具面向体能教练、康复师和非编程用户，按 `环境 → 项目 → 校准 → 视频 → 参数 → 运行` 引导完成 Pose2Sim 多机位分析、HTML 交互报告和 Excel 关节活动度输出。

## 数据目录

- `projects/`：用户项目、原始视频、校准视频、Pose2Sim 中间结果。
- `outputs/`：最终报告和 Pose2Sim 结果副本。

这些目录默认不会上传到 GitHub。

## 环境

默认使用：

`D:\Application\Anaconda\envs\sports3d\python.exe`

该环境需要能导入 Pose2Sim、OpenSim、customtkinter、plotly、openpyxl，并可调用 ffmpeg。GUI 的环境页也提供“一键更新 Pose2Sim”和可见更新日志。

详细操作见 [中文使用说明](docs/中文使用说明.md)。

## 可选的 ForcePose 受力估算

入口为 `运行 → 受力估算`，支持选择试次、机位、实际体重和时间范围，以及中文报告和 OpenSim 数据包导出。使用独立的 `sports3d_forcepose` 环境，不升级或重复安装主环境里的 Pose2Sim、Sports2D、OpenSim。

**当前状态（2026-09-02）：接入代码及隔离环境已准备，官方权重下载受 HTTPS 证书问题阻碍，尚未完成真实受力推理验收。** 缺少模型时界面禁止开始估算，不产生替代或模拟预测。可以通过界面的“使用已下载的官方模型”导入可信官方离线包。

操作与维护见 [ForcePose 接入说明](docs/ForcePose接入说明.md)。
