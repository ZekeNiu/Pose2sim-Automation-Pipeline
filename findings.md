# 发现记录

下文是早期环境和集成核验的历史记录。版本、路径与操作约定仅适用于记录时的工作。当前运行要求见[项目说明](README.md)，后续选型见[开发约定](AGENTS.md)。

- 当前目录初始只有 `projects/` 和 `outputs/`。
- 当前目录初始不是 Git 仓库。
- `D:\Application\Anaconda\envs\sports3d` 已安装 `pose2sim 0.10.43`。
- 同环境可导入 `opensim 4.5.1`、`customtkinter 5.2.2`、`PySide6`、`plotly 6.8.0`、`openpyxl 3.1.5`。
- 系统可找到 `ffmpeg`。
- 本机没有 `gh` 命令；发布只能先使用普通 Git，认证失败时需要用户处理凭据。
- 官方 Pose2Sim 输出：`.trc` 在 `pose-3d`，`.mot` 和 `.osim` 在 `kinematics`，日志为 `logs.txt`。

## ForcePose 核实（2026-09-02）
- 当前 sports3d：Python 3.11.15、Pose2Sim 0.10.49、OpenSim 4.5.2、NumPy 1.26.4；无 torch/timm/einops。
- GPU：RTX 5070 Ti Laptop，12 GB，驱动 581.57；推理需支持 Blackwell 的 PyTorch/CUDA 组合。
- 上游固定提交：1bfa0c477b00e7e940ab6419fcea121840a342a7；MIT。
- 官方二维模型：COCO17、81 帧、50 Hz、2d_81frames_t2.bin；输出 Fx1,Fy1,Fz1,Fx2,Fy2,Fz2，N/kg，Y 向上；没有 COP 或接触力矩预测。
- 官方推理屏幕归一化 X / width * 2 - [1,height/width]；翻转时交换左右关键点，并交换预测的两组三维力后平均。
- Pose2Sim 同步通过重命名 JSON 帧号实现；TRC/MOT 时间使用帧号/帧率，不能重置到零。
- 用户确认：隔离推理环境；先交付力估算和数据出口；不按动作名称限制；主界面不重复强调逆动力学限制。
- Pose2Sim.read_config_files/get_config_level 会递归扫描 Config.toml；扩展目录仅在 GUI 层排除还不够，内部配置必须另命名。当前为 pose_input_config.toml，直接传字典给官方二维识别函数。
- 新增参考文件也必须使结果过期，不能只校验上次记录的已有文件；当前比较上下文文件集合和内容哈希，未知视频帧偏移保留未知。
- 已确认 CUDA 12.8/PyTorch 2.8.0 可以在本机 RTX 5070 Ti 上实际执行张量运算。官方权重未取得，不能由此推断真实模型兼容及预测精度。
