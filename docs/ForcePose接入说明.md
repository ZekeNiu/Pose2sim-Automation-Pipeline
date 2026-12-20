# ForcePose 单机位受力估算

**本机已通过官方权重的推理与导出验证。** 目前没有同步测力台数据，无法报告模型在用户动作中的实际误差。结果属于实验性估计，适合观察曲线和检查处理流程。导出文件缺少压力中心、自由力矩和项目地面坐标配准，不能直接作为 OpenSim 逆动力学外力。

## 在动衡中使用

1. 在 **环境 → ForcePose → 管理** 中选择 **检查环境**。也可以先选择项目和试次，打开 **运行 → 受力估算**，点击 **检查组件**。当前工作区已有可用环境时跳过安装。
2. 新机器可选择 **安装或修复**。首次安装需联网下载约 220 MiB 的模型包，若缺少独立推理环境还需下载数 GB 的 PyTorch 依赖。已有官方文件时可选择 **导入官方模型**。组件和源码已齐备时导入无需联网。
   使用外部 Conda 或自行指定的解释器时，动衡只准备工作区内的代码与权重。外部环境缺依赖时，请在原环境管理器中修复。移除独立环境不会移除模型权重。
3. 选一个机位，填写本次实际体重。时间范围留空即可分析完整视频。优先选择全身清晰、无遮挡且只出现一人的机位。
4. 点击 **开始受力估算**。如需要重新识别二维姿态，处理时间会增加。遇到多人或持续遮挡时先检查资料。
5. 打开 **查看结果**，切换方向和单位。**导出 OpenSim 数据包** 会复制模型、运动文件、几何信息和估算力文件。导出后查看包内说明及时间范围。

## 模型、来源与安装

权重来自 [MichiganCOG/ForcePose 旧版官方 README](https://github.com/MichiganCOG/ForcePose/blob/c1b46605e5399725328a5efee5903dd525dc20d7/README.md#testing) 的 [Google Drive 链接](https://drive.google.com/file/d/1kf14T4UrqEO6zCVF6RSg1IEh0bh5-Crw/view?usp=sharing)。[上游在 2024 年更换了下载地址](https://github.com/MichiganCOG/ForcePose/commit/04b9405b44af01a87e404a219b5cfd8556527e67)。本机复测时大学服务器未通过 TLS 证书验证，程序会依次尝试大学站和作者原始地址，两者均要求 HTTPS 证书校验通过。程序在下载、导入与实际加载时校验对应文件。校验失败会保留已有模型。

| 文件 | 字节数 | SHA-256 |
|---|---:|---|
| `coco_2d.tar.gz` | 230871040 | `18475448b2c390b29ebf158fdb8ee98f429698a0700153bb0bc5511b3a645fe7` |
| `2d_81frames_t2.bin` | 115431137 | `bc54747614a649c28768391682a77b3a45188045226ddcf429d019bee8e73eb0` |

官方历史包实际为未压缩 TAR。包内包含两个同等大小的模型，本程序只加载 81 帧、阈值数为 2 的 `2d_81frames_t2.bin`。模型保存在工作区 `tools/forcepose/checkpoint/coco_2d/`，同目录的 `source.json` 记录安装来源和文件校验值。新机器只需从 [固定版本](https://github.com/MichiganCOG/ForcePose/tree/1bfa0c477b00e7e940ab6419fcea121840a342a7) 取推理类和 MIT 许可证，无需 Git。推理源码统一换行符后按 SHA-256 比对，预期值为 `0c85af816fe0cab96ed07d10e0eb2e223fc70b09b685289855ea0b82c854ca27`。

模型通过 `torch.load(weights_only=True)` 加载，仅放行已核对的 NumPy 数据类型和原训练器保存的随机状态。原包有四个 `head_score` 参数，发布版网络没有对应模块，程序核对其名称后略去这四项。所有推理所需参数均须严格匹配，包括 `head_grf`。检查点和模型源码校验失败时不运行推理。

主运行环境负责视频与二维识别，受力模型在独立进程内运行。安装版优先查找工作区的 `tools/forcepose-env`，也能复用已有的 `sports3d_forcepose` Conda 环境。可用 `POSE2SIM_FORCEPOSE_PYTHON` 明确指定独立解释器。没有 Conda 时使用应用自带 Python 建立独立虚拟环境。依赖清单 `requirements-forcepose-lock.txt` 取自程序目录。Kineo 使用单独的 `tools/kineo-env`。

## 输入与时间

- 每次仅估算一个机位。优先使用试次中的 `pose-associated`，再查找 `pose-sync` 和 `pose`。缺少可复用结果时，在 `projects/<试次>/forcepose/pose_input/` 单独生成二维姿态，保留主项目设置。无需校准、三维重建或逆运动学。
- 输入支持已知的 COCO17、HALPE26、COCO133 布局。置信度低于 0.3 或坐标无效时标记为缺失。只插值不超过 0.1 秒的内部缺口，长缺口分段处理。每个片段在 50 Hz 下至少需要 81 个连续有效样本。
- 高于目标帧率的资料先做抗混叠滤波，再做线性重采样。按官方公式 `xy / width * 2 - [1, height / width]` 归一化。使用 81 帧中心窗口，并对水平翻转后的姿态交换左右关键点、对输出交换测力台通道后取平均。每段首尾各 40 个样本使用边界补帧，这两段各约 0.8 秒，解读峰值时须留意。
- 已同步或关联的姿态使用 Pose2Sim 帧号和项目帧率，保留时间原点。原始姿态使用视频时间戳。至少两个可唯一匹配的原始检测帧给出同一偏移时才记录原视频帧号。偏移未知时留空。
- 更改视频、姿态、标定目录外的主配置、时间参考、体重、模型或参与签名的适配代码后，需要重新估算。旧结果仍保留在各自目录中。

## 输出与验证

结果目录为 `outputs/<项目>/forcepose/<试次相对路径>/<机位>/<本次运行标识>/`。中文 HTML 默认展示两侧垂直力。CSV 和 Excel 提供六路原始 N/kg、按体重换算的 N、片段号、原视频帧号及边界补帧标记。负值保留原样。每个有效片段生成单独的 STO 文件，时间严格递增。通道顺序为 Fx1、Fy1、Fz1、Fx2、Fy2、Fz2，沿用上游两块测力台的定义。Y 表示模型参考系垂直方向。时间基准、模型哈希、处理设置和参考文件见 `metadata.json`。

2026-12-20 使用现有试次的隔离副本验证。试次配置中体重为 80 kg，仅用于换算测试，未独立核实体重。使用已有单人二维姿态，共取得 510 个 50 Hz 样本，时间 0.02 至 10.20 秒。独立推理环境为 Python 3.11.16、PyTorch 2.8.0+cu128、NumPy 1.26.4、timm 0.4.12、einops 0.4.1。

| 检查 | 实测结果 |
|---|---|
| 官方对照 | 使用相同的 17 点输入和官方第 48 轮权重，直接调用上游 `UnchunkedGenerator`、`eval_data_prepare` 与 `evaluate` 的预测分支。3060 个数值均为有限数 |
| 最大绝对差 | 本程序 CUDA 相对官方 CUDA 为 1.91 × 10⁻⁶ N/kg，CPU 相对官方 CUDA 为 5.72 × 10⁻⁶ N/kg |
| 文件输出 | 已生成 HTML、Excel、CSV、STO 和 OpenSim 数据包。OpenSim 读回 510 行、6 个力通道，换算值最大差小于 0.00004 N |
| 时间检查 | 同一试次运动文件时间为 0.01666667 至 10.18333333 秒，共同时段为 0.02 至 10.18333333 秒 |

上述数字验证软件对同一输入的计算一致性。单机位姿态误差、实测受力误差及运动范围外的泛化能力仍需实测。同一试次时间范围重合也无法证明设备曝光同步或空间坐标已配准。

可核查 [官方模型类](https://github.com/MichiganCOG/ForcePose/blob/1bfa0c477b00e7e940ab6419fcea121840a342a7/common/model_poseformer.py)、[官方评估过程](https://github.com/MichiganCOG/ForcePose/blob/1bfa0c477b00e7e940ab6419fcea121840a342a7/run_poseformer_force.py#L603-L654) 和 [训练数据归一化](https://github.com/MichiganCOG/ForcePose/blob/1bfa0c477b00e7e940ab6419fcea121840a342a7/data/prepare_data_force_pose.py#L142-L152)。
