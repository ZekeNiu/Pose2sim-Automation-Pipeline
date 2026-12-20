# ForcePose 接入与维护

## 交付状态（2026-12-20）

已实现中文界面、独立安装器、姿态准备、官方模型推理适配、报告和 OpenSim 数据出口。**尚未通过真实预训练模型的端到端验收，不应宣称已经可用于正式受力分析。**

阻碍是官方 `https://prism.eecs.umich.edu/natlouis/forcepose/coco_2d.tar.gz` 下载的证书验证失败。Windows 报证书过期，Python 报证书链无效。正常 HTTPS、其他官方主机、本机已有文件及归档查询均未取得可验证模型。未关闭 TLS 验证，未使用随机权重替代。

界面会显示“推理组件已安装，尚缺官方模型”，禁用开始按钮。其他 Pose2Sim/Caliscope 功能不依赖此模型。

升级后使用真实 180 帧短视频完成单机位姿态识别，得到 150 个 50 Hz、17 点二维输入样本。该检查不涉及受力预测。组件自检通过时，导入本地模型不再强制联网下载源码或重新安装依赖。主环境 Pose2Sim 版本变更会使专用二维识别缓存失效；动作分析重跑保留受力输出。

## 用户操作

1. 选择项目、导入视频，进入“运行 → 受力估算”。
2. 选择试次及一个机位，填写本次实际体重。时间范围可留空。
3. 第一次点击“安装 ForcePose 组件”；有可信官方离线模型时点击“使用已下载的官方模型”。
4. 就绪后点击“开始受力估算”。界面显示检查资料、准备姿态、估算受力、生成结果四步，可取消和重试。
5. 通过结果按钮查看中文报告、导出 OpenSim 数据包、打开结果目录。

`i` 中保留具体步骤、机位建议、单位及模型验证范围；不按动作类型禁止运行。首次不会自动填入未知的 70 kg。多人检测不会静默选择第一个人。

## 环境与上游

- 主环境：`D:\Application\Anaconda\envs\sports3d\python.exe`，Python 3.11.15、Pose2Sim 0.10.51、OpenSim 4.5.2。主环境升级与受力模块的安装分开进行。
- 独立环境：`D:\Application\Anaconda\envs\sports3d_forcepose\python.exe`，Python 3.11.16、torch 2.8.0+cu128、torchvision 0.23.0+cu128、NumPy 1.26.4、timm 0.4.12、einops 0.4.1。冻结清单为 `requirements-forcepose-lock.txt`。
- 独立环境不安装 Pose2Sim、Sports2D、OpenSim。二维识别由原 `sports3d` 子进程执行。`POSE2SIM_FORCEPOSE_PYTHON` 可指定独立解释器；主环境继续使用 `POSE2SIM_GUI_PYTHON`。
- 官方仓库：<https://github.com/MichiganCOG/ForcePose>，提交固定为 `1bfa0c477b00e7e940ab6419fcea121840a342a7`，保存在忽略目录 `tools/forcepose/`，保留上游 MIT 许可证。
- 权重：`tools/forcepose/checkpoint/coco_2d/2d_81frames_t2.bin`。正常 HTTPS 下载或用户提供可信本地模型包；记录来源及 SHA256。候选模型先严格加载验证，通过后才替换当前模型，失败不破坏旧模型。
- `torch.load(weights_only=True)`，只放行原始检查点需要的已知 NumPy 数据类型，不使用任意 pickle 加载。
- 推理时核对上游 `common/model_poseformer.py` 的标准化 LF 内容 SHA256：`0c85af816fe0cab96ed07d10e0eb2e223fc70b09b685289855ea0b82c854ca27`。

## 输入与时间约定

- 单次、单人、单机位；优先 `pose-associated`，其次 `pose-sync`、`pose`。视频变更后不复用更早的检测结果。
- 没有现成姿态时，在 `projects/<试次>/forcepose/pose_input/<内容标识>/` 建立独立二维识别工作区。只调用官方 `estimate_pose_all`，不做校准/三维/IK。
- 内部设置记录必须命名 `pose_input_config.toml`，**不能叫 `Config.toml`**：Pose2Sim 会递归查找这个名称，把内部工作区误当批处理试次。GUI 状态和输出镜像也排除 `forcepose`、`caliscope_workspace`。
- 单独保存 `forcepose/settings.json`，不向用户项目的 Pose2Sim 官方 Config 增加 ForcePose 字段。
- 支持已知 COCO17、HALPE26、COCO133 顺序的映射。原始 JSON 保留各点置信度；低于 0.3 或非有限坐标视为缺点，不补造缺失身体部位。
- 只插值不超过 0.1 秒的内部缺口，端点不外推；长缺口/不连续时间断开。每段至少 81 个、50 Hz 样本。降采样先做 22.5 Hz 抗混叠滤波，再线性重采样。
- 屏幕坐标按官方公式 `xy / width * 2 - [1, height / width]`，支持手机旋转元数据。推理使用 81 帧中心窗口、首尾各 40 帧 edge padding、官方左右关键点交换与左右力通道交换后平均。
- 非零起点不重置，50 Hz 网格仍沿原时间轴。同步/关联 JSON 使用 Pose2Sim 帧号和明确帧率；原视频帧映射只有在与原始 JSON 内容匹配、至少两帧支持同一偏移时才确认，否则保留未知。
- 原始未同步 JSON 使用视频时间戳。不会为了匹配运动文件而截成相同长度或重置起点。
- 视频、姿态、Config、时间参考、模型、适配代码和设置均参与内容签名；新同步结果、新时间参考、输入或体重变化会使旧结果过期。检查在后台运行，避免大视频校验阻塞窗口。

## 输出约定

- 项目中间目录：`projects/<试次>/forcepose/`。最终目录：`outputs/<项目>/forcepose/<试次相对路径>/<机位>/<本次运行标识>/`。
- 只有完整成功、输入未变更的运行才更新 `latest.json`。取消或失败不清理原有 Pose2Sim 结果，不覆盖上次成功报告。
- 中文离线 HTML 默认两侧垂直力，可切换 X/Y/Z/全部及 N、N/kg。CSV/Excel 保留全部六路原始预测及体重换算数值，不强制截断负值或“美化”曲线。
- CSV 记录 time、segment、source_frame、六路 N/kg、六路 N、边界补帧标记。原始帧号在重采样后可能为小数；未知映射为空。
- `metadata.json` 记录输入哈希、模型版本/哈希、体重、坐标、通道、有效片段、时间来源、缺口处理、运行设备；长清单完整保存在 JSON 中，不让 Excel 单格长度限制截断唯一记录。
- `.sto` 使用 N，每个连续片段单独一个文件，时间严格递增，不跨缺口连接。六路为官方 `[Fx1,Fy1,Fz1,Fx2,Fy2,Fz2]`；1/2 保留官方左/右测力台定义，Y 为垂直，X/Z 为模型参考水平轴，**不是已配准的项目 OpenSim 地面坐标**。
- 不输出虚构压力中心或接触力矩，不生成逆动力学/ExternalLoads 配置。
- OpenSim 数据包为独立导出快照，收集本试次 `.osim`、`.mot`、Geometry 及力文件。记录运动时间范围；只有明确共享 Pose2Sim 时间参考时记录重叠区间，未知同步不假定成立。重复导出不会残留上次已删除的运动文件。

## 验证与尚待完成

已验证：107 项回归测试、编译；本机 OpenSim 4.5.2 读取测试 STO 的 100 行、6 力列、2.0 秒非零起点及 N 换算；主环境独立识别真实 3 秒视频得到 180 帧姿态、150 个 50 Hz 输入样本；现有项目关联姿态的 0.02–10.20 秒时间范围；原生 GUI 常规/125% 缩放截图、滚动说明；浏览器桌面/390 像素宽度、方向和单位切换。

窗口中心、翻转规则的确定性小模型算法测试在 CPU/GPU 一致；RTX 5070 Ti 的 CUDA 运算通过。**这些不是官方权重推理验证，也不是实际测力精度验证。** 报告/文件测试使用的合成数据只在测试临时目录，不作为用户分析输出。

取得官方模型后仍必须：严格加载真实检查点、运行真实项目、和官方同输入推理逐项比对、比较 CPU/GPU 数值误差、再次核对导出运动/力时间对应关系。若检查点包含未放行类型，先核查官方保存代码，不要直接关闭安全加载。

验证入口：主环境运行 `python -m pytest`、`python -m compileall -q pose2sim_pipeline_gui tests scripts`；`scripts/verify_forcepose_ui.py` 只截自身窗口并检查非空；独立环境运行 `scripts/verify_forcepose_windows.py` 仅检验算法，不接受替代真实模型验收。

## 升级与回退

1. 当前功能属于可选接入；不在主环境升级 PyTorch 或 OpenSim，不修改上游源码。
2. 升级模型前同时核查提交、模型结构、输入关键点、训练帧率、归一化、翻转、单位和通道；更新 pin、源代码哈希、锁定依赖、测试及 `ADAPTER_VERSION`，旧预测保留但标为过期。
3. 上游下载恢复后优先正常 HTTPS；来源/权重哈希写入记录，不使用来源不明镜像或关闭证书验证。
4. 暂时停用只需不选择“受力估算”，原动作分析不依赖独立模型。完全移除时先移除 `app.py` 的面板引用和入口，再删除 GUI 自有 ForcePose 模块；保留用户已有输入、结果和校准资料。独立环境的删除须单独明确确认，不删除 `sports3d`。
5. 代码、测试、说明可提交；模型、环境、`projects/`、`outputs/`、测试截图均不可提交。**每次代码修改后更新恢复提示词，并提交、推送 GitHub，提交说明记录原因、验证及未完成项。**

参考：[官方模型代码](https://github.com/MichiganCOG/ForcePose/blob/1bfa0c477b00e7e940ab6419fcea121840a342a7/common/model_poseformer.py)、[官方预处理/推理](https://github.com/MichiganCOG/ForcePose/blob/1bfa0c477b00e7e940ab6419fcea121840a342a7/run_poseformer_force.py)、[PyTorch 安装组合](https://pytorch.org/get-started/previous-versions/)。
