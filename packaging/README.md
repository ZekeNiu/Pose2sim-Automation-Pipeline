# Windows x64 桌面版构建

给用户的操作说明在 [安装与迁移](../docs/安装与迁移.md)。以下命令在源码根目录的 PowerShell 中运行。`outputs/` 只用于项目结果。本机构建、程序与交付资料放在独立的 `MotionLab-Local/` 中，不提交到 Git。

| 相对于 `MotionLab-Local/` 的路径 | 用途 |
| --- | --- |
| `build/` | 运行时缓存、编译工具、安装包暂存和隔离测试 |
| `apps/MotionLab-0.13.0/` | 供桌面快捷方式启动的免注册程序，各版本独立 |
| `deliveries/MotionLab_0.13.0/` | 本版验证通过的安装包、摘要和核验记录 |
| `MotionLab-阶段功能清单.html` | 运行 `python -B docs/checklist/render.py` 生成的离线清单 |

表中以 0.13.0 为例。后续版本按 `pyproject.toml` 的实际版本替换目录名。迁移旧构建目录时，先区分仍在使用的程序、构建缓存与待核验资料。增量构建可将已核对的 `runtime.zip` 放入 `MotionLab-Local/build/` 后直接复用。

## 手机采集依赖

0.13.0 需使用本版锁定清单对应的运行时，包含 PyAV、cryptography、cffi、pycparser 和 segno。旧版缓存不含完整的配对依赖。桌面自检会验证内置库和设备证书加载，不需要手机。配套 Android 应用由 [独立构建脚本](../android/build.ps1) 生成，APK、摘要与电脑安装包同目录存放。签名密钥和配对资料不进入分发包或 Git。

## 增量构建

已有 `runtime.zip` 时，只需 Python 3.14、Pillow、Windows .NET Framework 4.x C# 编译器和 NSIS 3 Unicode。默认使用 PATH 中的 `makensis.exe` 或 electron-builder 本地 NSIS 缓存，也可用 `MAKENSIS` 指定可执行文件。

```powershell
python -B -X utf8 packaging\build.py
python -B -X utf8 packaging\test_setup.py
```

构建会在 `MotionLab-Local/build/` 生成 `MotionLab-Setup-x64.exe` 和同名 `.sha256` 文件。开发中暂缺部分说明文档时可对构建命令加 `--preview`，此命令也会重建同名暂存包。只有在所有文件齐备、去掉该标志并重新验证后才可交付。构建根目录中的 `MotionLab.exe` 是中间产物，需与安装器展开的目录树配套运行。

`test_setup.py` 使用全新的临时安装目录、工作区和精简 PATH。脚本以 `/S /PORTABLE` 静默安装，跳过注册表和系统快捷方式，检查启动器、真实 OpenSim 模型、示例视频、Caliscope、桌面窗口和工作区保留，并验证环境管理菜单和联合校准选项。最后运行卸载程序并清理临时测试目录。加 `--keep` 可保留安装副本。加 `--model-home <目录>` 可使用已校验的平衡档模型执行完整示例，目录应为 `hub` 的上一级。

要生成便于直接运行的本机免注册副本，使用 `python -B -X utf8 packaging\test_setup.py --portable --portable-name MotionLab-0.13.0`。程序写入 `MotionLab-Local/apps/MotionLab-0.13.0/` 并保留验证过的目录，入口为 `MotionLab.exe`。已有同名目录时会停止，避免覆盖旧副本。此模式不写系统快捷方式，验证通过后需将本机已有的 MotionLab 桌面快捷方式、工作目录和图标一并更新到新目录，并从快捷方式核实实际运行版本。

### 交付后收尾

- 把通过验证的安装包、摘要与核验记录归入 `MotionLab-Local/deliveries/MotionLab_0.13.0/`。核对归档包的 SHA-256 后，可回收同内容的暂存包。再次运行 `test_setup.py` 前，先构建当前源码，或在源码与交付版本相符时把该版安装包和摘要放回 `MotionLab-Local/build/`。验证脚本会核对源码与安装内容。
- 保留 `build/runtime.zip` 供增量构建，按重建成本决定下载缓存的去留。保留 `apps/` 下当前和上一稳定版的完整程序。核对运行进程、桌面入口、程序版本及回退依赖后再处理旧安装包。移走程序后，指向旧路径的快捷方式也需更新。
- 清理更早的免注册程序前，核对 `.portable`、程序版本、用户新增文件和回退依赖。优先使用对应版本的卸载程序。
- 按[工作空间管理](../docs/工作空间管理.md)复核临时安装、开发候选及测试资料。保留仍被复测读取的输入和关键证据。

构建机有 Visual Studio 2022 或更新版的 MSVC x64 工具时，打包器将 `geometry.cpp` 编译为本机显示加速库，并将它列入安装、卸载清单。MSVC 仅用于构建。找不到工具链时使用 NumPy 与 SciPy 实现。运行速度随构建方式而异，发布验证应记录实际加载的实现。

## 从头构建运行时

构建机还需 [uv](https://docs.astral.sh/uv/)、Gyan FFmpeg 8.1.1 full x64 和联网能力。FFmpeg 目录需保留原包的 `README.txt`、`LICENSE` 与 `bin` 子目录。以下步骤使用全新、独立的 uv 目录，保留现有 Python 与 Conda 环境。

```powershell
$out = Join-Path (Get-Location) 'MotionLab-Local\build'
New-Item -ItemType Directory -Force -Path $out | Out-Null
$env:UV_CACHE_DIR = Join-Path $out 'uv-cache'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $out 'uv-python'
$env:UV_LINK_MODE = 'copy'
uv --no-config python install 3.11.15 --no-registry --no-bin
$py = Join-Path $env:UV_PYTHON_INSTALL_DIR 'cpython-3.11.15-windows-x86_64-none\python.exe'
uv --no-config pip install --index-url https://pypi.org/simple --python $py --no-deps --target "$out\pypi" -r packaging\runtime-versions.txt
python -B -X utf8 packaging\runtime.py
python -B -X utf8 packaging\build.py
python -B -X utf8 packaging\test_setup.py
```

构建时若有已校验的官方包，可通过 `--opensim-archive` 传入 `opensim-4.5.2-py311np125.conda`，通过 `--pose2sim-wheel` 传入 `pose2sim-0.10.51-py3-none-any.whl`，通过 `--ffmpeg-dir` 指定 FFmpeg 的 `bin`。构建程序会检查固定的摘要。没有本地副本时，前两项会从原发行渠道下载。

## 复核要点

- 使用独立 CPython、按 PyPI 包的 RECORD 清单提取的依赖和 OpenSim 官方二进制。Qt 仅保留桌面与 Caliscope 需要的动态模块。两个 OpenCV 分发包共同拥有 `cv2`，运行采用 contrib 4.11.0.86。若 uv 安装顺序造成 RECORD 校验失败，应在上述专用目标目录重新安装指定 contrib 版本后重试。
- OpenSim 的官方 Conda 包构建标记为 NumPy 1.25，本项目运行时沿用经案例验证的 NumPy 1.26.4。修改科学计算依赖后需复跑完整四机位示例。依赖列表固定版本，未锁定所有平台轮子的散列，不保证字节级可复现。
- 打包器仅取应用模块、指定文档、独立运行时与 Pose2Sim 官方示例。用户项目、模型缓存、服务凭证、旧环境脚本和现场标定资料不在清单内。
- 对外分发前复核 Qt、FFmpeg、PyAV 及其依赖、MSVC 和其他第三方组件的再分发及对应源码提供义务，见 [组件说明](third-party.txt) 和 [Microsoft 运行库分发说明](https://learn.microsoft.com/en-us/cpp/windows/redistributing-visual-cpp-files?view=msvc-170)。发布时还应在目标电脑复测图形驱动、真实摄像头、用户数据存取和卸载流程。
