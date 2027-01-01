# MotionLab · Android

手机端应用包名为 `cn.motionlab.capture`，最低 Android 10（API 29），面向 API 36。相机模式由 Camera2 与硬件编码器共同决定，安装成功不能证明目标镜头和帧率可用。操作前在实际照明下准备录像，并核对回传文件。

## 使用

1. 手机和电脑连入可互访的局域网。电脑打开「视频 → 现场采集 → 添加手机」。手机打开「MotionLab」，允许相机权限，扫描自己电脑显示的配对码。已配对手机会尝试自动重连。每部新手机使用新的配对码。
2. 扫码成功后保留取景，用于摆放手机。「已连接电脑」表示尚未录像。电脑分配机位，在机位旁「••• → 录像参数」选镜头、分辨率和帧率，分别检查「锁定对焦」和「锁定曝光」。如需录音，先在手机右上角菜单选择「允许电脑开启录音」，授予麦克风权限，再到电脑勾选录音。
3. 在支持的镜头上轻点取景画面对焦，长按锁定。再次点按可重新对焦，点「恢复自动」可解除锁定。长按不会同时锁定曝光。待机时点「暂停相机」释放相机并保持联网，手机或已连接电脑的待拍机位菜单都能「恢复相机」。若不希望电脑恢复相机，请断开连接。
4. 在电脑点「准备录像」，核对各机位实际参数，等勾选的锁定项都得到确认，再点「开始全部录像」。开录后不能手动改焦。准备或录像时点「隐藏画面」只隐藏本机取景，录像和电脑预览继续。调暗或恢复亮度的入口在待机时的右上角菜单、准备时的底部按钮和录像时的右上角。
5. 拍摄期间保持应用可见。电脑点「结束全部录像」后逐台核实。连接中断时查看本机录像状态，必要时点「结束本机录像」，仅结束这一机位。手机重新连接原电脑后会尝试续传。
6. 通过「手机原片」查看本机记录。若无法联网，可选「导出到文件夹」。完整录像的导出目录含 `video.mp4`、`meta.json`、`frames.jsonl` 和 `manifest.json`。未完整保存的目录仅导出现有文件，可能无法播放。复制整个目录，保持文件名不变。

**升级与历史记录**　结束录像、核对回收后，用相同签名的 APK 覆盖安装。两端同步更新以使用远程恢复和锁定检查。旧记录不补写缺少的相机参数。电脑「采集记录」分开标明传感器静态资料和单帧快照，二者可能冲突。内参与畸变读数仅供核对，不能代替正式录像标定。详见[手机采集](../docs/手机采集.md)。

**卸载、清除应用数据会丢失本机原片和配对信息。** 电脑接收回执表示资料已传到电脑。清理手机副本前，还要在对应项目核对机位、试次及文件可播放性。应用不会自动清理原片。重新配对其他电脑不会转交旧电脑所属的原片。

## Windows 构建与验证

使用 JDK 17、Gradle 8.13、Android SDK Platform 36 和 Build Tools 35.0.0。可在 `MotionLab-Local/build/android/` 下分别放置 `zulu*-jdk17*`、`gradle-8.13` 和 `sdk`，或指定 `JAVA_HOME`、`ANDROID_HOME` 并让 `gradle.bat` 可用。构建目录应已创建。首次构建需下载 Gradle 依赖和 Robolectric 的 Android 15 测试运行库。

在仓库根目录打开 PowerShell，使用装有桌面端测试依赖、Segno、FFmpeg 和 FFprobe 的环境。构建脚本会为当前进程设置工具路径。

```powershell
& .\android\build.ps1
& gradle.bat -p android :app:lintRelease --offline
python -B android/tests/desktop_interop.py
python -B android/tests/recording_interop.py
```

- `build.ps1` 运行单元测试、生成并验证签名 APK 和 SHA-256 文件，输出至 `MotionLab-Local/deliveries/MotionLab_<版本>/`。依赖就绪后可加 `-Offline`。Robolectric 可用环境变量 `MOTIONLAB_ROBOLECTRIC_SDK` 指定预先下载的测试 JAR 所在目录。
- 首次签名在 `%LOCALAPPDATA%\MotionLab\signing` 生成本机密钥、受当前 Windows 用户 DPAPI 保护的口令和证书指纹。后续更新需要相同签名。请妥善保留密钥和解密条件。密钥、凭据、工具缓存、测试资料和安装包均不提交 Git。
- `LaunchTest` 从尚未创建装饰视图的窗口启动，检查相机权限、重试和重新进入。`CameraPreviewTest` 检查亮度、色度、方向和缓冲区。`PairScannerTest` 验证配对码识别与临时放大请求的回退。变焦命令能否实际生效仍取决于设备。
- `FocusTest` 检查旋转与裁切后的对焦位置、重新对焦、过期回报和锁定失败。`CameraEvidenceTest` 检查静态资料与拍摄快照、缺失值、物理镜头和坐标系。合成数据无法证明设备实际执行了锁定，真机试拍后仍需逐帧核对。
- `ScreenTest` 使用 Android API 35 原生绘制与合成画面，输出到 `android/app/build/phone-ui/`。检查横屏、竖屏、异常、断网及安全边距。一般单元测试跳过需电脑服务的用例，由 `desktop_interop.py` 单独启用，在回环地址验证配对、证书指纹、重放拒绝、断点恢复与哈希。
- `recording_interop.py` 用合成变帧率视频和音频检查 Media3 封装与桌面读取。封装时间取整误差和模拟中断可解码帧数仅适用于该样本。相机、录音、厂商后台策略、热点互通及多机起止偏差需要真机独立验证。

依赖版本见 [app/build.gradle](app/build.gradle)，随 APK 分发的第三方声明和许可见 [third-party.txt](app/src/main/assets/third-party.txt)。
