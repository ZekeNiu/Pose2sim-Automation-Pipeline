Unicode True
RequestExecutionLevel user
ManifestDPIAware true
CRCCheck force
SetCompressor /FINAL zlib
SetDatablockOptimize off
ShowInstDetails nevershow

!include "MUI2.nsh"
!include "FileFunc.nsh"
!include "x64.nsh"
!define PRODUCT "MotionLab"
!define REGPATH "Software\Microsoft\Windows\CurrentVersion\Uninstall\MotionLab"
Name "${PRODUCT}"
OutFile "${OUTPUT}\MotionLab-Setup-x64.exe"
InstallDir "$LOCALAPPDATA\Programs\MotionLab"
BrandingText "MotionLab   ·   ${VERSION}"
VIProductVersion "${VERSION}.0"
VIAddVersionKey ProductName "MotionLab"
VIAddVersionKey FileDescription "MotionLab 桌面版安装程序"
VIAddVersionKey FileVersion "${VERSION}"
VIAddVersionKey LegalCopyright "MotionLab"
!define MUI_ICON "${OUTPUT}\MotionLab.ico"
!define MUI_UNICON "${OUTPUT}\MotionLab.ico"
!define MUI_ABORTWARNING
!define MUI_WELCOMEPAGE_TITLE "安装 MotionLab"
!define MUI_WELCOMEPAGE_TEXT "MotionLab$\r$\n$\r$\n安装包内含 Python、Pose2Sim、OpenSim 和 FFmpeg。初次使用姿态识别时需另行下载模型。$\r$\n$\r$\n安装程序仅为当前用户创建桌面与开始菜单快捷方式。首次启动时可选择存放视频和报告的目录。$\r$\n$\r$\n安装和解压时请预留约 3 GB 空间。"
!insertmacro MUI_PAGE_WELCOME
!define MUI_DIRECTORYPAGE_TEXT_TOP "请选择空的程序目录。旧项目和视频请留在原处，启动后可以选择原数据目录。"
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!define MUI_FINISHPAGE_RUN "$INSTDIR\MotionLab.exe"
!define MUI_FINISHPAGE_RUN_TEXT "启动 MotionLab"
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "SimpChinese"

Var portable

Function .onInit
  ${IfNot} ${RunningX64}
    MessageBox MB_ICONSTOP "MotionLab 需要 64 位 Windows。" /SD IDOK
    Abort
  ${EndIf}
  ${GetParameters} $0
  ClearErrors
  ${GetOptions} $0 "/PORTABLE" $1
  ${IfNot} ${Errors}
    StrCpy $portable 1
  ${EndIf}
FunctionEnd

Section
  AddSize ${UNPACKED_KB}
  StrLen $0 "$INSTDIR"
  ${If} $0 > 110
    MessageBox MB_ICONSTOP "安装目录过长，请选择更短的路径。" /SD IDOK
    SetErrorLevel 2
    Abort
  ${EndIf}
  FindFirst $0 $1 "$INSTDIR\*"
  ${While} $1 != ""
    ${If} $1 != "."
    ${AndIf} $1 != ".."
      FindClose $0
      MessageBox MB_ICONSTOP "请选择空目录。若已安装旧版本，请先卸载，工作区会保留。" /SD IDOK
      SetErrorLevel 3
      Abort
    ${EndIf}
    FindNext $0 $1
  ${EndWhile}
  FindClose $0
  SetOutPath "$INSTDIR"
  SetOverwrite off
  File "${OUTPUT}\MotionLab.exe"
  InitPluginsDir
  SetCompress off
  File "/oname=$PLUGINSDIR\runtime.zip" "${OUTPUT}\runtime.zip"
  SetCompress auto
  DetailPrint "正在校验并安装 Python 和生物力学分析组件，请稍候…"
  ClearErrors
  ExecWait '"$INSTDIR\MotionLab.exe" --install-runtime "$PLUGINSDIR\runtime.zip"' $0
  ${If} ${Errors}
  ${OrIf} $0 != 0
    MessageBox MB_ICONSTOP "运行时安装失败。请检查磁盘空间和安装包，详见本地 MotionLab 目录的 launch.log。" /SD IDOK
    SetErrorLevel 4
    Abort
  ${EndIf}
  Delete "$PLUGINSDIR\runtime.zip"
  !include "${OUTPUT}\install-files.nsh"
  SetOutPath "$INSTDIR"
  WriteUninstaller "$INSTDIR\Uninstall.exe"
  ${If} $portable == 1
    FileOpen $0 "$INSTDIR\.portable" w
    FileClose $0
  ${Else}
    CreateDirectory "$SMPROGRAMS\MotionLab"
    CreateShortcut "$SMPROGRAMS\MotionLab\MotionLab.lnk" "$INSTDIR\MotionLab.exe"
    CreateShortcut "$SMPROGRAMS\MotionLab\选择数据目录.lnk" "$INSTDIR\MotionLab.exe" "--choose-workspace"
    CreateShortcut "$DESKTOP\MotionLab.lnk" "$INSTDIR\MotionLab.exe"
    WriteRegStr HKCU "${REGPATH}" "DisplayName" "${PRODUCT}"
    WriteRegStr HKCU "${REGPATH}" "DisplayVersion" "${VERSION}"
    WriteRegStr HKCU "${REGPATH}" "DisplayIcon" "$INSTDIR\MotionLab.exe"
    WriteRegStr HKCU "${REGPATH}" "InstallLocation" "$INSTDIR"
    WriteRegStr HKCU "${REGPATH}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
    WriteRegDWORD HKCU "${REGPATH}" "NoModify" 1
    WriteRegDWORD HKCU "${REGPATH}" "NoRepair" 1
    WriteRegDWORD HKCU "${REGPATH}" "EstimatedSize" ${UNPACKED_KB}
  ${EndIf}
SectionEnd

Section "Uninstall"
  ClearErrors
  Delete "$INSTDIR\MotionLab.exe"
  ${If} ${Errors}
    MessageBox MB_ICONSTOP "请先退出 MotionLab，再运行卸载程序。" /SD IDOK
    SetErrorLevel 5
    Abort
  ${EndIf}
  StrCpy $2 0
retry:
  ClearErrors
  !include "${OUTPUT}\uninstall-files.nsh"
  ${If} ${Errors}
    ${If} $2 == 0
      StrCpy $2 1
      Sleep 1500
      Goto retry
    ${EndIf}
    MessageBox MB_ICONSTOP "仍有应用文件被占用。请关闭 MotionLab 和使用其 Python 运行时的程序，再次运行卸载程序。" /SD IDOK
    SetErrorLevel 5
    Abort
  ${EndIf}
  !include "${OUTPUT}\uninstall-folders.nsh"
  ReadRegStr $0 HKCU "${REGPATH}" "InstallLocation"
  ${If} $0 == "$INSTDIR"
  ${AndIfNot} ${FileExists} "$INSTDIR\.portable"
    Delete "$SMPROGRAMS\MotionLab\MotionLab.lnk"
    Delete "$SMPROGRAMS\MotionLab\选择数据目录.lnk"
    RMDir "$SMPROGRAMS\MotionLab"
    Delete "$DESKTOP\MotionLab.lnk"
    DeleteRegKey HKCU "${REGPATH}"
  ${EndIf}
  Delete "$INSTDIR\.portable"
  Delete "$INSTDIR\Uninstall.exe"
  RMDir "$INSTDIR"
SectionEnd
