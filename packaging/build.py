"""Compile the launcher and rebuild setup from the cached runtime.zip."""

from __future__ import annotations

import argparse
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tomllib
import zipfile

import sys

from runtime import HERE, ROOT, OUT, sha256


def write_icon() -> None:
    sys.path.insert(0, str(ROOT))
    try:
        from pose2sim_pipeline_gui.lab_brand import mark

        image = mark()
    finally:
        sys.path.pop(0)
    image.save(OUT / "MotionLab.ico", sizes=[(n, n) for n in (16, 24, 32, 48, 64, 128, 256)])


def compile_launcher(payload: Path, version: str) -> None:
    digest = sha256(payload)
    (OUT / "Payload.cs").write_text(
        f'[assembly: System.Reflection.AssemblyVersion("{version}.0")]\n'
        f'[assembly: System.Reflection.AssemblyFileVersion("{version}.0")]\n'
        'internal static class Payload { public const string Digest = "' + digest + '"; }\n',
        encoding="ascii",
    )
    csc = Path(os.environ["SystemRoot"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    subprocess.run(
        [
            csc,
            "/nologo",
            "/target:winexe",
            "/platform:x64",
            "/optimize+",
            "/codepage:65001",
            "/reference:System.IO.Compression.dll",
            "/reference:System.Windows.Forms.dll",
            "/reference:System.Drawing.dll",
            "/win32icon:" + str(OUT / "MotionLab.ico"),
            "/out:" + str(OUT / "MotionLab.exe"),
            HERE / "Launcher.cs",
            OUT / "Payload.cs",
        ],
        check=True,
    )


def compile_geometry() -> Path | None:
    """Optional x64 CPU acceleration. A source checkout also works without MSVC."""
    if sys.platform != "win32":
        return None
    program = Path(os.environ["ProgramFiles(x86)"])
    tool = program/"Microsoft Visual Studio/Installer/vswhere.exe"
    if not tool.is_file():
        return None
    versions = subprocess.check_output([tool, "-all", "-prerelease", "-products", "*",
                                        "-property", "installationPath", "-utf8"], encoding="utf-8")
    env = next((p for line in versions.splitlines() if line.strip()
                and (p := Path(line)/"VC/Auxiliary/Build/vcvars64.bat").is_file()), None)
    if not env:
        return None
    # Build the kernel with the static CRT. No compiler or additional DLL
    # installation is required on the target computer.
    command = f'call "{env}" >nul && cl.exe /nologo /LD /std:c++17 /EHsc /O2 /MT /fp:precise /utf-8 '
    command += f'"{HERE / "geometry.cpp"}" /link /OUT:motionlab_geometry.dll'
    subprocess.run(command, cwd=OUT, check=True, shell=True)
    return OUT/"motionlab_geometry.dll"


def app_files(preview: bool) -> dict[str, Path]:
    gui = ROOT / "pose2sim_pipeline_gui"
    if not (gui / "desktop.py").is_file():
        raise FileNotFoundError("Missing desktop.py")
    # Keep the allow list narrow. Workspaces, examples made by users and caches
    # must never be packaged, even when their Git ignore rules change.
    result = {p.relative_to(ROOT).as_posix(): p for p in sorted(gui.glob("*.py"))}
    result["pose2sim_pipeline_gui/motion_report.html"] = gui / "motion_report.html"
    result["pose2sim_pipeline_gui/screen_board.html"] = gui / "screen_board.html"
    for name in ("anatomy_atlas.npz", "bone_atlas.npz", "NOTICE.md", "names.tsv", "learning.json", "learning_NOTICE.md"):
        result["pose2sim_pipeline_gui/atlas/" + name] = gui / "atlas" / name
    result["verify_install.py"] = HERE / "verify_install.py"
    result["licenses/组件说明.txt"] = HERE / "third-party.txt"
    for name in (
        "docs/安装与迁移.md",
        "docs/MotionLab使用说明.md",
        "docs/手机采集.md",
        "docs/实时分析.md",
        "docs/实时空间标定.md",
        "docs/实时手机采集.md",
        "docs/实时运动数据.md",
        "docs/页内标定与选点.md",
        "docs/分析设置与参数核对.md",
        "docs/Kineo说明.md",
        "docs/校准集成与维护.md",
        "docs/标点校对.md",
        "docs/关节指标.md",
        "docs/ForcePose接入说明.md",
        "requirements-forcepose-lock.txt",
    ):
        if not (ROOT / name).is_file() and preview:
            print("Preview skipping", name)
            continue
        result[name] = ROOT / name
    for path in result.values():
        if not path.is_file() or not path.resolve().is_relative_to(ROOT):
            raise FileNotFoundError(path)
    return result


def manifest(payload: Path, files: dict[str, Path]) -> int:
    with zipfile.ZipFile(payload) as archive:
        names = archive.namelist()
        size = sum(info.file_size for info in archive.infolist())
    commands = []
    for name, path in files.items():
        folder, _, filename = name.rpartition("/")
        # NSIS drops forward slashes in SetOutPath, merging nested directories.
        folder = folder.replace("/", "\\")
        commands.append(f'SetOutPath "$INSTDIR\\{folder}"')
        commands.append(f'File "/oname={filename}" "{path}"')
        size += path.stat().st_size
    (OUT / "install-files.nsh").write_text("\n".join(commands), encoding="utf-8-sig")

    # Generate exact removal instructions. Leftover user files and data
    # directories are preserved even if someone copies them into the app.
    commands = []
    folders = set()
    for name in [*names, *files]:
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or any(c in name for c in '$:*?"\\'):
            raise ValueError(f"Invalid installation path: {name}")
        folders.update(str(parent) for parent in path.parents if parent.parts)
        commands.append('Delete "$INSTDIR\\' + name.replace("/", "\\") + '"')
    (OUT / "uninstall-files.nsh").write_text("\n".join(commands), encoding="utf-8-sig")
    commands = []
    for folder in sorted(folders, reverse=True):
        commands.append('RMDir "$INSTDIR\\' + folder.replace("/", "\\") + '"')
    (OUT / "uninstall-folders.nsh").write_text("\n".join(commands), encoding="utf-8-sig")
    return size // 1024 + 1


def compiler() -> str:
    makensis = os.environ.get("MAKENSIS") or shutil.which("makensis")
    if makensis:
        return makensis
    cache = Path(os.environ["LOCALAPPDATA"]) / "electron-builder/Cache/nsis"
    found = sorted(cache.glob("nsis-*/makensis.exe"))
    if not found:
        raise FileNotFoundError("Set MAKENSIS to the path of NSIS 3 makensis.exe")
    return str(found[-1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true", help="Allow drafts without the final documentation")
    args = parser.parse_args()
    payload = OUT / "runtime.zip"
    if not payload.is_file():
        raise FileNotFoundError(f"Restore the verified runtime cache at {payload} or run packaging/runtime.py first.")
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    write_icon()
    compile_launcher(payload, version)
    files = app_files(args.preview)
    geometry = compile_geometry()
    if geometry:
        files["pose2sim_pipeline_gui/motionlab_geometry.dll"] = geometry
    else:
        print("MSVC not found, using the NumPy geometry kernels.")
    size = manifest(payload, files)
    subprocess.run(
        [
            compiler(),
            "/V2",
            "/INPUTCHARSET",
            "UTF8",
            "/DOUTPUT=" + str(OUT),
            "/DVERSION=" + version,
            f"/DUNPACKED_KB={size}",
            HERE / "setup.nsi",
        ],
        check=True,
    )
    setup = OUT / "MotionLab-Setup-x64.exe"
    digest = sha256(setup)
    setup.with_suffix(".exe.sha256").write_text(f"{digest}  {setup.name}\n", encoding="ascii")
    print(f"{setup} {setup.stat().st_size:,} bytes\nSHA-256 {digest}")


if __name__ == "__main__":
    main()
