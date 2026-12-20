"""Compile the launcher and rebuild setup from the cached runtime.zip."""

from __future__ import annotations

import argparse
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tomllib
import zipfile

from PIL import Image, ImageDraw

from runtime import HERE, ROOT, OUT, sha256


def write_icon() -> None:
    # A square rendition of lab_ui.PATHS["mark"] for Explorer and the Start menu.
    image = Image.new("RGBA", (256, 256))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((0, 0, 255, 255), radius=56, fill="#242622")
    for points in ([(3, 19), (9, 8), (14, 17), (20, 5)], [(4, 9), (9, 8), (14, 4)], [(14, 17), (20, 19)]):
        scaled = [(x * 10 + 12, y * 10 + 12) for x, y in points]
        draw.line(scaled, width=18, fill="#fcfbf5", joint="curve")
        for x, y in scaled:
            draw.ellipse((x - 9, y - 9, x + 9, y + 9), fill="#fcfbf5")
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
    subprocess.run([
        csc, "/nologo", "/target:winexe", "/platform:x64", "/optimize+", "/codepage:65001",
        "/reference:System.IO.Compression.dll", "/reference:System.Windows.Forms.dll",
        "/reference:System.Drawing.dll", "/win32icon:" + str(OUT / "MotionLab.ico"),
        "/out:" + str(OUT / "Pose2Sim.exe"), HERE / "Launcher.cs", OUT / "Payload.cs",
    ], check=True)


def app_files(preview: bool) -> dict[str, Path]:
    gui = ROOT / "pose2sim_pipeline_gui"
    if not (gui / "desktop.py").is_file():
        raise FileNotFoundError("Missing desktop.py")
    # Keep the allow list narrow. Workspaces, examples made by users and caches
    # must never be packaged, even when their Git ignore rules change.
    result = {p.relative_to(ROOT).as_posix(): p for p in sorted(gui.glob("*.py"))}
    result["verify_install.py"] = HERE / "verify_install.py"
    result["licenses/组件说明.txt"] = HERE / "third-party.txt"
    for name in (
        "docs/安装与迁移.md", "docs/动衡使用说明.md", "docs/实时分析.md",
        "docs/Kineo说明.md", "docs/ForcePose接入说明.md", "requirements-forcepose-lock.txt",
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
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    write_icon()
    compile_launcher(payload, version)
    size = manifest(payload, app_files(args.preview))
    subprocess.run([
        compiler(), "/V2", "/INPUTCHARSET", "UTF8", "/DOUTPUT=" + str(OUT),
        "/DVERSION=" + version, f"/DUNPACKED_KB={size}", HERE / "setup.nsi",
    ], check=True)
    setup = OUT / "MotionLab-Setup-x64.exe"
    digest = sha256(setup)
    setup.with_suffix(".exe.sha256").write_text(f"{digest}  {setup.name}\n", encoding="ascii")
    print(f"{setup} {setup.stat().st_size:,} bytes\nSHA-256 {digest}")


if __name__ == "__main__":
    main()
