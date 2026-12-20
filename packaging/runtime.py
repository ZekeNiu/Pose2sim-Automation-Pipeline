"""Build the Windows x64 offline payload. The builder uses Python 3.14 for tar.zst."""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.metadata as metadata
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import urllib.request
import zipfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "outputs" / "_installer"
LOCK = HERE / "runtime-versions.txt"
SITE = "runtime/Lib/site-packages/"
CPYTHON = "cpython-3.11.15-windows-x86_64-none"
P2S = "pose2sim-0.10.51-py3-none-any.whl"
OSIM = "opensim-4.5.2-py311np125.conda"
SOURCES = {
    OSIM: (
        "https://conda.anaconda.org/opensim-org/win-64/" + OSIM,
        "80485419651431987384ed6a2f0e90782a9929b41eeb3b5ffc2c2d8df44e5de7",
    ),
    P2S: (
        "https://files.pythonhosted.org/packages/58/43/31b264fa2e27ace239a9a5ad0fef433459d1c6f4d671c2ba39a17dd741ce/" + P2S,
        "8dd638dab1d76d70a2da8590acd6317d73a3a12b03d77320e536567f747c0693",
    ),
    "OpenSim.txt": (
        "https://raw.githubusercontent.com/opensim-org/opensim-core/4.5.2/LICENSE.txt",
        "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
    ),
    "MarkerEnhancer.txt": (
        "https://raw.githubusercontent.com/stanfordnmbl/marker-enhancer/main/LICENSE",
        "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
    ),
    "Qt-LGPL-3.0.txt": (
        "https://raw.githubusercontent.com/qt/qtbase/v6.11.1/LICENSES/LGPL-3.0-only.txt",
        "da7eabb7bafdf7d3ae5e9f223aa5bdc1eece45ac569dc21b3b037520b4464768",
    ),
    "Qt-GPL-3.0.txt": (
        "https://raw.githubusercontent.com/qt/qtbase/v6.11.1/LICENSES/GPL-3.0-only.txt",
        "8ceb4b9ee5adedde47b31e975c1d90c73ad27b6b165a1dcd80c7c545eb65b903",
    ),
}
GYAN = {
    "ffmpeg.exe": "09948d4cdd0650da6ff5a87577469f2a218dc2615ae379f8f734d24c49de0f73",
    "ffprobe.exe": "a6618e99bb58869ded3c6f37b53aa1a8d701c3591dbb7b5b317d47369c112be2",
}


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def source(name: str, cached: Path | None = None) -> Path:
    url, digest = SOURCES[name]
    local = OUT / name
    if not local.exists() and cached and cached.is_file():
        local = cached
    if not local.exists():
        print(f"Downloading {url}", flush=True)
        part = local.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=60) as response, part.open("wb") as handle:
            shutil.copyfileobj(response, handle)
        if sha256(part) != digest:
            raise ValueError(f"Unexpected digest: {name}")
        part.replace(local)
    if sha256(local) != digest:
        raise ValueError(f"Unexpected digest: {name}")
    return local


def include(path: str) -> bool:
    parts = path.split("/")
    if any(p in {"", ".", "..", "test", "tests", "__pycache__"} for p in parts):
        return False
    if ":" in path or "\\" in path or path.endswith((".pyc", ".pyo", ".pdb", ".whl", ".pyi", ".lib")):
        return False
    if parts[-1] in {"direct_url.json", "REQUESTED", "uv_cache.json"}:
        return False
    if path.startswith(("bin/", "Scripts/", "onnxruntime/datasets/", "matplotlib/mpl-data/sample_data/")):
        return False
    if parts[0] == "PySide6":
        if len(parts) > 2:
            if parts[1] == "plugins":
                return parts[2] in {
                    "platforms", "styles", "tls", "networkinformation", "iconengines",
                    "imageformats", "renderers", "geometryloaders", "sceneparsers",
                } and "pdf" not in parts[-1].lower()
            return parts[1] == "support"
        if parts[1].startswith("Qt"):
            return bool(re.fullmatch(
                r"Qt6?(3D(Core|Render|Input|Logic|Animation|Extras)|Core|Widgets|Gui|"
                r"Svg|SvgWidgets|PrintSupport|OpenGL|OpenGLWidgets|Xml|Network|"
                r"Concurrent|Qml|QmlModels|QmlMeta|Quick|QmlWorkerScript|ShaderTools|Test)"
                r"\.(dll|pyd)", parts[1]
            ))
        return not parts[-1].startswith(("av", "swresample", "swscale")) and not path.endswith(".exe")
    return True


def add_python(z: zipfile.ZipFile, python: Path) -> None:
    version = subprocess.check_output([python / "python.exe", "-IB", "--version"], text=True).strip()
    if version != "Python 3.11.15":
        raise RuntimeError(f"Expected portable CPython 3.11.15, got {version}")
    for file in sorted(python.rglob("*")):
        name = file.relative_to(python).as_posix()
        if not include(name) or not file.is_file() or file.is_symlink():
            continue
        if "/" not in name:
            if name not in {"python.exe", "pythonw.exe", "LICENSE.txt", "BUILD"} and not name.endswith(".dll"):
                continue
        elif not name.startswith(("Lib/", "DLLs/", "tcl/")):
            continue
        if name.startswith("Lib/site-packages/") and not name.startswith((
            "Lib/site-packages/pip/", "Lib/site-packages/pip-26.1.2.dist-info/",
            "Lib/site-packages/setuptools/", "Lib/site-packages/setuptools-82.0.1.dist-info/",
            "Lib/site-packages/_distutils_hack/", "Lib/site-packages/distutils-precedence.pth",
        )):
            continue
        z.write(file, "runtime/" + name)


def add_wheels(z: zipfile.ZipFile, site: Path) -> None:
    # Use package membership and hashes from RECORD. Never walk a development
    # environment or copy its incidental files, launcher scripts or caches.
    site = site.resolve()
    installed = {dist.name.lower(): dist for dist in metadata.distributions(path=[str(site)])}
    for item in LOCK.read_text(encoding="utf-8").splitlines():
        package, version = item.split("==")
        dist = installed.get(package.lower())
        if not dist or dist.version != version or not dist.files:
            raise ValueError(f"Missing {item} from {site}")
        for entry in dist.files:
            name = str(entry)
            if not include(name):
                continue
            if package == "opencv-python" and name.startswith("cv2/"):
                # Both wheels own cv2. Pose2Sim needs the contrib build for ArUco.
                continue
            if SITE + name in z.NameToInfo:
                continue
            file = site / name
            if not file.resolve().is_relative_to(site):
                raise ValueError(f"Unexpected path: {name}")
            if not entry.hash:
                if not name.endswith(".dist-info/RECORD"):
                    raise ValueError(f"Missing hash for {name}")
            else:
                expected = base64.urlsafe_b64decode(entry.hash.value + "==").hex()
                if entry.hash.mode != "sha256" or sha256(file) != expected:
                    raise ValueError(f"Modified package file: {name}")
            z.write(file, SITE + name)
            # Python extensions can import MSVC before Qt initializes its DLL search paths.
            if name.startswith(("PySide6/msvcp140", "PySide6/concrt140")) and name.endswith(".dll"):
                z.write(file, "runtime/" + file.name)


def add_pose2sim(z: zipfile.ZipFile, wheel: Path) -> None:
    with zipfile.ZipFile(wheel) as package:
        for name in package.namelist():
            if not name.startswith(("Pose2Sim/", "pose2sim-0.10.51.dist-info/")):
                continue
            if include(name) and not name.startswith(("Pose2Sim/Demo_Batch/", "Pose2Sim/Demo_MultiPerson/")):
                z.writestr(SITE + name, package.read(name))


def add_opensim(z: zipfile.ZipFile, package: Path) -> None:
    with zipfile.ZipFile(package) as archive:
        payload = next(n for n in archive.namelist() if n.startswith("pkg-"))
        with archive.open(payload) as stream, tarfile.open(fileobj=stream, mode="r|zst") as tar:
            for item in tar:
                if not item.isfile() or not include(item.name):
                    continue
                if item.name.startswith(("Lib/opensim/", "Lib/opensim.egg-info/")):
                    target = "runtime/" + item.name
                elif item.name.startswith("Library/bin/") and item.name.endswith(".dll"):
                    target = "runtime/Lib/opensim/" + Path(item.name).name
                else:
                    continue
                if target not in z.NameToInfo:
                    z.writestr(target, tar.extractfile(item).read())


def add_ffmpeg(z: zipfile.ZipFile, folder: Path) -> None:
    for exe, digest in GYAN.items():
        file = folder / exe
        if sha256(file) != digest:
            raise RuntimeError(f"Expected Gyan 8.1.1 full x64: {file}")
        z.write(file, "bin/" + exe)
    for name in ("README.txt", "LICENSE"):
        z.write(folder.parent / name, "licenses/FFmpeg-" + name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--site", type=Path, default=OUT / "pypi")
    parser.add_argument("--python-dir", type=Path, default=OUT / "uv-python" / CPYTHON)
    parser.add_argument("--opensim-archive", type=Path)
    parser.add_argument("--pose2sim-wheel", type=Path, default=ROOT / "outputs" / "_upgrade_pose2sim_051" / P2S)
    parser.add_argument("--ffmpeg-dir", type=Path, default=Path(shutil.which("ffmpeg") or ".").parent)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "runtime.partial.zip"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        print("Packaging Python", flush=True)
        add_python(z, args.python_dir)
        print("Packaging scientific dependencies", flush=True)
        add_wheels(z, args.site)
        print("Packaging Pose2Sim, OpenSim and FFmpeg", flush=True)
        add_pose2sim(z, source(P2S, args.pose2sim_wheel))
        add_opensim(z, source(OSIM, args.opensim_archive))
        add_ffmpeg(z, args.ffmpeg_dir)
        z.write(LOCK, "licenses/runtime-versions.txt")
        for name in SOURCES:
            if name.endswith(".txt"):
                z.write(source(name), "licenses/" + name)
        print(f"Files: {len(z.infolist())}, uncompressed: {sum(f.file_size for f in z.infolist()):,}")
    final = OUT / "runtime.zip"
    tmp.replace(final)
    print(f"{final} {sha256(final)}")


if __name__ == "__main__":
    main()
