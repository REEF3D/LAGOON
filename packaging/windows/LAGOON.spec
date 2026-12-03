# -*- mode: python -*-
# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
# PyInstaller recipe of the standalone LAGOON for Windows: a folder with LAGOON.exe
# (the window, no console) and lagoon-cli.exe (the same program with a console, for
# render, convert and setup), sharing Python and the libraries. Run through
# packaging/windows/build_exe.ps1, which sets up a clean environment, makes the icon,
# checks the programs and packs the folder into a zip (and an installer).
# Environment variables read here:
#   LAGOON_ICON       the .ico file (made by build_exe.ps1)
#   LAGOON_BUILD_DIR  where the version resource is written (default: build/windows)
import os
import re
from pathlib import Path

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)

ROOT = Path(SPECPATH).resolve().parents[1]  # noqa: F821 (set by PyInstaller)
VERSION = re.search(
    r'^__version__ = "([^"]+)"', (ROOT / "src/lagoonviz/__init__.py").read_text(), re.M
).group(1)
SHORT = re.match(r"\d+\.\d+\.\d+", VERSION).group(0)
ICON = os.environ.get("LAGOON_ICON") or None
BUILD = Path(os.environ.get("LAGOON_BUILD_DIR") or ROOT / "build" / "windows")


def _not(*names):
    return lambda module: not any(part in module for part in names)


def _version_file() -> str:
    """The version Explorer shows under Properties > Details: PyInstaller's version
    file, the text form of PyInstaller.utils.win32.versioninfo.VSVersionInfo."""
    numbers = (*(int(p) for p in SHORT.split(".")), 0)
    strings = {
        "CompanyName": "REEF3D",
        "FileDescription": "LAGOON, the post-processor of REEF3D",
        "FileVersion": VERSION,
        "InternalName": "LAGOON",
        "LegalCopyright": "GPL-3.0-or-later",
        "OriginalFilename": "LAGOON.exe",
        "ProductName": "LAGOON",
        "ProductVersion": VERSION,
    }
    table = ",\n".join(f"        StringStruct({k!r}, {v!r})" for k, v in strings.items())
    text = (
        f"VSVersionInfo(\n"
        f"  ffi=FixedFileInfo(filevers={numbers}, prodvers={numbers}),\n"
        f"  kids=[\n"
        f"    StringFileInfo([StringTable('040904B0', [\n{table}\n    ])]),\n"
        f"    VarFileInfo([VarStruct('Translation', [1033, 1200])]),\n"
        f"  ],\n"
        f")\n"
    )
    BUILD.mkdir(parents=True, exist_ok=True)
    path = BUILD / "version_info.txt"
    path.write_text(text, encoding="utf-8")
    return str(path)


# LAGOON's own files that are not Python modules: the sky picture, the window's
# icons, and the script Blender runs (read as a file, never imported)
datas = collect_data_files("lagoonviz")
datas += [(str(ROOT / "src/lagoonviz/render/blender_cycles.py"), "lagoonviz/render")]
# pygfx's shaders and fonts, wgpu's native library, matplotlib's styles and fonts
for package in ("pygfx", "wgpu", "rendercanvas", "matplotlib"):
    datas += collect_data_files(package)
binaries = collect_dynamic_libs("wgpu")
# the ffmpeg imageio-ffmpeg brings
import imageio_ffmpeg  # noqa: E402

ffmpeg = Path(imageio_ffmpeg.get_ffmpeg_exe())
binaries += [(str(ffmpeg), "imageio_ffmpeg/binaries")]

hiddenimports = collect_submodules("lagoonviz", filter=_not("blender_cycles"))
hiddenimports += collect_submodules("lagoon_format", filter=_not("paraview"))
hiddenimports += collect_submodules("wgpu", filter=_not("glfw", "jupyter", "wx"))
hiddenimports += collect_submodules(
    "rendercanvas", filter=_not("glfw", "jupyter", "wx", "pyqt", "pyside2")
)
hiddenimports += ["matplotlib.backends.backend_agg", "matplotlib.backends.backend_pdf",
                  "matplotlib.backends.backend_svg", "matplotlib.backends.backend_ps"]

a = Analysis(  # noqa: F821
    [str(ROOT / "packaging/windows/lagoon_app.py")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["tkinter", "pytest", "IPython", "PyQt5", "PyQt6", "PySide2", "bpy"],
    noarchive=False,
)
pyz = PYZ(a.pure)  # noqa: F821
version = _version_file()
window = EXE(  # noqa: F821
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="LAGOON",
    console=False,
    icon=ICON,
    version=version,
)
cli = EXE(  # noqa: F821
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="lagoon-cli",  # not "lagoon": Windows' names ignore case (LAGOON.exe)
    console=True,
    icon=ICON,
    version=version,
)
coll = COLLECT(window, cli, a.binaries, a.datas, name="LAGOON")  # noqa: F821
