# -*- mode: python ; coding: utf-8 -*-
import os
import sys

env_root = os.environ.get("CONDA_PREFIX", sys.prefix)
site_pkgs = os.path.join(env_root, "Lib", "site-packages")
library_bin = os.path.join(env_root, "Library", "bin")
library_lib = os.path.join(env_root, "Library", "lib")


def add_existing(target, base_dir, names, dest="."):
    for name in names:
        path = os.path.join(base_dir, name)
        if os.path.exists(path):
            target.append((path, dest))


binaries = []

add_existing(
    binaries,
    site_pkgs,
    [
        "lsreader.pyd",
        "libifcoremd.dll",
        "libifcoremdd.dll",
        "libifportmd.dll",
        "libiomp5md.dll",
        "libiompstubs5md.dll",
        "libmmd.dll",
        "libmmdd.dll",
        "msvcp140.dll",
        "msvcr110.dll",
        "vcruntime140.dll",
        "vcruntime140_1.dll",
    ],
)

add_existing(
    binaries,
    library_bin,
    [
        "tcl86t.dll",
        "tk86t.dll",
        "zlib.dll",
        "ffi.dll",
        "libcrypto-1_1-x64.dll",
        "libssl-1_1-x64.dll",
        "liblzma.dll",
        "sqlite3.dll",
    ],
)

datas = []
for src, dest in [
    (os.path.join(library_lib, "tcl8.6"), "_tcl_data"),
    (os.path.join(library_lib, "tk8.6"), "_tk_data"),
]:
    if os.path.exists(src):
        datas.append((src, dest))

a = Analysis(
    ["app.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=[
        "pipeline_main",
        "lsreader",
        "numpy",
        "pandas",
        "scipy",
        "scipy.spatial",
        "scipy.spatial._ckdtree",
        "openpyxl",
        "tkinter",
        "tkinter.ttk",
        "tkinter.filedialog",
        "tkinter.messagebox",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    name="智能优化",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)
