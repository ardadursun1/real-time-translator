# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller specification for RealTimeTranslator (Real-Time Multi-API Subtitle Translator).

Includes ONLY static default assets (config/default_actions.json and config/locales).
User secrets (.env, config/user_settings.json) and runtime databases (data/cache.db)
are intentionally excluded and created at runtime next to the .exe.
"""
from PyInstaller.utils.hooks import collect_dynamic_libs, collect_submodules

winrt_hidden = collect_submodules("winrt")
winrt_binaries = collect_dynamic_libs("winrt")

hidden_imports = [
    *winrt_hidden,
    "qasync",
    "comtypes",
    "comtypes.stream",
    "rapidfuzz",
    "httpx",
    "dotenv",
]

a = Analysis(
    ["main.py"],
    pathex=[],
    binaries=winrt_binaries,
    datas=[
        ("config/default_actions.json", "config"),
        ("config/locales", "config/locales"),
    ],
    hiddenimports=hidden_imports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "tkinter",
        "matplotlib",
        "scipy",
        "pandas",
        "pytest",
        "IPython",
    ],
    noarchive=False,
    optimize=1,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="RealTimeTranslator",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
