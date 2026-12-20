"""One-click Windows .exe build helper for Real-Time Subtitle Translator (PyInstaller)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

SPEC_FILE = Path("real_time_translator.spec")
REQUIRED_BUNDLED_ASSETS = (
    Path("config/default_actions.json"),
    Path("config/locales/en.json"),
    Path("config/locales/tr.json"),
)
FORBIDDEN_BUNDLED_FILES = (
    Path(".env"),
    Path("config/user_settings.json"),
    Path("data/cache.db"),
    Path("data/app.log"),
    Path("logs"),
    Path("logs/session_trace.jsonl"),
    Path("logs/bookmarked_errors.jsonl"),
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build standalone RealTimeTranslator.exe via PyInstaller.")
    parser.add_argument("--clean", action="store_true", default=True, help="Clean PyInstaller cache before build.")
    args = parser.parse_args()

    if not SPEC_FILE.is_file():
        print(f"Error: {SPEC_FILE} not found. Run this script from the repository root.", file=sys.stderr)
        return 1

    for asset in REQUIRED_BUNDLED_ASSETS:
        if not asset.is_file():
            print(f"Error: required asset {asset} is missing.", file=sys.stderr)
            return 1

    try:
        import PyInstaller.__main__ as pyi_main  # type: ignore[import-not-found]
    except ImportError:
        print(
            "PyInstaller is not installed in the active environment.\n"
            "Install it first with:\n"
            "  .\\.venv\\Scripts\\python.exe -m pip install pyinstaller",
            file=sys.stderr,
        )
        return 2

    spec_text = SPEC_FILE.read_text(encoding="utf-8")
    if "config/locales" not in spec_text:
        print("Error: config/locales must be included in real_time_translator.spec datas!", file=sys.stderr)
        return 1
    for secret_path in FORBIDDEN_BUNDLED_FILES:
        for token in (secret_path.as_posix(), str(secret_path)):
            if f'"{token}"' in spec_text or f"'{token}'" in spec_text:
                print(f"Security check failed: {secret_path} must not be bundled in datas!", file=sys.stderr)
                return 3

    pyi_args = ["--noconfirm"]
    if args.clean:
        pyi_args.append("--clean")
    pyi_args.append(str(SPEC_FILE))

    print("Building dist/RealTimeTranslator.exe ...")
    pyi_main.run(pyi_args)

    output_exe = Path("dist/RealTimeTranslator.exe")
    if output_exe.is_file():
        size_mb = output_exe.stat().st_size / (1024 * 1024)
        print(f"\nBuild succeeded: {output_exe} ({size_mb:.1f} MB)")
        print("Note: .env, config/user_settings.json, and data/cache.db were NOT bundled (safe for release).")
        return 0

    print("Build finished, but dist/RealTimeTranslator.exe was not found.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
