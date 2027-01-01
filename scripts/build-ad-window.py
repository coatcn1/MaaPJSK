"""构建 Unity Ads 动画期间按需调用的单次只读工具。"""
from pathlib import Path
import argparse
import hashlib
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]


def main():
    sys.path.insert(0, str(ROOT))
    from project_sekai.ad_android import AD_WINDOW_SHA256

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--android-jar", type=Path, required=True)
    parser.add_argument("--d8-jar", type=Path, required=True)
    args = parser.parse_args()
    source = ROOT / "scripts/android/AdWindowDump.java"
    target = ROOT / "resource/ad-window.dex"
    work = ROOT / ".local"
    work.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as directory:
        build = Path(directory)
        subprocess.run(["javac", "-encoding", "UTF-8", "--release", "8", "-Xlint:-options", "-g:none",
                        "-classpath", args.android_jar, "-d", build, source], check=True)
        subprocess.run(["java", "-cp", args.d8_jar, "com.android.tools.r8.D8", "--min-api", "26",
                        "--output", build, build / "AdWindowDump.class"], check=True)
        dex = build / "classes.dex"
        checksum = hashlib.sha256(dex.read_bytes()).hexdigest()
        print("AdWindowDump SHA256", checksum)
        if checksum != AD_WINDOW_SHA256:
            raise ValueError("与已验证的读取工具不符，请核对源码和编译器版本，原文件未替换")
        dex.replace(target)


if __name__ == "__main__":
    main()
