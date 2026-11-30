"""Check the installed licence and compile the wheel's build kit."""
import subprocess
import tempfile
from importlib.metadata import distribution
from pathlib import Path

import bindnordic

import foamnordic


def main():
    installed = distribution("foamnordic")
    if "LICENSE" not in installed.metadata.get_all("License-File", []):
        raise RuntimeError("Installed wheel has no License-File metadata for LICENSE")
    license_files = [
        path for path in installed.files or ()
        if path.parent.parent.name.endswith(".dist-info")
        and path.parts[-2:] == ("licenses", "LICENSE")
    ]
    expected_license = Path(__file__).resolve().parents[2] / "LICENSE"
    if len(license_files) != 1 or license_files[0].locate().read_bytes() != expected_license.read_bytes():
        raise RuntimeError("Installed wheel does not contain the repository GPL licence")

    kit = Path(foamnordic.__file__).resolve().parent / "buildkit"
    if not (kit / "CMakeLists.txt").is_file():
        raise RuntimeError(f"Installed wheel has no build kit: {kit}")
    with tempfile.TemporaryDirectory(prefix="foamnordic-wheel-kit-") as temporary:
        root = Path(temporary)
        subprocess.run([
            "cmake", "-S", str(kit), "-B", str(root / "build"),
            "-DCMAKE_BUILD_TYPE=Release", "-DFOAMNORDIC_TESTS=OFF",
            "-DFOAMNORDIC_ONNX_RUNTIME=OFF", "-DFOAMNORDIC_RESIDENT_TOOLS=OFF",
            "-DBINDNORDIC_SOURCE_DIR="
            + str(Path(bindnordic.__file__).resolve().parent / "native"),
            f"-DCMAKE_INSTALL_PREFIX={root / 'runtime'}",
        ], check=True)
        subprocess.run([
            "cmake", "--build", str(root / "build"), "--parallel", "2",
            "--target", "foamnordic-longship", "foamnordic_adapter", "foamnordic_inference",
        ], check=True)
        subprocess.run([
            "cmake", "--install", str(root / "build"), "--component", "Runtime",
        ], check=True)
        subprocess.run([str(root / "runtime/bin/foamnordic-longship"), "--help"], check=True)
    print("Installed wheel build-kit compilation and Longship smoke test passed")


if __name__ == "__main__":
    main()
