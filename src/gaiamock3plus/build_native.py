"""Build the native solver for the Python interpreter running this script."""

import ctypes
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import tempfile


def gsl_config(architecture):
    override = os.environ.get("GSL_CONFIG")
    if override:
        return override
    native_homebrew = "/opt/homebrew/bin/gsl-config"
    if platform.system() == "Darwin" and architecture == "arm64" and shutil.which(native_homebrew):
        return native_homebrew
    return "gsl-config"


def build_native():
    root = Path(__file__).resolve().parent
    architecture = platform.machine()
    gsl = gsl_config(architecture)
    if not shutil.which(gsl):
        raise SystemExit(
            f"Cannot find {gsl!r}. Install the GSL development files and set "
            f"GSL_CONFIG to the matching gsl-config executable for {architecture} Python."
        )
    try:
        gsl_cflags = shlex.split(subprocess.check_output([gsl, "--cflags"], text=True))
        gsl_libs = shlex.split(subprocess.check_output([gsl, "--libs"], text=True))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"Cannot read build flags from {gsl!r}. Check GSL_CONFIG. {error}") from error

    try:
        compiler = shlex.split(os.environ.get("CC") or "cc")
    except ValueError as error:
        raise SystemExit(f"Cannot parse CC. Set it to a C compiler command. {error}") from error
    if not compiler or not shutil.which(compiler[0]):
        raise SystemExit("Cannot find the C compiler. Install a compiler or set CC to its command.")

    library = root / "kepler_solve_astrometry.so"
    linker_flags = []
    if platform.system() == "Darwin":
        linker_flags.append(f"-Wl,-install_name,{library.name}")
    with tempfile.TemporaryDirectory(prefix=".native-build-", dir=root) as build_dir:
        candidate = Path(build_dir) / library.name
        try:
            subprocess.run(
                [*compiler, "-O3", "-shared", "-fPIC", *linker_flags, "-o", str(candidate),
                 *gsl_cflags, str(root / "kepler_solve_astrometry.c"), *gsl_libs, "-lm"],
                check=True,
            )
        except (OSError, subprocess.CalledProcessError) as error:
            raise SystemExit(
                f"C build failed for {architecture} Python using {gsl!r}. Check the compiler "
                "output above. Set CC and GSL_CONFIG to a compiler and GSL for that architecture."
            ) from error
        try:
            solver = ctypes.CDLL(str(candidate))
            for symbol in ("gm3_orbit_backend_version", "gm3_joint_search", "gm3_profile_mask"):
                getattr(solver, symbol)
        except (OSError, AttributeError) as error:
            raise SystemExit(
                f"The compiled solver could not load for {architecture} Python. "
                f"Check that CC and {gsl!r} target that architecture and that the GSL libraries "
                f"are visible to the system loader. {error}"
            ) from error
        candidate.replace(library)
    print(f"Built {library.name} for {architecture} Python using {gsl}.")


if __name__ == "__main__":
    build_native()
