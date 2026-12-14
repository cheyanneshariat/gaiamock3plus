"""Compile the bundled solver in the build directory for platform wheels."""
import runpy
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py


class NativeBuild(build_py):
    def run(self):
        super().run()
        script = Path(self.build_lib) / "gaiamock3plus" / "build_native.py"
        runpy.run_path(str(script))["build_native"]()


class PlatformDistribution(Distribution):
    def has_ext_modules(self):
        return True


setup(cmdclass={"build_py": NativeBuild}, distclass=PlatformDistribution)
