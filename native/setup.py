"""Build a platform-specific ctypes library, independent of the CPython ABI.

Adapted from mapol-chem/qed-ci@864dc59 setup.py (GPL-3.0-only).
"""
import os
from pathlib import Path
import subprocess
import sys

from setuptools import Extension, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_ext import build_ext


class NativeBuild(build_ext):
    def get_ext_filename(self, fullname):
        return os.path.join(*fullname.split(".")) + ".so"

    def build_extension(self, ext):
        script = Path(__file__).resolve().with_name("build_backend.py")
        subprocess.run([sys.executable, str(script), "--output", self.get_ext_fullpath(ext.name)],
                       check=True)


class NativeWheel(bdist_wheel):
    def get_tag(self):
        return "py3", "none", super().get_tag()[2]


setup(
    ext_modules=[Extension("maria_qed_native.cfunctions", sources=[])],
    cmdclass={"build_ext": NativeBuild, "bdist_wheel": NativeWheel},
)
