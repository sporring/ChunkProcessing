"""Wheel backend for the isolated staging directory prepared by build.py."""

from setuptools import Distribution, setup
from setuptools.command.bdist_wheel import bdist_wheel


class NativeDistribution(Distribution):
    def has_ext_modules(self):
        # Put the package and the adjacent shared library together in platlib.
        return True


class NumericalWheel(bdist_wheel):
    def get_tag(self):
        # The Rust library has a C ABI independent of the CPython minor version.
        # build.py verifies the deployment target and CPU before staging.
        return "py3", "none", "macosx_11_0_arm64"


setup(distclass=NativeDistribution, cmdclass={"bdist_wheel": NumericalWheel})
