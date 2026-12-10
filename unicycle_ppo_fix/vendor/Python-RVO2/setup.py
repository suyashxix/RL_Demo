# Portable extension build of Python-RVO2 (no CMake): compile RVO2 C++ sources together with the Cython wrapper.
from setuptools import setup, Extension
from Cython.Build import cythonize
ext = Extension('rvo2', ['rvo2.pyx', 'Agent.cpp', 'KdTree.cpp', 'Obstacle.cpp', 'RVOSimulator.cpp'],
                include_dirs=['.'], language='c++')
setup(name='pyrvo2', version='1.0.0+handoff', ext_modules=cythonize([ext], language_level=3))
