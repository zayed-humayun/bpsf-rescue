from setuptools import setup, Extension
from Cython.Build import cythonize

setup(
    name="dmembp",
    ext_modules=cythonize(
        [Extension("dmembp", ["dmembp.pyx"], extra_compile_args=["-O3", "-march=native"])],
        language_level=3,
    ),
)
