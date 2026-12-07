from setuptools import setup, Extension,find_packages

ext = Extension(
    name="flowmatrix._cBasic",   
    sources=[
        "python/binding/_cTensor.c",
        "src/core/tensor.c",
        "src/core/dtype.c",
        "src/core/dtype_ops.c",
        "src/autograd/function.c"
    ],
    include_dirs=["Include"],
)

setup(
    name="flowmatrix",
    version="0.1",
    packages=find_packages(where="python"),
    package_dir={"": "python"},
    ext_modules=[ext],
)
