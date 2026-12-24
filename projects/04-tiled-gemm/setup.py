from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="gemm_ops",
    ext_modules=[
        CUDAExtension(
            name="gemm_ops",
            sources=["csrc/bindings.cpp", "csrc/gemm.cu", "csrc/gemm_wmma_tiled.cu"],
            extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3"]},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
