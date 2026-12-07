from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="cv_flow_ops",
    ext_modules=[
        CUDAExtension(
            name="cv_flow_ops",
            sources=["csrc/bindings.cpp", "csrc/optical_flow.cu"],
            extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3", "--use_fast_math"]},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
