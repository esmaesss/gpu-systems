from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
name="vlm_cuda_ops",
ext_modules=[
    CUDAExtension(
        name="vlm_cuda_ops",
        sources=[
            "csrc/bindings.cpp",
            "csrc/patch_tokenizer.cu",
        ],
        extra_compile_args={
            "cxx": ["-O3"],
            "nvcc": ["-O3", "--use_fast_math"],
        },
    )
],
cmdclass={"build_ext": BuildExtension},
)
