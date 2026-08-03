import os
import subprocess
import warnings
from pathlib import Path

from packaging.version import Version, parse
from setuptools import setup
from wheel.bdist_wheel import bdist_wheel as _bdist_wheel

import torch
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME


THIS_DIR = Path(__file__).resolve().parent
FORCE_CXX11_ABI = os.getenv("FORCE_CXX11_ABI", "FALSE") == "TRUE"
MODES = ["core", "ndstate", "oflex"]


def get_cuda_bare_metal_version(cuda_dir: str):
    raw_output = subprocess.check_output([f"{cuda_dir}/bin/nvcc", "-V"], universal_newlines=True)
    output = raw_output.split()
    release_idx = output.index("release") + 1
    bare_metal_version = parse(output[release_idx].split(",")[0])
    return raw_output, bare_metal_version



def get_ext():
    cc_flag = []
    multi_threads = True

    if CUDA_HOME is not None:
        _, bare_metal_version = get_cuda_bare_metal_version(CUDA_HOME)
        if bare_metal_version < Version("11.6"):
            warnings.warn("CUDA versions earlier than 11.6 may lead to performance differences.")
        if bare_metal_version < Version("11.2"):
            multi_threads = False

    if multi_threads:
        cc_flag.extend(["--threads", "4"])

    if FORCE_CXX11_ABI:
        torch._C._GLIBCXX_USE_CXX11_ABI = True

    sources = {
        "core": [
            "csrc/selective_scan/cus/selective_scan.cpp",
            "csrc/selective_scan/cus/selective_scan_core_fwd.cu",
            "csrc/selective_scan/cus/selective_scan_core_bwd.cu",
        ],
        "nrow": [
            "csrc/selective_scan/cusnrow/selective_scan_nrow.cpp",
            "csrc/selective_scan/cusnrow/selective_scan_core_fwd.cu",
            "csrc/selective_scan/cusnrow/selective_scan_core_fwd2.cu",
            "csrc/selective_scan/cusnrow/selective_scan_core_fwd3.cu",
            "csrc/selective_scan/cusnrow/selective_scan_core_fwd4.cu",
            "csrc/selective_scan/cusnrow/selective_scan_core_bwd.cu",
            "csrc/selective_scan/cusnrow/selective_scan_core_bwd2.cu",
            "csrc/selective_scan/cusnrow/selective_scan_core_bwd3.cu",
            "csrc/selective_scan/cusnrow/selective_scan_core_bwd4.cu",
        ],
        "ndstate": [
            "csrc/selective_scan/cusndstate/selective_scan_ndstate.cpp",
            "csrc/selective_scan/cusndstate/selective_scan_core_fwd.cu",
            "csrc/selective_scan/cusndstate/selective_scan_core_bwd.cu",
        ],
        "oflex": [
            "csrc/selective_scan/cusoflex/selective_scan_oflex.cpp",
            "csrc/selective_scan/cusoflex/selective_scan_core_fwd.cu",
            "csrc/selective_scan/cusoflex/selective_scan_core_bwd.cu",
        ],
    }

    names = {
        "core": "selective_scan_cuda_core",
        "nrow": "selective_scan_cuda_nrow",
        "ndstate": "selective_scan_cuda_ndstate",
        "oflex": "selective_scan_cuda_oflex",
    }

    return [
        CUDAExtension(
            name=names[mode],
            sources=sources[mode],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": [
                    "-O3",
                    "-std=c++17",
                    "-U__CUDA_NO_HALF_OPERATORS__",
                    "-U__CUDA_NO_HALF_CONVERSIONS__",
                    "-U__CUDA_NO_BFLOAT16_OPERATORS__",
                    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                    "-U__CUDA_NO_BFLOAT162_OPERATORS__",
                    "-U__CUDA_NO_BFLOAT162_CONVERSIONS__",
                    "--expt-relaxed-constexpr",
                    "--expt-extended-lambda",
                    "--use_fast_math",
                    "--ptxas-options=-v",
                    "-lineinfo",
                    *cc_flag,
                ],
            },
            include_dirs=[THIS_DIR / "csrc" / "selective_scan"],
        )
        for mode in MODES
    ]


setup(
    name="selective_scan",
    version="0.0.2",
    packages=[],
    description="Selective scan CUDA extensions",
    long_description="",
    long_description_content_type="text/markdown",
    ext_modules=get_ext(),
    cmdclass={"bdist_wheel": _bdist_wheel, "build_ext": BuildExtension},
    python_requires=">=3.7",
    install_requires=["torch", "packaging", "ninja", "einops"],
)
