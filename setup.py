import os
import re
import sys
from platform import uname
from subprocess import call
from typing import List

from packaging import version
from setuptools import find_packages, setup

TENSORNVME_INITIALIZE_RE_BLOCK = (
    r"^# >>> tensornvme initialize >>>(?:\n|\r\n)" r"([\s\S]*?)" r"# <<< tensornvme initialize <<<(?:\n|\r\n)?"
)


def check_uring_compatibility():
    uname_info = uname()
    if uname_info.system != "Linux":
        raise RuntimeError("Only Linux is supported")
    kernel_version = version.parse(uname_info.release.split("-")[0])
    return kernel_version >= version.parse("5.10")


def check_pthread_compatibility():
    uname_info = uname()
    if uname_info.system != "Linux":
        raise RuntimeError("Only Linux is supported")
    return True


this_dir = os.path.dirname(os.path.abspath(__file__))
backend_install_dir = os.path.join(os.path.expanduser("~"), ".tensornvme")

debug = os.environ.get("DEBUG", "0") == "1"
enable_uring = True
enable_aio = True
enable_pthread = True
if os.environ.get("DISABLE_URING") == "1" or not check_uring_compatibility():
    enable_uring = False
if os.environ.get("DISABLE_AIO") == "1":
    enable_aio = False
if os.environ.get("DISABLE_PTHREAD") == "1" or not check_pthread_compatibility():
    enable_pthread = False

# Accelerator (device) support for the GPU->CPU (h2d) copy path in
# write_tensor(). CUDA ships with stock torch; MLU requires torch_mlu + the
# Cambricon Neuware toolchain (cnrt). Both are compiled in/out via the
# DISABLE_CUDA / DISABLE_MLU macros (mirroring DISABLE_URING etc.).
neuware_home = os.environ.get("NEUWARE_HOME", "/usr/local/neuware")


def _torch_has_mlu():
    try:
        import torch  # noqa: F401
        return hasattr(torch, "mlu")
    except Exception:
        return False


def _torch_has_cuda_headers():
    # c10/cuda headers are present on CPU-only torch builds too, but they
    # `#include <cuda_runtime_api.h>`, which only exists when a CUDA toolkit
    # is available (CUDA_HOME set and resolvable). So "compilable CUDA arm"
    # requires BOTH the c10/cuda header AND a CUDA toolkit. Without the toolkit
    # the include is un-compilable and we must DISABLE_CUDA.
    try:
        import torch
        import os
        from torch.utils.cpp_extension import CUDA_HOME
        return (
            CUDA_HOME is not None
            and os.path.isfile(os.path.join(torch.__path__[0], "include", "c10", "cuda", "CUDAStream.h"))
        )
    except Exception:
        return False


# CUDA: default on when headers are present; DISABLE_CUDA=1 forces off.
enable_cuda = _torch_has_cuda_headers() and os.environ.get("DISABLE_CUDA", "0") != "1"
if os.environ.get("ENABLE_CUDA") == "1":
    enable_cuda = True
# MLU: default on only when torch_mlu is importable AND neuware is present;
# DISABLE_MLU=1 forces off, ENABLE_MLU=1 forces on.
enable_mlu = (
    _torch_has_mlu()
    and os.path.isdir(neuware_home)
    and os.environ.get("DISABLE_MLU", "0") != "1"
)
if os.environ.get("ENABLE_MLU") == "1":
    enable_mlu = True

assert enable_aio or enable_uring or enable_pthread
if os.environ.get("WITH_ROOT") == "1":
    backend_install_dir = "/usr"
    if not os.access(backend_install_dir, os.W_OK):
        raise RuntimeError("Permission denied, please make sure you have root access")

libraries = ["aio"]
sources = [
    "csrc/offload.cpp",
    "csrc/uring.cpp",
    "csrc/aio.cpp",
    "csrc/space_mgr.cpp",
    "csrc/backend.cpp",
    "csrc/async_file_io.cpp",
    "csrc/py_api.cpp",
    "csrc/pthread_backend.cpp",
]
extra_objects = []
define_macros = []
ext_modules = []
cmdclass = {}


def cpp_ext_helper(name, sources, **kwargs):
    from torch.utils.cpp_extension import CUDA_HOME, CppExtension

    extra_include_dirs = []
    extra_library_dirs = []
    extra_libraries = []

    if CUDA_HOME is not None:
        extra_include_dirs.append(os.path.join(CUDA_HOME, "include"))

    # MLU: torch_mlu ships its C++ headers under
    # torch_mlu/csrc/include/ (resolved relative to that root, e.g.
    # "framework/core/MLUStream.h"); cnrt.h comes from $NEUWARE_HOME/include.
    # The stream/device guard templates (InlineStreamGuard<MLUGuardImpl> etc.)
    # pull in MLUGuardImpl, whose vtable lives in libtorch_mlu.so under
    # torch_mlu/csrc/lib/ -- so we must link torch_mlu too, and bake a runtime
    # rpath to both that lib dir and the neuware lib dir so the installed .so
    # can resolve libtorch_mlu.so / libcnrt.so at import time.
    mlu_rpath = []
    if enable_mlu:
        torch_mlu_lib_dir = None
        try:
            import torch_mlu
            import os
            extra_include_dirs.append(os.path.join(os.path.dirname(torch_mlu.__file__), "csrc", "include"))
            torch_mlu_lib_dir = os.path.join(os.path.dirname(torch_mlu.__file__), "csrc", "lib")
        except Exception:
            pass
        extra_include_dirs.append(os.path.join(neuware_home, "include"))
        neuware_lib_dir = os.path.join(neuware_home, "lib64")
        extra_library_dirs.append(neuware_lib_dir)
        extra_libraries.append("cnrt")
        if torch_mlu_lib_dir and os.path.isdir(torch_mlu_lib_dir):
            extra_library_dirs.append(torch_mlu_lib_dir)
            extra_libraries.append("torch_mlu")
            mlu_rpath.append(torch_mlu_lib_dir)
        mlu_rpath.append(neuware_lib_dir)
        # Deduplicate while preserving order.
        mlu_rpath = list(dict.fromkeys(mlu_rpath))

    if "C_INCLUDE_PATH" in os.environ:
        extra_include_dirs.extend(os.environ["C_INCLUDE_PATH"].split(":"))
    if "CPLUS_INCLUDE_PATH" in os.environ:
        extra_include_dirs.extend(os.environ["CPLUS_INCLUDE_PATH"].split(":"))
    extra_include_dirs = list(filter(lambda s: len(s) > 0, set(extra_include_dirs)))
    # runtime_library_dirs -> -Wl,-rpath, baked into the installed .so so it can
    # find libtorch_mlu.so / libcnrt.so at import time without depending on a
    # process LD_LIBRARY_PATH.
    runtime_library_dirs = [os.path.join(backend_install_dir, "lib"), *mlu_rpath]
    return CppExtension(
        name,
        [os.path.join(this_dir, path) for path in sources],
        include_dirs=[
            os.path.join(this_dir, "csrc"),
            os.path.join(this_dir, "include"),
            os.path.join(backend_install_dir, "include"),
            *extra_include_dirs,
        ],
        library_dirs=[os.path.join(backend_install_dir, "lib"), *extra_library_dirs],
        runtime_library_dirs=list(dict.fromkeys(runtime_library_dirs)),
        libraries=list(kwargs.pop("libraries", [])) + extra_libraries,
        **kwargs,
    )


def find_static_lib(lib_name: str, lib_paths: List[str] = []) -> str:
    static_lib_name = f"lib{lib_name}.a"
    lib_paths.extend(["/usr/lib", "/usr/lib64", "/usr/lib/x86_64-linux-gnu/"])
    if os.environ.get("LIBRARY_PATH", None) is not None:
        lib_paths.extend(os.environ["LIBRARY_PATH"].split(":"))
    for lib_dir in lib_paths:
        if os.path.isdir(lib_dir):
            for filename in os.listdir(lib_dir):
                if filename == static_lib_name:
                    return os.path.join(lib_dir, static_lib_name)
    raise RuntimeError(f"{static_lib_name} is not found in {lib_paths}")


def setup_bachrc():
    init_rules = f'export LD_LIBRARY_PATH="{backend_install_dir}/lib:$LD_LIBRARY_PATH"'
    bachrc_path = os.path.join(os.path.expanduser("~"), ".bashrc")
    with open(bachrc_path, "a+") as f:
        f.seek(0)
        rules = f.read()
        if not re.search(TENSORNVME_INITIALIZE_RE_BLOCK, rules, flags=re.DOTALL | re.MULTILINE):
            f.write(f"# >>> tensornvme initialize >>>\n{init_rules}\n# <<< tensornvme initialize <<<\n")
            print(f"{bachrc_path} is changed, please source it.")


def setup_dependencies():
    build_dir = os.path.join(this_dir, "cmake-build")
    if debug:
        define_macros.append(("DEBUG", None))
    if not enable_uring:
        define_macros.append(("DISABLE_URING", None))
        sources.remove("csrc/uring.cpp")
    if not enable_aio:
        define_macros.append(("DISABLE_AIO", None))
        sources.remove("csrc/aio.cpp")
        libraries.remove("aio")
    if not enable_cuda:
        define_macros.append(("DISABLE_CUDA", None))
    if not enable_mlu:
        define_macros.append(("DISABLE_MLU", None))
    print(
        f"[tensornvme] device support: cuda={enable_cuda} mlu={enable_mlu} "
        f"(DISABLE_CUDA={'set' if not enable_cuda else 'off'}, "
        f"DISABLE_MLU={'set' if not enable_mlu else 'off'}; "
        f"NEUWARE_HOME={neuware_home})"
    )
    os.makedirs(build_dir, exist_ok=True)
    os.makedirs(backend_install_dir, exist_ok=True)
    os.chdir(build_dir)
    call(["cmake", "..", f"-DBACKEND_INSTALL_PREFIX={backend_install_dir}"])

    def _build_extern(target):
        # `make extern_<target>` fetches+builds the third-party static lib via
        # CMake ExternalProject. But 3rd/CMakeLists.txt only defines that target
        # when the lib is NOT already found (find_library succeeds -> the
        # ExternalProject_Add branch is skipped). In that case `make` fails with
        # "No rule to make target 'extern_<target>'", which is benign: the lib is
        # already installed and we just link it. Any other failure is real.
        ret = call(["make", target])
        if ret != 0:
            # Re-run capturing stderr to inspect the failure reason.
            import subprocess
            proc = subprocess.run(["make", target], capture_output=True, text=True)
            if "No rule to make target" in (proc.stdout + proc.stderr):
                return  # already present; nothing to build
            raise RuntimeError(f"make {target} failed:\n{proc.stdout}\n{proc.stderr}")

    if enable_uring:
        _build_extern("extern_uring")
        extra_objects.append(find_static_lib("uring", [os.path.join(backend_install_dir, "lib")]))
    if enable_aio:
        _build_extern("extern_aio")
    os.chdir(this_dir)
    if os.environ.get("WITH_ROOT") != "1":
        setup_bachrc()


if sys.argv[1] in ("install", "develop", "bdist_wheel"):
    setup_dependencies()
    from torch.utils.cpp_extension import BuildExtension

    ext_modules.append(
        cpp_ext_helper(
            "tensornvme._C", sources, extra_objects=extra_objects, libraries=libraries, define_macros=define_macros
        )
    )
    cmdclass["build_ext"] = BuildExtension


def get_version():
    with open("version.txt") as f:
        version = f.read().strip()
        return version


def fetch_requirements(path):
    with open(path, "r") as fd:
        return [r.strip() for r in fd.readlines()]


def fetch_readme():
    with open("README.md", encoding="utf-8") as f:
        return f.read()


setup(
    name="tensornvme",
    version=get_version(),
    packages=find_packages(exclude=("3rd", "csrc", "tests", "include", "*.egg-info")),
    ext_modules=ext_modules,
    cmdclass=cmdclass,
    entry_points={"console_scripts": ["tensornvme=tensornvme.cli:cli"]},
    description="A tensor disk offloader without data copying.",
    long_description=fetch_readme(),
    long_description_content_type="text/markdown",
    license="Apache Software License 2.0",
    install_requires=fetch_requirements("requirements.txt"),
    python_requires=">=3.6",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: Apache Software License",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
