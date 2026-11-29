#!/usr/bin/env bash

set -euo pipefail

PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
CUDA_VERSION="${CUDA_VERSION:-13.0}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"

PROJECT_DIR="${PROJECT_DIR:-$HOME/Megatron_LM_trial}"
VENV_DIR="${VENV_DIR:-$PROJECT_DIR/.venv}"
VENV_PYTHON="$VENV_DIR/bin/python"

TORCH_VERSION="${TORCH_VERSION:-2.9.1}"
PYTORCH_BACKEND="${PYTORCH_BACKEND:-cu130}"
TORCH_VERSION_EXPECTED="${TORCH_VERSION_EXPECTED:-${TORCH_VERSION}+${PYTORCH_BACKEND}}"
TE_GIT_URL="${TE_GIT_URL:-https://github.com/NVIDIA/TransformerEngine.git}"
TE_GIT_COMMIT="${TE_GIT_COMMIT:-7457e47d26d9d02dfb783007335dfbe75e1b90a8}"
USE_TOOLKIT_CUBLAS="${USE_TOOLKIT_CUBLAS:-0}"
FLASH_ATTN_VERSION="${FLASH_ATTN_VERSION-2.8.3}"
CUDNN_PACKAGE="${CUDNN_PACKAGE:-nvidia-cudnn-cu13}"
WANDB_VERSION="${WANDB_VERSION:-0.25.1}"
TENSORBOARD_VERSION="${TENSORBOARD_VERSION:-2.20.0}"
EMERGING_OPTIMIZERS_GIT_URL="${EMERGING_OPTIMIZERS_GIT_URL:-https://github.com/NVIDIA-NeMo/Emerging-Optimizers.git}"
EMERGING_OPTIMIZERS_GIT_REF="${EMERGING_OPTIMIZERS_GIT_REF:-v0.2.0}"

PYTORCH_INDEX_URL="${PYTORCH_INDEX_URL:-}"
FLASH_ATTN_INDEX_URL="${FLASH_ATTN_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
PYPI_INDEX_URL="${PYPI_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"

INSTALL_CUDNN="${INSTALL_CUDNN:-1}"
INSTALL_PROJECT_EDITABLE="${INSTALL_PROJECT_EDITABLE:-1}"
INSTALL_TRAINING_RUNTIME_DEPS="${INSTALL_TRAINING_RUNTIME_DEPS:-1}"
INSTALL_TRANSFORMER_ENGINE="${INSTALL_TRANSFORMER_ENGINE:-1}"
INSTALL_FLASH_ATTN="${INSTALL_FLASH_ATTN:-1}"
INSTALL_APEX="${INSTALL_APEX:-1}"
PATCH_TORCH_NVCC_HEADER="${PATCH_TORCH_NVCC_HEADER:-1}"

MAX_JOBS="${MAX_JOBS:-8}"
APEX_COMMIT="${APEX_COMMIT:-f199212da7234bf9be2244cad5b9bfa2f5fe2675}"
WORK_ROOT="${WORK_ROOT:-$HOME/.cache/megatron-installer}"
APEX_DIR="${APEX_DIR:-$WORK_ROOT/apex}"
TE_SOURCE_DIR="${TE_SOURCE_DIR:-$WORK_ROOT/TransformerEngine-${TE_GIT_COMMIT:0:8}}"
export CUDA_HOME

OPENMPI_HOME="${OPENMPI_HOME:-/home/software/openmpi/5.0.10-cuda}"
NCCL_ENV_SCRIPT="${NCCL_ENV_SCRIPT:-/home/software/nccl-env.sh}"

usage() {
    cat <<'EOF'
Usage:
  bash install_megatron_uv.sh
  bash install_megatron_uv.sh --help

Common overrides:
  PROJECT_DIR=/path/to/Megatron_LM_trial bash install_megatron_uv.sh
  VENV_DIR=/path/to/.venv bash install_megatron_uv.sh
  INSTALL_APEX=0 bash install_megatron_uv.sh
  INSTALL_FLASH_ATTN=0 bash install_megatron_uv.sh
  INSTALL_TRAINING_RUNTIME_DEPS=0 bash install_megatron_uv.sh
  PATCH_TORCH_NVCC_HEADER=0 bash install_megatron_uv.sh
  NVTE_CUDA_ARCHS=120 bash install_megatron_uv.sh  # RTX 5090
  NVTE_CUDA_ARCHS=89 bash install_megatron_uv.sh   # RTX 4090
  TE_SOURCE_DIR=/path/to/pinned/TransformerEngine bash install_megatron_uv.sh
  USE_TOOLKIT_CUBLAS=1 bash install_megatron_uv.sh # toolkit cuBLAS, if needed
  PYTORCH_BACKEND=cu130 bash install_megatron_uv.sh

Notes:
  - Installs Python packages into PROJECT_DIR/.venv with uv.
  - Does not install system CUDA, drivers, tmux, or OpenMPI.
  - Defaults target PyTorch CUDA 13.0 wheels via uv --torch-backend cu130.
EOF
}

step() {
    [ -t 1 ] && printf '\033]0;%s\007' "install_megatron_uv: $1"
    printf '\n========== %s ==========\n' "$1"
}

run_cmd() {
    printf '[CMD] '
    printf '%q ' "$@"
    printf '\n'
    "$@"
}

run_shell() {
    printf '[CMD] bash -lc %q\n' "$*"
    bash -lc "$*"
}

prepend_env_path() {
    local var_name="$1"
    local value="$2"
    local current_value="${!var_name:-}"

    [ -n "$value" ] || return 0
    [ -d "$value" ] || return 0

    case ":$current_value:" in
        *":$value:"*) ;;
        *) export "$var_name=$value${current_value:+:$current_value}" ;;
    esac
}

uv_pip_install() {
    run_cmd uv -v pip install --python "$VENV_PYTHON" "$@"
}

uv_pip_install_no_proxy() {
    run_cmd env \
        -u HTTP_PROXY \
        -u HTTPS_PROXY \
        -u http_proxy \
        -u https_proxy \
        -u ALL_PROXY \
        -u all_proxy \
        uv -v pip install --python "$VENV_PYTHON" "$@"
}

uv_pip_uninstall() {
    run_cmd uv -v pip uninstall --python "$VENV_PYTHON" "$@"
}

ensure_uv() {
    step "检查并安装 uv"

    if command -v uv >/dev/null 2>&1; then
        run_cmd uv --version
        return 0
    fi

    if command -v curl >/dev/null 2>&1; then
        run_shell 'curl -LsSf https://astral.sh/uv/install.sh | sh'
    elif command -v wget >/dev/null 2>&1; then
        run_shell 'wget -qO- https://astral.sh/uv/install.sh | sh'
    else
        printf '缺少 curl/wget，无法自动安装 uv。\n' >&2
        exit 1
    fi

    export PATH="$HOME/.local/bin:$PATH"
    command -v uv >/dev/null 2>&1 || {
        printf 'uv 已安装但当前 shell 没找到，请检查 PATH。\n' >&2
        exit 1
    }
    run_cmd uv --version
}

ensure_venv() {
    local py_version

    step "创建/复用 uv 虚拟环境"
    [ -d "$PROJECT_DIR" ] || {
        printf '项目目录不存在: %s\n' "$PROJECT_DIR" >&2
        exit 1
    }

    run_cmd uv python install "$PYTHON_VERSION"

    if [ ! -x "$VENV_PYTHON" ]; then
        run_cmd uv venv "$VENV_DIR" --python "$PYTHON_VERSION"
    else
        printf '检测到已有虚拟环境: %s\n' "$VENV_DIR"
    fi

    py_version="$("$VENV_PYTHON" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
    [ "$py_version" = "$PYTHON_VERSION" ] || {
        printf 'Python 版本不匹配: 当前 .venv 是 %s，要求是 %s\n' "$py_version" "$PYTHON_VERSION" >&2
        printf '如需重建，请先删除: %s\n' "$VENV_DIR" >&2
        exit 1
    }

    export VIRTUAL_ENV="$VENV_DIR"
    prepend_env_path PATH "$VENV_DIR/bin"

    run_cmd "$VENV_PYTHON" -V
}

configure_base_paths() {
    step "配置 CUDA/OpenMPI 路径"

    [ -d "$CUDA_HOME" ] || {
        printf 'CUDA_HOME 不存在: %s\n' "$CUDA_HOME" >&2
        exit 1
    }

    prepend_env_path PATH "$CUDA_HOME/bin"
    prepend_env_path LD_LIBRARY_PATH "$CUDA_HOME/lib64"
    prepend_env_path LIBRARY_PATH "$CUDA_HOME/lib64"
    prepend_env_path C_INCLUDE_PATH "$CUDA_HOME/include"
    prepend_env_path CPLUS_INCLUDE_PATH "$CUDA_HOME/include"

    prepend_env_path LD_LIBRARY_PATH "$VENV_DIR/lib"
    prepend_env_path LIBRARY_PATH "$VENV_DIR/lib"
    prepend_env_path C_INCLUDE_PATH "$VENV_DIR/include"
    prepend_env_path CPLUS_INCLUDE_PATH "$VENV_DIR/include"

    if [ -d "$OPENMPI_HOME" ]; then
        prepend_env_path PATH "$OPENMPI_HOME/bin"
        prepend_env_path LD_LIBRARY_PATH "$OPENMPI_HOME/lib"
        prepend_env_path LIBRARY_PATH "$OPENMPI_HOME/lib"
        prepend_env_path C_INCLUDE_PATH "$OPENMPI_HOME/include"
        prepend_env_path CPLUS_INCLUDE_PATH "$OPENMPI_HOME/include"
    else
        printf '未找到 OpenMPI: %s，跳过 OpenMPI 路径配置。\n' "$OPENMPI_HOME"
    fi

    command -v nvcc >/dev/null 2>&1 || {
        printf '缺少 nvcc，请检查 CUDA_HOME/PATH。当前 CUDA_HOME=%s\n' "$CUDA_HOME" >&2
        exit 1
    }
    run_cmd nvcc --version
}

collect_nvidia_package_paths() {
    local kind="$1"

    "$VENV_PYTHON" - "$kind" <<'PY'
import pathlib
import sys
import sysconfig

kind = sys.argv[1]
root = pathlib.Path(sysconfig.get_path('purelib')) / 'nvidia'
if root.is_dir():
    for directory in sorted(root.rglob(kind)):
        if directory.is_dir():
            print(directory)

PY
}

configure_python_nvidia_paths() {
    local path

    step "配置 Python NVIDIA 包路径"

    while IFS= read -r path; do
        prepend_env_path LD_LIBRARY_PATH "$path"
        prepend_env_path LIBRARY_PATH "$path"
    done < <(collect_nvidia_package_paths lib)

    while IFS= read -r path; do
        prepend_env_path C_INCLUDE_PATH "$path"
        prepend_env_path CPLUS_INCLUDE_PATH "$path"
    done < <(collect_nvidia_package_paths include)

    printf 'LD_LIBRARY_PATH=%s\n' "${LD_LIBRARY_PATH:-}"
    printf 'C_INCLUDE_PATH=%s\n' "${C_INCLUDE_PATH:-}"
}

install_python_deps() {
    step "安装 Python 构建依赖"
    uv_pip_install --upgrade pip "setuptools>=77,<80" wheel
    uv_pip_install "numpy<2.0.0" packaging regex pybind11 six pyyaml ninja psutil
}

install_training_runtime_deps() {
    step "安装训练运行依赖"

    if [ "$INSTALL_TRAINING_RUNTIME_DEPS" != "1" ]; then
        printf 'INSTALL_TRAINING_RUNTIME_DEPS=%s，跳过训练运行依赖。\n' "$INSTALL_TRAINING_RUNTIME_DEPS"
        return 0
    fi

    uv_pip_install \
        -i "$PYPI_INDEX_URL" \
        "wandb==$WANDB_VERSION" \
        "tensorboard==$TENSORBOARD_VERSION" \
        tqdm einops scipy requests tiktoken sentencepiece transformers tensorstore

    uv_pip_install_no_proxy \
        "emerging-optimizers @ git+${EMERGING_OPTIMIZERS_GIT_URL}@${EMERGING_OPTIMIZERS_GIT_REF}"
}

ensure_torch_installed() {
    local current_torch_version

    step "检查并安装 PyTorch"
    current_torch_version="$("$VENV_PYTHON" - <<'PY'
try:
    import torch
    print(torch.__version__)
except Exception:
    print("")
PY
)"

    if [ "$current_torch_version" = "$TORCH_VERSION_EXPECTED" ]; then
        printf '当前 torch 版本已匹配: %s\n' "$current_torch_version"
        return 0
    fi

    if [ -n "$current_torch_version" ]; then
        printf '当前 torch 版本是: %s，准备重装为 %s\n' "$current_torch_version" "$TORCH_VERSION_EXPECTED"
        uv_pip_uninstall torch || true
    else
        printf '当前未安装 torch，准备安装 %s\n' "$TORCH_VERSION_EXPECTED"
    fi

    if [ -n "$PYTORCH_INDEX_URL" ]; then
        uv_pip_install --index-url "$PYTORCH_INDEX_URL" "torch==$TORCH_VERSION"
    else
        uv_pip_install --torch-backend "$PYTORCH_BACKEND" "torch==$TORCH_VERSION"
    fi
}

install_cudnn() {
    step "安装 cuDNN Python wheel"

    if [ "$INSTALL_CUDNN" != "1" ]; then
        printf 'INSTALL_CUDNN=%s，跳过 cuDNN 安装。\n' "$INSTALL_CUDNN"
        return 0
    fi

    uv_pip_install "$CUDNN_PACKAGE"
}

install_project_editable() {
    step "安装 Megatron 项目"

    if [ "$INSTALL_PROJECT_EDITABLE" != "1" ]; then
        printf 'INSTALL_PROJECT_EDITABLE=%s，跳过项目 editable 安装。\n' "$INSTALL_PROJECT_EDITABLE"
        return 0
    fi

    [ -f "$PROJECT_DIR/pyproject.toml" ] || {
        printf '未找到 pyproject.toml，跳过项目安装: %s\n' "$PROJECT_DIR"
        return 0
    }

    uv_pip_install --no-deps -e "$PROJECT_DIR"
}

install_transformer_engine() {
    step "编译 Transformer Engine"
    if [ "$INSTALL_TRANSFORMER_ENGINE" != "1" ]; then
        return 0
    fi
    : "${NVTE_CUDA_ARCHS:?设置 NVTE_CUDA_ARCHS=89（4090）或120（5090）；不要自动枚举节点GPU}"
    case "$NVTE_CUDA_ARCHS" in
        89|120|120a|'89;120'|'89;120a') ;;
        *) printf '不支持的目标架构: %s\n' "$NVTE_CUDA_ARCHS" >&2; exit 1 ;;
    esac
    if [ ! -d "$TE_SOURCE_DIR/.git" ]; then
        [ ! -e "$TE_SOURCE_DIR" ] || { printf '非git目录已存在: %s\n' "$TE_SOURCE_DIR" >&2; exit 1; }
        mkdir -p "$(dirname "$TE_SOURCE_DIR")"
        run_cmd git clone --no-checkout "$TE_GIT_URL" "$TE_SOURCE_DIR"
        run_cmd git -C "$TE_SOURCE_DIR" checkout --detach "$TE_GIT_COMMIT"
    fi
    [ "$(git -C "$TE_SOURCE_DIR" rev-parse HEAD)" = "$TE_GIT_COMMIT" ] || {
        printf 'TE源码提交不匹配；请提供正确的TE_SOURCE_DIR，本脚本不重置已有源码。\n' >&2
        exit 1
    }
    run_cmd git -C "$TE_SOURCE_DIR" submodule update --init --recursive
    git -C "$TE_SOURCE_DIR" diff --quiet && git -C "$TE_SOURCE_DIR" diff --cached --quiet || {
        printf 'TE源码存在已跟踪文件的修改；请使用干净的官方源码目录。\n' >&2
        exit 1
    }
    "$VENV_PYTHON" - "$TE_SOURCE_DIR" <<'PY'
from pathlib import Path
import sys
version = (Path(sys.argv[1]) / 'build_tools/VERSION.txt').read_text().strip()
if not version.startswith('2.21.'):
    raise RuntimeError(f'Expected TE 2.21 source, found {version}')
print('TE source version:', version)
PY
    uv_pip_install 'cmake>=3.21' 'pybind11[global]' ninja wheel \
        'nvidia-cudnn-frontend>=1.29.0' einops onnx onnxscript \
        pydantic nvdlfw-inspect importlib-metadata
    export NVTE_FRAMEWORK=pytorch
    export NVTE_BUILD_MAX_JOBS="$MAX_JOBS"
    export NVTE_BUILD_THREADS_PER_JOB="${NVTE_BUILD_THREADS_PER_JOB:-1}"
    export NVTE_WITH_NCCL_EP="${NVTE_WITH_NCCL_EP:-0}"
    export NVTE_UB_WITH_MPI="${NVTE_UB_WITH_MPI:-0}"
    export NVTE_WITH_CUTEDSL="${NVTE_WITH_CUTEDSL:-0}"
    export CUDNN_PATH
    CUDNN_PATH="$("$VENV_PYTHON" - <<'PY'
from importlib import metadata
from pathlib import Path
dist = metadata.distribution('nvidia-cudnn-cu13')
for f in dist.files or []:
    if str(f).endswith('/include/cudnn.h'):
        print(Path(dist.locate_file(f)).resolve().parent.parent)
        break
else:
    raise RuntimeError('cuDNN wheel headers missing: cudnn.h')
PY
)"
    run_cmd env MAX_JOBS="$MAX_JOBS" uv pip install \
        --python "$VENV_PYTHON" --no-build-isolation --no-deps --no-cache \
        --reinstall-package transformer-engine "$TE_SOURCE_DIR"
    "$VENV_PYTHON" - <<'PY'
import transformer_engine as te
import transformer_engine.pytorch
from transformer_engine.common.recipe import Float8BlockScaling, MXFP8BlockScaling
assert te.__version__.startswith('2.21.'), te.__version__
print('TE PyTorch extension:', te.__version__, te.__file__)
PY
}

install_flash_attn() {
    local package="flash-attn"
    local wheel_url=""

    step "安装 flash-attn"

    if [ "$INSTALL_FLASH_ATTN" != "1" ]; then
        printf 'INSTALL_FLASH_ATTN=%s，跳过 flash-attn。\n' "$INSTALL_FLASH_ATTN"
        return 0
    fi

    if [ -n "$FLASH_ATTN_VERSION" ]; then
        package="${package}==$FLASH_ATTN_VERSION"
    fi

    wheel_url="$("$VENV_PYTHON" - "$FLASH_ATTN_VERSION" <<'PY'
import platform
import sys

import torch

version = sys.argv[1]
if not version:
    raise SystemExit(0)

cuda = torch.version.cuda or ""
cuda_major = cuda.split(".", 1)[0]
torch_version = torch.__version__.split("+", 1)[0]
torch_major_minor = ".".join(torch_version.split(".")[:2])
abi = "TRUE" if torch._C._GLIBCXX_USE_CXX11_ABI else "FALSE"
py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
machine = platform.machine()

if machine == "x86_64" and cuda_major:
    filename = (
        f"flash_attn-{version}+cu{cuda_major}torch{torch_major_minor}"
        f"cxx11abi{abi}-{py_tag}-{py_tag}-linux_x86_64.whl"
    )
    url_filename = filename.replace("+", "%2B")
    print(
        "https://github.com/Dao-AILab/flash-attention/releases/download/"
        f"v{version}/{url_filename}"
    )
PY
)"

    if [ -n "$wheel_url" ]; then
        printf '优先尝试预编译 wheel: %s\n' "$wheel_url"
        if run_cmd uv pip install --python "$VENV_PYTHON" --reinstall --no-deps "$wheel_url"; then
            return 0
        fi
        printf '预编译 wheel 不可用，回退到源码构建: %s\n' "$package"
    fi

    run_cmd env MAX_JOBS="$MAX_JOBS" uv pip install \
        --python "$VENV_PYTHON" \
        -i "$FLASH_ATTN_INDEX_URL" \
        --no-build-isolation \
        --no-deps \
        "$package"
}

patch_torch_headers_for_nvcc() {
    local header
    local backup
    local old_line='return {impl_->list.begin() + static_cast<typename decltype(impl_->list)::difference_type>(pos)};'
    local new_line='return {impl_->list.begin() + static_cast<c10::detail::ListImpl::list_type::difference_type>(pos)};'

    step "修补 PyTorch 头文件以兼容 nvcc"

    if [ "$PATCH_TORCH_NVCC_HEADER" != "1" ]; then
        printf 'PATCH_TORCH_NVCC_HEADER=%s，跳过 PyTorch 头文件补丁。\n' "$PATCH_TORCH_NVCC_HEADER"
        return 0
    fi

    header="$("$VENV_PYTHON" - <<'PY'
import os
import torch

print(os.path.join(os.path.dirname(torch.__file__), "include", "ATen", "core", "List_inl.h"))
PY
)"
    backup="${header}.bak-nvcc-typename"

    [ -f "$header" ] || {
        printf '未找到 PyTorch 头文件: %s\n' "$header" >&2
        exit 1
    }

    if grep -Fq "$new_line" "$header"; then
        printf 'PyTorch 头文件已包含 nvcc 兼容补丁: %s\n' "$header"
        return 0
    fi

    if ! grep -Fq "$old_line" "$header"; then
        printf 'PyTorch 头文件内容与预期不一致，未自动补丁: %s\n' "$header" >&2
        exit 1
    fi

    [ -f "$backup" ] || run_cmd cp "$header" "$backup"
    run_cmd sed -i \
        "s|$old_line|$new_line|" \
        "$header"
}

install_apex() {
    step "安装 apex"

    if [ "$INSTALL_APEX" != "1" ]; then
        printf 'INSTALL_APEX=%s，跳过 apex。\n' "$INSTALL_APEX"
        return 0
    fi

    mkdir -p "$WORK_ROOT"

    if [ -d "$APEX_DIR/.git" ]; then
        printf '检测到本地 apex 缓存，直接复用: %s\n' "$APEX_DIR"
    elif [ -e "$APEX_DIR" ]; then
        printf 'APEX_DIR 已存在但不是 git 仓库: %s\n' "$APEX_DIR" >&2
        exit 1
    else
        run_cmd git clone --depth 1 https://github.com/NVIDIA/apex.git "$APEX_DIR"
        run_cmd git -C "$APEX_DIR" fetch --depth 1 origin "$APEX_COMMIT"
    fi

    if ! git -C "$APEX_DIR" cat-file -e "$APEX_COMMIT^{commit}" 2>/dev/null; then
        run_cmd git -C "$APEX_DIR" fetch --depth 1 origin "$APEX_COMMIT"
    fi

    run_cmd git -C "$APEX_DIR" checkout -f "$APEX_COMMIT"
    run_cmd sed -i \
        's/if bare_metal_version != torch_binary_version:/if bare_metal_version.major != torch_binary_version.major:/' \
        "$APEX_DIR/setup.py"
    run_cmd rm -rf "$APEX_DIR/build"

    (
        cd "$APEX_DIR"
        run_cmd env \
            MAX_JOBS="$MAX_JOBS" \
            NVCC_APPEND_FLAGS="--threads 4" \
            APEX_PARALLEL_BUILD="$MAX_JOBS" \
            APEX_CPP_EXT=1 \
            APEX_CUDA_EXT=1 \
            uv pip install \
                --python "$VENV_PYTHON" \
                -v \
                --no-build-isolation \
                --no-deps \
                .
    )
}

check_system_tools() {
    step "检查系统工具"

    if command -v tmux >/dev/null 2>&1; then
        run_cmd tmux -V
    else
        printf 'tmux 未安装；uv 不管理系统命令。如需 tmux，请用系统包管理器安装。\n'
    fi

    if command -v mpirun >/dev/null 2>&1; then
        run_cmd mpirun --version
    else
        printf 'mpirun 未安装或未在 PATH。当前 OPENMPI_HOME=%s\n' "$OPENMPI_HOME"
    fi

    if [ -f "$NCCL_ENV_SCRIPT" ]; then
        printf '检测到 NCCL/MPI 运行时配置脚本: %s\n' "$NCCL_ENV_SCRIPT"
        printf '多机训练前可按需执行: source %q\n' "$NCCL_ENV_SCRIPT"
    fi
}

final_check() {
    step "最终检查"

    run_cmd env \
        INSTALL_PROJECT_EDITABLE="$INSTALL_PROJECT_EDITABLE" \
        INSTALL_TRAINING_RUNTIME_DEPS="$INSTALL_TRAINING_RUNTIME_DEPS" \
        INSTALL_TRANSFORMER_ENGINE="$INSTALL_TRANSFORMER_ENGINE" \
        INSTALL_FLASH_ATTN="$INSTALL_FLASH_ATTN" \
        INSTALL_APEX="$INSTALL_APEX" \
        "$VENV_PYTHON" - <<'PY'
import importlib
import os
import sys

print("python:", sys.version.split()[0])
print("executable:", sys.executable)

import torch
print("torch:", torch.__version__)
print("torch cuda:", torch.version.cuda)
print("GPU smoke test: run separately inside the intended Slurm allocation")

modules = []
if os.environ.get("INSTALL_PROJECT_EDITABLE") == "1":
    modules.append("megatron.core")
if os.environ.get("INSTALL_TRAINING_RUNTIME_DEPS") == "1":
    modules.extend(["wandb", "tensorboard", "emerging_optimizers"])
if os.environ.get("INSTALL_TRANSFORMER_ENGINE") == "1":
    modules.extend(["transformer_engine", "transformer_engine.pytorch"])
if os.environ.get("INSTALL_FLASH_ATTN") == "1":
    modules.append("flash_attn")
if os.environ.get("INSTALL_APEX") == "1":
    modules.append("apex")

for module in modules:
    try:
        imported = importlib.import_module(module)
        print(f"{module}: {getattr(imported, '__version__', 'ok')}")
    except Exception as exc:
        print(f"{module}: import failed: {type(exc).__name__}: {exc}")
        raise
PY
}

write_runtime_env() {
    local destination="$PROJECT_DIR/activate-training-env.sh"
    local nvidia_libs
    nvidia_libs="$(collect_nvidia_package_paths lib | paste -sd: -)"
    {
        printf '#!/usr/bin/env bash\n'
        printf 'source %q\n' "$VENV_DIR/bin/activate"
        printf 'export CUDA_HOME=%q\n' "$CUDA_HOME"
        printf 'export PATH=%q:$PATH\n' "$CUDA_HOME/bin"
        printf 'export LD_LIBRARY_PATH=%q${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}\n' "$nvidia_libs:$CUDA_HOME/lib64"
        printf 'export NVTE_CUDA_INCLUDE_PATH=%q\n' "$CUDA_HOME/include"
        if [ "$USE_TOOLKIT_CUBLAS" = "1" ]; then
            printf 'export LD_PRELOAD=%q${LD_PRELOAD:+:$LD_PRELOAD}\n' "$CUDA_HOME/lib64/libcublasLt.so.13:$CUDA_HOME/lib64/libcublas.so.13"
        fi
    } > "$destination"
    printf '运行环境脚本: %s\n' "$destination"
}

main() {
    case "${1:-}" in
        -h|--help)
            usage
            exit 0
            ;;
        "")
            ;;
        *)
            printf '未知参数: %s\n\n' "$1" >&2
            usage >&2
            exit 2
            ;;
    esac

    if [ "$INSTALL_TRANSFORMER_ENGINE" = "1" ] || [ "$INSTALL_APEX" = "1" ] || [ "$INSTALL_FLASH_ATTN" = "1" ]; then
        : "${NVTE_CUDA_ARCHS:?设置NVTE_CUDA_ARCHS=89或120}"
        case "$NVTE_CUDA_ARCHS" in
            89) export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9}" ;;
            120|120a) export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}" ;;
            '89;120'|'89;120a') export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9;12.0}" ;;
            *) printf '不支持的目标架构: %s\n' "$NVTE_CUDA_ARCHS" >&2; exit 1 ;;
        esac
    fi
    export CUDA_VISIBLE_DEVICES=""
    step "检查环境"
    command -v git >/dev/null 2>&1 || { printf '缺少命令: git\n' >&2; exit 1; }

    if [ -n "${CONDA_PREFIX:-}" ]; then
        printf '提示：当前 shell 检测到 CONDA_PREFIX=%s；本脚本仍会安装到 uv venv: %s\n' "$CONDA_PREFIX" "$VENV_DIR"
    fi

    ensure_uv
    ensure_venv
    configure_base_paths
    install_python_deps
    ensure_torch_installed
    mkdir -p "$WORK_ROOT"
    export UV_CONSTRAINT="$WORK_ROOT/torch-${TORCH_VERSION_EXPECTED}.constraints.txt"
    printf 'torch==%s\n' "$TORCH_VERSION_EXPECTED" > "$UV_CONSTRAINT"
    if [ "$USE_TOOLKIT_CUBLAS" = "1" ]; then
        for lib in libcublasLt.so.13 libcublas.so.13; do
            [ -f "$CUDA_HOME/lib64/$lib" ] || { printf 'Missing %s\n' "$CUDA_HOME/lib64/$lib" >&2; exit 1; }
        done
        export LD_PRELOAD="$CUDA_HOME/lib64/libcublasLt.so.13:$CUDA_HOME/lib64/libcublas.so.13${LD_PRELOAD:+:$LD_PRELOAD}"
    fi
    install_training_runtime_deps
    install_cudnn
    configure_python_nvidia_paths
    install_project_editable
    patch_torch_headers_for_nvcc
    install_transformer_engine
    install_flash_attn
    install_apex
    check_system_tools
    final_check
    run_cmd uv pip check --python "$VENV_PYTHON"
    write_runtime_env

    step "安装完成"
    printf '虚拟环境: %s\n' "$VENV_DIR"
    printf '训练前执行: source %q\n' "$PROJECT_DIR/activate-training-env.sh"
}

main "$@"
