#!/usr/bin/env bash
set -euo pipefail

if [[ $(uname -s) != Darwin || $(uname -m) != arm64 ]]; then
  printf '%s\n' 'Hy3D-MLX requires native arm64 macOS.' >&2
  exit 64
fi

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
RUNTIME_ROOT=${HY3D_MLX_RUNTIME_ROOT:-"${SCRIPT_DIR}/.runtime"}
ENVIRONMENT_ROOT="${RUNTIME_ROOT}/environment"
UPSTREAM_ROOT="${RUNTIME_ROOT}/upstream/Hunyuan3D-2"
UV_CACHE_ROOT="${RUNTIME_ROOT}/uv-cache"
PYTHON_INSTALL_ROOT="${RUNTIME_ROOT}/python"
EXPECTED_UPSTREAM_REVISION=f8db63096c8282cb27354314d896feba5ba6ff8a
UPSTREAM_REPOSITORY=https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git

reject_symlink_chain() {
  local candidate=$1
  while [[ -n ${candidate} ]]; do
    if [[ -L ${candidate} ]]; then
      printf 'Refusing symlinked bootstrap path: %s\n' "${candidate}" >&2
      exit 64
    fi
    if [[ ${candidate} == / ]]; then
      break
    fi
    candidate=$(dirname -- "${candidate}")
  done
}

for command_name in git shasum uv; do
  if ! command -v "${command_name}" >/dev/null 2>&1; then
    printf 'Required command is unavailable: %s\n' "${command_name}" >&2
    exit 69
  fi
done

for path in "${RUNTIME_ROOT}" "${ENVIRONMENT_ROOT}" "${UPSTREAM_ROOT}"; do
  case ${path} in
    "${SCRIPT_DIR}"|"${SCRIPT_DIR}/"|/|"")
      printf 'Refusing unsafe runtime path: %s\n' "${path}" >&2
      exit 64
      ;;
  esac
done

for path in \
  "${RUNTIME_ROOT}" \
  "${ENVIRONMENT_ROOT}" \
  "${UPSTREAM_ROOT}" \
  "${UV_CACHE_ROOT}" \
  "${PYTHON_INSTALL_ROOT}"; do
  reject_symlink_chain "${path}"
done

mkdir -p "${RUNTIME_ROOT}" "${UV_CACHE_ROOT}" "${PYTHON_INSTALL_ROOT}"

if [[ ! -d ${UPSTREAM_ROOT}/.git ]]; then
  mkdir -p "$(dirname -- "${UPSTREAM_ROOT}")"
  git clone --filter=blob:none "${UPSTREAM_REPOSITORY}" "${UPSTREAM_ROOT}"
  git -C "${UPSTREAM_ROOT}" checkout --detach "${EXPECTED_UPSTREAM_REVISION}"
fi

ACTUAL_UPSTREAM_REVISION=$(git -C "${UPSTREAM_ROOT}" rev-parse HEAD)
if [[ ${ACTUAL_UPSTREAM_REVISION} != "${EXPECTED_UPSTREAM_REVISION}" ]]; then
  printf 'Unexpected Tencent upstream revision: %s\n' \
    "${ACTUAL_UPSTREAM_REVISION}" >&2
  exit 65
fi
if [[ -n $(git -C "${UPSTREAM_ROOT}" status --short --untracked-files=all) ]]; then
  printf 'Tencent upstream checkout has local changes: %s\n' \
    "${UPSTREAM_ROOT}" >&2
  exit 65
fi

export UV_CACHE_DIR="${UV_CACHE_ROOT}"
export UV_PYTHON_INSTALL_DIR="${PYTHON_INSTALL_ROOT}"
export UV_PROJECT_ENVIRONMENT="${ENVIRONMENT_ROOT}/venv"

uv python install 3.12
uv sync \
  --project "${SCRIPT_DIR}" \
  --locked \
  --no-dev \
  --python 3.12

PYTHON_BIN="${ENVIRONMENT_ROOT}/venv/bin/python"
if [[ ! -x ${PYTHON_BIN} ]]; then
  printf 'Bootstrap did not create Python at %s\n' "${PYTHON_BIN}" >&2
  exit 70
fi

"${PYTHON_BIN}" - <<'PY'
import platform
import sys

import mlx.core as mx

if platform.system() != "Darwin" or platform.machine() != "arm64":
    raise SystemExit("MLX Python is not native arm64 macOS")
if sys.version_info[:2] != (3, 12):
    raise SystemExit(f"Expected Python 3.12, found {platform.python_version()}")
value = mx.array([1.0, 2.0], dtype=mx.float16)
mx.eval(value)
if value.shape != (2,):
    raise SystemExit("MLX smoke check failed")
PY

FREEZE_PATH="${ENVIRONMENT_ROOT}/environment.freeze.txt"
FREEZE_MARKER="${ENVIRONMENT_ROOT}/environment.freeze.sha256"
TEMPORARY_FREEZE=$(mktemp "${ENVIRONMENT_ROOT}/.environment.freeze.XXXXXX")
uv pip freeze --no-config --python "${PYTHON_BIN}" >"${TEMPORARY_FREEZE}"
mv "${TEMPORARY_FREEZE}" "${FREEZE_PATH}"
shasum -a 256 "${FREEZE_PATH}" | awk '{print $1}' >"${FREEZE_MARKER}"

{
  sw_vers
  uname -a
  printf 'official_repository=%s\n' "${UPSTREAM_REPOSITORY}"
  printf 'official_revision=%s\n' "${ACTUAL_UPSTREAM_REVISION}"
  printf 'dependency_lock_sha256=%s\n' \
    "$(shasum -a 256 "${SCRIPT_DIR}/uv.lock" | awk '{print $1}')"
  "${PYTHON_BIN}" -c \
    'import importlib.metadata, platform; print(f"python={platform.python_version()}"); print("mlx=" + importlib.metadata.version("mlx"))'
} >"${ENVIRONMENT_ROOT}/system.txt"

printf 'Hy3D-MLX environment: %s\n' "${ENVIRONMENT_ROOT}"
printf 'Pinned Tencent checkout: %s @ %s\n' \
  "${UPSTREAM_ROOT}" "${ACTUAL_UPSTREAM_REVISION}"
