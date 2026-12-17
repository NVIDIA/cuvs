#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

rapids-pip-retry install "cmake>=4.3,<4.5"
pyenv rehash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALL_PREFIX="${PWD}/libcuvs_c_install"
mkdir -p "${INSTALL_PREFIX}"

# Download the standalone C library artifact
case "$(arch)" in
  x86_64) ARCH="amd64" ;;
  aarch64) ARCH="arm64" ;;
  *) ARCH="$(arch)" ;;
esac
payload_name="libcuvs_c_${RAPIDS_CUDA_VERSION}_${ARCH}.tar.gz"
pkg_name="libcuvs_c.tar.gz"
rapids-logger "Download ${payload_name} artifacts from previous jobs"
DOWNLOAD_LOCATION=$(rapids-download-from-github "${payload_name}")

# Extract the artifact to a staging directory
tar -xf "${DOWNLOAD_LOCATION}/${pkg_name}" -C "${INSTALL_PREFIX}"

rapids-logger "Validate C API shared library"
C_API_LIBRARY=""
for C_API_LIBRARY_DIR in "${INSTALL_PREFIX}/lib" "${INSTALL_PREFIX}/lib64"; do
  if [[ -f "${C_API_LIBRARY_DIR}/libcuvs_c.so" ]]; then
    C_API_LIBRARY="${C_API_LIBRARY_DIR}/libcuvs_c.so"
    break
  fi
done

if [[ -z "${C_API_LIBRARY}" ]]; then
  echo "Error: C API shared library not found under ${INSTALL_PREFIX}/lib or ${INSTALL_PREFIX}/lib64" >&2
  exit 1
fi

# this script runs in environments without a CTK installed, system-install one
rapids-logger "Installing CUDA toolkit"

# CTK packages are suffixed like '*-13-3'
CTK_PACKAGE_SUFFIX="$(echo "${RAPIDS_CUDA_VERSION}" | cut -d. -f1,2 | tr '.' '-')"
CUDA_MAJOR_MINOR="$(echo "${RAPIDS_CUDA_VERSION}" | cut -d. -f1,2)"
if command -v dnf >/dev/null; then
  rocky_repos=()
  if [[ -f /etc/rocky-release ]]; then
    # Use Rocky's official server for this install after intermittent repomd.xml errors.
    # DNF expands $releasever and $basearch for the runner.
    for repo in BaseOS AppStream extras; do
      rocky_repos+=(
        "--setopt=${repo,,}.mirrorlist="
        "--setopt=${repo,,}.baseurl=https://dl.rockylinux.org/pub/rocky/\$releasever/${repo}/\$basearch/os/"
      )
    done
  fi
  dnf install \
    "${rocky_repos[@]}" \
    -y \
    --setopt=install_weak_deps=False \
    "cuda-nvrtc-${CTK_PACKAGE_SUFFIX}" \
    "libcublas-${CTK_PACKAGE_SUFFIX}" \
    "libcufile-${CTK_PACKAGE_SUFFIX}" \
    "libcurand-${CTK_PACKAGE_SUFFIX}" \
    "libcusolver-${CTK_PACKAGE_SUFFIX}" \
    "libcusparse-${CTK_PACKAGE_SUFFIX}" \
    "libnvjitlink-${CTK_PACKAGE_SUFFIX}" \
    "libnccl-*+cuda${CUDA_MAJOR_MINOR}*"
else
  apt-get update
  DEBIAN_FRONTEND=noninteractive \
    apt-get install \
      -y \
      --no-install-recommends \
      "cuda-nvrtc-${CTK_PACKAGE_SUFFIX}" \
      "libcublas-${CTK_PACKAGE_SUFFIX}" \
      "libcufile-${CTK_PACKAGE_SUFFIX}" \
      "libcurand-${CTK_PACKAGE_SUFFIX}" \
      "libcusolver-${CTK_PACKAGE_SUFFIX}" \
      "libcusparse-${CTK_PACKAGE_SUFFIX}" \
      "libnvjitlink-${CTK_PACKAGE_SUFFIX}" \
      "libnccl2=*+cuda${CUDA_MAJOR_MINOR}"
fi

C_API_SMOKE_TEST="${INSTALL_PREFIX}/bin/cuvs_c_dlsym_smoke"
"${CC:-cc}" -std=c11 -Wall -Wextra -Werror \
  "${SCRIPT_DIR}/standalone_c/dlsym_smoke.c" -ldl -o "${C_API_SMOKE_TEST}"
LD_LIBRARY_PATH="$(dirname "${C_API_LIBRARY}"):${LD_LIBRARY_PATH:-}" \
  "${C_API_SMOKE_TEST}" "${C_API_LIBRARY}"

rapids-logger "Run C API tests"
ls -l "${INSTALL_PREFIX}"
cd "$INSTALL_PREFIX"/bin/gtests/libcuvs
ctest -j8 --output-on-failure

rapids-logger "C API tests completed successfully"
