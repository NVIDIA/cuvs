#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Publish the cuvs-sys and cuvs crates of a release tag to crates.io.
#
# Run from the repository root on a tag like v27.02.00, with CARGO_REGISTRY_TOKEN set. A crate version that is already on
# crates.io is skipped, so a run that stopped between the two crates can be rerun. The script succeeds only when
# crates.io lists both.

set -euo pipefail

INDEX_URL="https://index.crates.io/cu/vs"
INDEX_ATTEMPTS=30
INDEX_WAIT_SECONDS="${INDEX_WAIT_SECONDS:-10}"

fail() {
  echo "ERROR: $*" >&2
  exit 1
}

is_published() {
  local crate="$1" version="$2" versions
  # A failed request must stop the script. Treating it as "not published" would hide an outage.
  versions=$(curl --fail --silent --show-error --location --retry 5 "${INDEX_URL}/${crate}" | jq --raw-output '.vers') \
    || fail "could not read the crates.io index for ${crate}"
  grep --quiet --line-regexp --fixed-strings "${version}" <<< "${versions}"
}

wait_until_published() {
  local crate="$1" version="$2" attempt
  for ((attempt = 1; attempt <= INDEX_ATTEMPTS; attempt++)); do
    if is_published "${crate}" "${version}"; then
      echo "crates.io lists ${crate} ${version}"
      return
    fi
    sleep "${INDEX_WAIT_SECONDS}"
  done
  fail "crates.io does not list ${crate} ${version} after publishing it"
}

[[ "${GITHUB_REF_TYPE:-}" == "tag" ]] || fail "crates are published only from a release tag"
[[ "${GITHUB_REF_NAME:-}" =~ ^v([0-9]{2})\.([0-9]{2})\.([0-9]{2})$ ]] \
  || fail "'${GITHUB_REF_NAME:-}' is not a release tag like v27.02.00"
# Cargo versions have no leading zeros: v27.02.00 is 27.2.0.
VERSION="$((10#${BASH_REMATCH[1]})).$((10#${BASH_REMATCH[2]})).$((10#${BASH_REMATCH[3]}))"
[[ -n "${CARGO_REGISTRY_TOKEN:-}" ]] || fail "CARGO_REGISTRY_TOKEN is not set"

METADATA=$(cargo metadata --no-deps --format-version 1 --manifest-path rust/Cargo.toml)
for crate in cuvs-sys cuvs; do
  crate_version=$(jq --raw-output --arg crate "${crate}" '.packages[] | select(.name == $crate) | .version' <<< "${METADATA}")
  [[ "${crate_version}" == "${VERSION}" ]] \
    || fail "${crate} has version '${crate_version}', but tag ${GITHUB_REF_NAME} needs ${VERSION}"
done

# cuvs depends on cuvs-sys, so crates.io must list cuvs-sys first.
for crate in cuvs-sys cuvs; do
  if is_published "${crate}" "${VERSION}"; then
    echo "${crate} ${VERSION} is already on crates.io, skipping"
    continue
  fi
  cargo publish --manifest-path "rust/${crate}/Cargo.toml"
  wait_until_published "${crate}" "${VERSION}"
done
