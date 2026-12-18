#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Give the Java and Lucene builds a -SNAPSHOT version unless this is a release build.
#
# Maven reserves plain versions for releases: the Sonatype snapshot repository only accepts
# versions ending in -SNAPSHOT, and Maven Central never accepts them. It rewrites the same
# CUVS_JAVA#VERSION_UPDATE_MARKER sections and build.sh VERSION= lines that
# ci/release/update-version.sh maintains, in place, in the checkout.
#
# Only the job that builds cuvs-java decides (ci/build_java.sh, with no arguments): it stamps in
# GitHub Actions, except for release builds. Run locally, it changes nothing unless given --force.
#
# Every later job consumes that job's cuvs-java artifact, possibly from a run of another build
# type (rapids-download-from-github picks the newest build.yaml run for the branch and commit),
# and so follows the artifact instead of deciding again: with --match, it stamps exactly when
# the artifact's pom.xml carries a -SNAPSHOT version. That also holds when a CI job is
# reproduced locally against downloaded artifacts.
#
# Usage: java/ci/use_snapshot_version.sh [--force | --match <cuvs-java pom.xml>]
#   --force  stamp outside CI, and even for a release build
#   --match  stamp if and only if the given cuvs-java POM has a -SNAPSHOT version

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MARKER_START='<!--CUVS_JAVA#VERSION_UPDATE_MARKER_START-->'
MARKER_END='<!--CUVS_JAVA#VERSION_UPDATE_MARKER_END-->'
BUILD_SCRIPTS=(java/build.sh java/cuvs-lucene/build.sh)

usage() {
  echo "Usage: $0 [--force | --match <cuvs-java pom.xml>]" >&2
  exit 1
}

FORCE=false
MATCH_POM=""
case "${1:-}" in
  "") [[ $# -eq 0 ]] || usage ;;
  --force) [[ $# -eq 1 ]] || usage; FORCE=true ;;
  --match) [[ $# -eq 2 && -n "$2" ]] || usage; MATCH_POM="$2" ;;
  *) usage ;;
esac

if [[ -n "${MATCH_POM}" ]]; then
  if [[ ! -f "${MATCH_POM}" ]]; then
    echo "Could not find the cuvs-java POM ${MATCH_POM}" >&2
    exit 1
  fi
  # The project's own version (cuvs-java has no parent), not a dependency's.
  ARTIFACT_VERSION=$(python3 -I - "${MATCH_POM}" <<'EOF'
import sys
import xml.etree.ElementTree as ET

root = ET.parse(sys.argv[1]).getroot()
print(root.findtext("{http://maven.apache.org/POM/4.0.0}version") or "")
EOF
  )
  if [[ -z "${ARTIFACT_VERSION}" ]]; then
    echo "Could not read the version of ${MATCH_POM}" >&2
    exit 1
  fi
  if [[ "${ARTIFACT_VERSION}" != *-SNAPSHOT ]]; then
    echo "The cuvs-java artifact is ${ARTIFACT_VERSION}: keeping the checked-in Java and Lucene version"
    exit 0
  fi
  echo "The cuvs-java artifact is ${ARTIFACT_VERSION}: stamping the checkout to match"
elif [[ "${FORCE}" != true ]]; then
  if [[ "${GITHUB_ACTIONS:-}" != true ]]; then
    echo "Not running in GitHub Actions: keeping the checked-in Java and Lucene version (--force to stamp)"
    exit 0
  fi
  # The rule rapids-is-release-build applies (and the shared Maven publisher with it), tested
  # here directly so that a missing tool can never turn a release build into a snapshot.
  if [[ "${RAPIDS_BUILD_TYPE:-}" == "release-candidate" ]] \
    || [[ "${GITHUB_REF:-}" =~ ^refs/tags/v[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    echo "Release build: keeping the release version for Java and Lucene"
    exit 0
  fi
fi

cd "${REPO_ROOT}"

# cuvs-java's own version is the reference; every other marker must agree with it.
VERSION=$(sed -n "s|.*${MARKER_START}<version>\([^<]*\)</version>${MARKER_END}.*|\1|p" \
  java/cuvs-java/pom.xml | head -n 1)
if [[ -z "${VERSION}" ]]; then
  echo "Could not read the cuvs-java version from java/cuvs-java/pom.xml" >&2
  exit 1
fi
VERSION="${VERSION%-SNAPSHOT}"
SNAPSHOT="${VERSION}-SNAPSHOT"
if [[ -n "${MATCH_POM}" && "${ARTIFACT_VERSION}" != "${SNAPSHOT}" ]]; then
  echo "The cuvs-java artifact is ${ARTIFACT_VERSION}, but this checkout is ${VERSION}" >&2
  exit 1
fi

# Tracked files only, so copies of pom.xml under target/ are never touched. Collected into a
# variable first: a failing command inside a process substitution would not stop the script.
TRACKED_POMS=$(git ls-files -- '*pom.xml')
mapfile -t TRACKED <<< "${TRACKED_POMS}"
POMS=()
for pom in "${TRACKED[@]}"; do
  [[ -n "${pom}" ]] || continue
  if grep -q -F "${MARKER_START}" "${pom}"; then
    POMS+=("${pom}")
  fi
done
if [[ "${#POMS[@]}" -eq 0 ]]; then
  echo "Found no POMs with a ${MARKER_START} version marker" >&2
  exit 1
fi

# Check every file before rewriting any, so a failure never leaves the tree half stamped. A file
# may already carry the snapshot (a re-run): that is accepted and left alone.
for pom in "${POMS[@]}"; do
  if grep -F "${MARKER_START}" "${pom}" \
    | grep -v -q -E "<version>${VERSION//./\\.}(-SNAPSHOT)?</version>"; then
    echo "${pom} has a version marker that is not ${VERSION}" >&2
    exit 1
  fi
done
for script in "${BUILD_SCRIPTS[@]}"; do
  if ! grep -q -E "^VERSION=\"${VERSION//./\\.}(-SNAPSHOT)?\"" "${script}"; then
    echo "${script} does not set VERSION=\"${VERSION}\"" >&2
    exit 1
  fi
done

for pom in "${POMS[@]}"; do
  sed -i "s|${MARKER_START}<version>${VERSION}</version>${MARKER_END}|${MARKER_START}<version>${SNAPSHOT}</version>${MARKER_END}|g" "${pom}"
done
for script in "${BUILD_SCRIPTS[@]}"; do
  sed -i "s|^VERSION=\"${VERSION}\"|VERSION=\"${SNAPSHOT}\"|" "${script}"
done

echo "Java and Lucene version set to ${SNAPSHOT} in ${#POMS[@]} POMs and ${#BUILD_SCRIPTS[@]} build scripts"
