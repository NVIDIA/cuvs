#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Print the Maven changelist of a cuvs-java artifact: -SNAPSHOT if the version in its pom.xml ends in
# -SNAPSHOT, nothing otherwise.
#
# The Java and Lucene poms' version is ${revision}${changelist}, and only ci/build_java.sh decides
# the changelist. The jobs that consume its cuvs-java artifact build with the artifact's changelist
# instead of deciding again, since that artifact may come from a run of another build type
# (rapids-download-from-github picks the newest build.yaml run for the branch and commit):
#
#   CHANGELIST=$(java/ci/artifact_changelist.sh "${CUVS_JAVA_DIR}/pom.xml")
#   export MAVEN_ARGS="-Dchangelist=${CHANGELIST}"

set -euo pipefail

if [[ $# -ne 1 || -z "$1" ]]; then
  echo "Usage: $0 <cuvs-java pom.xml>" >&2
  exit 1
fi
if [[ ! -f "$1" ]]; then
  echo "Could not find the cuvs-java POM $1" >&2
  exit 1
fi

# The project's own version (cuvs-java has no parent), not a dependency's.
VERSION=$(python3 -I - "$1" <<'PYTHON'
import sys
import xml.etree.ElementTree as ET

root = ET.parse(sys.argv[1]).getroot()
print(root.findtext("{http://maven.apache.org/POM/4.0.0}version") or "")
PYTHON
)
if [[ ! "${VERSION}" =~ ^[0-9]+\.[0-9]+\.[0-9]+(-SNAPSHOT)?$ ]]; then
  echo "$1 has version '${VERSION}', expected a resolved YY.MM.P or YY.MM.P-SNAPSHOT" >&2
  exit 1
fi
if [[ "${VERSION}" == *-SNAPSHOT ]]; then
  echo "-SNAPSHOT"
fi
