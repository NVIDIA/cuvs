# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run publish_crates.sh against a fake cargo and a fake crates.io index."""

import json
import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).with_name("publish_crates.sh")

# "cargo publish" adds the version to the fake index, unless the test asks for an upload that never shows up.
FAKE_CARGO = """#!/bin/bash
set -euo pipefail
if [[ "$1" == "metadata" ]]; then cat "$FAKE/metadata.json"; exit; fi
crate=$(basename "$(dirname "$3")")
echo "$crate" >> "$FAKE/published.log"
[[ -e "$FAKE/lost-upload" ]] || echo "{\\"vers\\":\\"$FAKE_VERSION\\"}" >> "$FAKE/index-$crate"
"""
FAKE_CURL = """#!/bin/bash
[[ -e "$FAKE/index-down" ]] && exit 22
cat "$FAKE/index-$(basename "${@: -1}")"
"""


@pytest.fixture
def publish(tmp_path):
    fake = tmp_path / "fake"
    commands = tmp_path / "bin"
    fake.mkdir()
    commands.mkdir()
    for name, text in (("cargo", FAKE_CARGO), ("curl", FAKE_CURL)):
        (commands / name).write_text(text)
        (commands / name).chmod(0o755)

    def run(
        *,
        ref="v27.02.00",
        ref_type="tag",
        crate_version="27.2.0",
        token="fake",
        already=(),
        **files,
    ):
        packages = [
            {"name": name, "version": crate_version}
            for name in ("cuvs", "cuvs-sys")
        ]
        (fake / "metadata.json").write_text(json.dumps({"packages": packages}))
        for crate in ("cuvs-sys", "cuvs"):
            versions = ["26.12.0"] + (["27.2.0"] if crate in already else [])
            (fake / f"index-{crate}").write_text(
                "".join(json.dumps({"vers": v}) + "\n" for v in versions)
            )
        for name in files:
            (fake / name.replace("_", "-")).touch()
        result = subprocess.run(
            ["bash", str(SCRIPT)],
            env={
                "PATH": f"{commands}:{os.environ['PATH']}",
                "FAKE": str(fake),
                "FAKE_VERSION": "27.2.0",
                "GITHUB_REF_NAME": ref,
                "GITHUB_REF_TYPE": ref_type,
                "CARGO_REGISTRY_TOKEN": token,
                "INDEX_WAIT_SECONDS": "0",
            },
            capture_output=True,
            text=True,
        )
        log = fake / "published.log"
        return result, log.read_text().split() if log.exists() else []

    return run


def test_publishes_the_sys_crate_first(publish):
    result, published = publish()
    assert result.returncode == 0, result.stderr
    assert published == ["cuvs-sys", "cuvs"]


@pytest.mark.parametrize(
    "already, expected",
    [(("cuvs-sys",), ["cuvs"]), (("cuvs-sys", "cuvs"), [])],
)
def test_rerun_skips_what_crates_io_already_lists(publish, already, expected):
    result, published = publish(already=already)
    assert result.returncode == 0, result.stderr
    assert published == expected


@pytest.mark.parametrize(
    "case, message",
    [
        ({"ref": "main", "ref_type": "branch"}, "only from a release tag"),
        ({"ref": "v27.02.00a"}, "not a release tag"),
        ({"ref": "v27.02.01"}, "needs 27.2.1"),
        ({"crate_version": "26.12.0"}, "needs 27.2.0"),
        ({"token": ""}, "CARGO_REGISTRY_TOKEN is not set"),
        ({"index_down": True}, "could not read the crates.io index"),
    ],
)
def test_refuses_before_publishing_anything(publish, case, message):
    result, published = publish(**case)
    assert result.returncode != 0
    assert message in result.stderr
    assert published == []


def test_fails_when_an_upload_never_reaches_the_index(publish):
    result, published = publish(lost_upload=True)
    assert result.returncode != 0
    assert "does not list cuvs-sys 27.2.0" in result.stderr
    assert published == ["cuvs-sys"]
