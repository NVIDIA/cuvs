# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import generate_api_reference as generator  # noqa: E402


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A scratch repository for the generator's Java sources."""
    monkeypatch.setattr(generator, "REPO_DIR", tmp_path)
    return tmp_path


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_inherited_members_leave_out_constructors(repo):
    base = write(
        repo / "CompatKnnVectorsReader.java",
        "abstract class CompatKnnVectorsReader {\n"
        "  /** Creates it. */\n"
        "  protected CompatKnnVectorsReader(int size) {}\n"
        "  /** Searches. */\n"
        "  public void search() {}\n"
        "}\n",
    )
    reader = generator.parse_java_class(
        write(
            repo / "Reader.java",
            "public class Reader extends CompatKnnVectorsReader {}\n",
        )
    )
    assert reader.signature == "public class Reader extends KnnVectorsReader"
    inherited = generator.inherited_java_members(reader, base)
    assert [member.name for member in inherited] == ["search"]


def test_nested_class_with_a_hidden_base_is_rejected(repo):
    write(
        repo / "src" / "Outer.java",
        "public class Outer {\n"
        "  public static class Reader extends CompatKnnVectorsReader {}\n"
        "}\n",
    )
    with pytest.raises(
        SystemExit, match="Outer.Reader extends CompatKnnVectorsReader"
    ):
        generator.collect_java_classes([repo / "src"])


def test_undocumented_override_is_noted(repo):
    klass = generator.parse_java_class(
        write(
            repo / "Query.java",
            "public class Query {\n"
            "  @Override public String toString() {}\n"
            "  /** Documented. */\n"
            "  @Override public int hashCode() {}\n"
            '  public static final String MARKER = "@Override";\n'
            "}\n",
        )
    )
    descriptions = {
        member.name: generator.java_member_description(member)
        for member in klass.members
    }
    assert descriptions == {
        "toString": ["_Overrides an inherited method._"],
        "hashCode": ["Documented."],
        "MARKER": [],
    }
