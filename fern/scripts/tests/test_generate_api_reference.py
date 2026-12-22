# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import generate_api_reference as generator  # noqa: E402
from java_source import parse_java_source  # noqa: E402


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


def test_compat_members_show_the_signature_of_each_lucene_release(repo):
    lucene = repo / "java" / "cuvs-lucene"
    for version, variant in [
        ("10.2", "reader-102"),
        ("10.3", "reader-103"),
        ("10.10", "reader-103"),
    ]:
        write(
            lucene / f"lucene-{version}" / "pom.xml",
            f"<cuvs.lucene.compat.reader>{variant}</cuvs.lucene.compat.reader>",
        )
    package = Path("src", "main", "java", "com", "example")
    write(
        lucene
        / "compat"
        / "reader-102"
        / package
        / "CompatKnnVectorsReader.java",
        "abstract class CompatKnnVectorsReader {\n"
        "  public void search(float[] target, Bits acceptDocs) {}\n"
        "  public void search(byte[] target, Bits acceptDocs) {}\n"
        "  public void close() {}\n"
        "  long count() {}\n"
        "}\n",
    )
    base = write(
        lucene
        / "compat"
        / "reader-103"
        / package
        / "CompatKnnVectorsReader.java",
        "abstract class CompatKnnVectorsReader {\n"
        "  public void search(float[] target, AcceptDocs acceptDocs) {}\n"
        "  public void search(byte[] target, AcceptDocs acceptDocs) {}\n"
        "  public void close() {}\n"
        "  public int count() {}\n"
        "}\n",
    )
    reader = generator.parse_java_class(
        write(
            repo / "Reader.java",
            "public class Reader extends CompatKnnVectorsReader {}\n",
        )
    )
    signatures = [
        generator.java_member_signature(member)
        for member in generator.inherited_java_members(reader, base)
    ]
    assert signatures == [
        [
            "// Since Lucene 10.3",
            "public void search(float[] target, AcceptDocs acceptDocs)",
            "// Lucene 10.2",
            "public void search(float[] target, Bits acceptDocs)",
        ],
        [
            "// Since Lucene 10.3",
            "public void search(byte[] target, AcceptDocs acceptDocs)",
            "// Lucene 10.2",
            "public void search(byte[] target, Bits acceptDocs)",
        ],
        ["public void close()"],
        # Only the newer variants override it; Lucene may well have it before.
        ["public int count()"],
    ]
    # A class from lucene-10.3/src/since exists only from Lucene 10.3 on.
    later = generator.parse_java_class(
        write(
            lucene / "lucene-10.3" / "src" / "since" / "java" / "Later.java",
            "public class Later extends CompatKnnVectorsReader {}\n",
        )
    )
    assert [
        generator.java_member_signature(member)
        for member in generator.inherited_java_members(later, base)
    ][:2] == [
        ["public void search(float[] target, AcceptDocs acceptDocs)"],
        ["public void search(byte[] target, AcceptDocs acceptDocs)"],
    ]


@pytest.mark.parametrize(
    ("versions", "expected"),
    [
        (["10.2"], "Lucene 10.2"),
        (["10.2", "10.3"], "Lucene 10.2 to 10.3"),
        (["10.3", "10.4"], "Since Lucene 10.3"),
        (["10.4"], "Since Lucene 10.4"),
        (["10.2", "10.4"], "Lucene 10.2, 10.4"),
    ],
)
def test_lucene_releases(versions, expected):
    assert (
        generator.lucene_releases(versions, ["10.2", "10.3", "10.4"])
        == expected
    )


def test_only_the_hidden_base_is_inherited(repo):
    base = write(
        repo / "CompatKnnVectorsReader.java",
        "abstract class CompatKnnVectorsReader {\n"
        "  public void close() {}\n"
        "}\n"
        "class Helper {\n"
        "  public void help() {}\n"
        "}\n",
    )
    reader = generator.parse_java_class(
        write(
            repo / "Reader.java",
            "public class Reader extends CompatKnnVectorsReader {}\n",
        )
    )
    inherited = generator.inherited_java_members(reader, base)
    assert [member.name for member in inherited] == ["close"]


def test_inherit_doc_alone_counts_as_no_description(repo):
    klass = generator.parse_java_class(
        write(
            repo / "Query.java",
            "public class Query {\n"
            "  /** {@inheritDoc} */\n"
            "  @Override public String toString() {}\n"
            "}\n",
        )
    )
    assert generator.java_member_description(klass.members[0]) == [
        "_Overrides an inherited method._"
    ]


def test_another_overload_is_not_an_older_signature():
    def method(signature: bytes):
        return (
            parse_java_source(b"class A { " + signature + b" {} }")
            .types[0]
            .members[0]
        )

    newer = method(b"public void search(String f, float[] t, AcceptDocs a)")
    older = [
        method(b"public void search(String f, byte[] t, Bits a)"),
        method(b"void search(String f, float[] t, Bits a)"),
    ]
    assert generator.compat_counterpart(newer, older) is None


def test_a_field_does_not_hide_an_inherited_method(repo):
    base = write(
        repo / "CompatKnnVectorsReader.java",
        "abstract class CompatKnnVectorsReader {\n"
        "  public void close() {}\n"
        "}\n",
    )
    reader = generator.parse_java_class(
        write(
            repo / "Reader.java",
            "public class Reader extends CompatKnnVectorsReader {\n"
            "  public int close;\n"
            "}\n",
        )
    )
    inherited = generator.inherited_java_members(reader, base)
    assert [member.name for member in inherited] == ["close"]


def test_constants_table_shows_arguments_and_deprecation(repo):
    algo = generator.parse_java_class(
        write(
            repo / "Algo.java",
            "public enum Algo {\n"
            "  /** Picks one. */\n"
            "  AUTO(0),\n"
            "  @Deprecated OLD(1),\n"
            "  PLAIN\n"
            "}\n",
        )
    )
    assert generator.render_java_constants(algo.constants)[4:7] == [
        "| `AUTO(0)` | Picks one. |",
        "| `OLD(1)` | Deprecated. |",
        "| `PLAIN` |  |",
    ]


def test_links_to_members_drop_the_hash():
    doc = generator.parse_javadoc(
        "/** Calls {@link #run()} and {@link Task#stop}. */"
    )
    assert generator.render_javadoc(doc) == ["Calls `run()` and `Task.stop`."]
