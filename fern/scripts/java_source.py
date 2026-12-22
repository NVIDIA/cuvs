# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read the declarations of a Java source file with tree-sitter.

``generate_api_reference.py`` uses this to find the types and members that the
Java and Lucene API pages document. Only the structure comes from here; the
text of each Javadoc comment is returned as written and interpreted by the
generator.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

TYPE_KINDS = {
    "class_declaration": "class",
    "interface_declaration": "interface",
    "enum_declaration": "enum",
    "record_declaration": "record",
    "annotation_type_declaration": "@interface",
}
MEMBER_KINDS = {
    "method_declaration": "method",
    "constructor_declaration": "constructor",
    "compact_constructor_declaration": "constructor",
    "field_declaration": "field",
    "constant_declaration": "field",
    "enum_constant": "enum_constant",
    "annotation_type_element_declaration": "method",
}
# The node that ends a declaration's signature: what follows is its body.
BODY_TYPES = {
    "block",
    "class_body",
    "constructor_body",
    "enum_body",
    "interface_body",
    "annotation_type_body",
}
COMMENT_TYPES = ("line_comment", "block_comment")
LITERAL_TYPES = ("string_literal", "character_literal")


@dataclass
class JavaDeclaration:
    """A type or member declaration and the Javadoc comment before it."""

    kind: str
    """``class``, ``interface``, ``enum``, ``record``, ``@interface``,
    ``method``, ``constructor``, ``field`` or ``enum_constant``."""
    name: str
    signature: str
    """The declaration up to its body, on one line, with annotations and
    without comments. A constant field (``static final``, or in an interface)
    keeps a literal initializer, as in ``int MAX = 512``; other fields end
    before theirs. An enum constant starts at its name, as in ``ACE(4)``: its
    annotations are in ``annotations``. Implicit modifiers of interface
    members that are fields or types are shown."""
    comment: str
    """The ``/** ... */`` comment before the declaration, or ``""``."""
    line: int
    """The line of the declaration's name."""
    modifiers: frozenset[str]
    """Modifier keywords, such as ``public`` or ``abstract``."""
    annotations: frozenset[str]
    """The simple names of the declaration's annotations, such as
    ``Override``."""
    visible: bool
    """Whether the declaration is public, protected or implicitly public. An
    enclosing type that is not visible hides it all the same."""
    supertypes: list[str] = field(default_factory=list)
    """For a type, the simple names of the types it extends and implements."""
    parameter_types: tuple[str, ...] = ()
    """For a method or constructor, the types of its parameters."""
    members: list[JavaDeclaration] = field(default_factory=list)
    """For a type, its members and nested types, in source order."""

    @property
    def is_type(self) -> bool:
        return self.kind in TYPE_KINDS.values()


@dataclass
class JavaSourceFile:
    package: str
    types: list[JavaDeclaration]
    """The top-level types, in source order."""


def check_tree_sitter() -> None:
    """Exits with instructions if tree-sitter is not installed."""
    _parser()


def parse_java_file(path: Path) -> JavaSourceFile:
    return parse_java_source(path.read_bytes(), str(path))


def parse_java_source(source: bytes, name: str = "<source>") -> JavaSourceFile:
    """Parses ``source``, which error messages call ``name``."""
    tree = _parser().parse(source)
    root = tree.root_node
    if root.has_error:
        error = _first_error(root)
        raise ValueError(
            f"{name}:{error.start_point[0] + 1}: cannot parse the Java source"
        )
    package = ""
    types = []
    for child in root.named_children:
        if child.type == "package_declaration":
            package = _text(child.named_children[-1])
        elif child.type in TYPE_KINDS:
            types.append(_type(child, source, enclosing_kind=None))
    return JavaSourceFile(package=package, types=types)


@cache
def _parser():
    try:
        import tree_sitter
        import tree_sitter_java
    except ImportError as error:
        raise SystemExit(
            "Generating the Java API pages needs the tree_sitter and "
            "tree-sitter-java packages, which the cuVS conda environment "
            "now includes. Update it, for example: conda env update "
            "--name cuvs --file "
            "conda/environments/all_cuda-<version>_arch-$(uname -m).yaml"
        ) from error
    return tree_sitter.Parser(
        tree_sitter.Language(tree_sitter_java.language())
    )


def _type(node, source: bytes, enclosing_kind: str | None):
    kind = TYPE_KINDS[node.type]
    decl = _declaration(node, kind, source, enclosing_kind)
    if enclosing_kind in ("interface", "@interface"):
        # A type nested in an interface is implicitly public and static.
        decl.signature = _with_modifiers(
            node, source, decl.modifiers | {"public", "static"}
        )
    decl.supertypes = _supertypes(node)
    body = node.child_by_field_name("body")
    if body is None:
        return decl
    children = list(body.named_children)
    # An enum's fields, constructors and methods follow its constants.
    for child in body.named_children:
        if child.type == "enum_body_declarations":
            children.extend(child.named_children)
    for child in children:
        if child.type in TYPE_KINDS:
            decl.members.append(_type(child, source, kind))
        elif MEMBER_KINDS.get(child.type) == "field":
            decl.members.extend(_fields(child, source, kind))
        elif child.type in MEMBER_KINDS:
            member = _declaration(
                child, MEMBER_KINDS[child.type], source, kind
            )
            if child.type == "compact_constructor_declaration":
                # A compact constructor is the canonical one: it takes the
                # record's components.
                components = node.child_by_field_name("parameters")
                member.signature += _one_line(
                    source,
                    components,
                    components.start_byte,
                    components.end_byte,
                )
                member.parameter_types = _parameter_types(node)
            decl.members.append(member)
    return decl


def _declaration(node, kind, source, enclosing_kind, name_node=None):
    modifiers = _modifiers(node)
    comment = _doc_comment(node)
    if name_node is None:
        name_node = node.child_by_field_name("name")
    return JavaDeclaration(
        kind=kind,
        name=_text(name_node),
        # An enum constant's annotations are reported apart: its signature,
        # such as ACE(4), names the constant and its arguments.
        signature=_signature(
            node,
            source,
            start=name_node.start_byte if kind == "enum_constant" else None,
        ),
        comment=_text(comment) if comment is not None else "",
        line=name_node.start_point[0] + 1,
        modifiers=modifiers,
        annotations=_annotations(node),
        visible=_is_visible(kind, modifiers, enclosing_kind),
        parameter_types=_parameter_types(node),
    )


def _fields(node, source: bytes, enclosing_kind: str) -> list[JavaDeclaration]:
    """Returns a declaration for each name a field declaration declares.

    ``int MIN = 1, MAX = 2;`` declares two fields, which share the type,
    modifiers and Javadoc comment.
    """
    type_node = node.child_by_field_name("type")
    head = [
        _one_line(source, node, node.start_byte, type_node.start_byte),
        _one_line(source, node, type_node.start_byte, type_node.end_byte),
    ]
    modifiers = _modifiers(node)
    if enclosing_kind in ("interface", "@interface"):
        # Interface fields are implicitly static and final: show it, as
        # javadoc does, so that they do not read like instance fields.
        head[0] = " ".join(
            _modifier_prefix(node, source, modifiers | {"static", "final"})
        )
    fields = []
    for declarator in node.children_by_field_name("declarator"):
        decl = _declaration(
            node,
            "field",
            source,
            enclosing_kind,
            declarator.child_by_field_name("name"),
        )
        value = declarator.child_by_field_name("value")
        name_end = (
            value.start_byte if value is not None else declarator.end_byte
        )
        name = _one_line(source, node, declarator.start_byte, name_end)
        signature = " ".join(
            part for part in [*head, name.removesuffix("=").rstrip()] if part
        )
        is_constant = (
            enclosing_kind in ("interface", "@interface")
            or {
                "static",
                "final",
            }
            <= modifiers
        )
        if (
            is_constant
            and value is not None
            and _is_literal(value)
            and not _text(value).startswith('"""')
        ):
            # A constant's value is part of its documentation; any other
            # initializer, and a text block, which spans lines, is left out.
            signature += " = " + _one_line(
                source, node, value.start_byte, value.end_byte
            )
        decl.signature = signature
        fields.append(decl)
    return fields


def _is_visible(
    kind: str, modifiers: frozenset[str], enclosing_kind: str | None
) -> bool:
    if kind == "enum_constant":
        return True
    if enclosing_kind in ("interface", "@interface"):
        # Interface members are implicitly public; only private methods are not.
        return "private" not in modifiers
    if enclosing_kind is None:
        return "public" in modifiers
    return bool(modifiers & {"public", "protected"})


# The order the Java Language Specification recommends for modifiers.
MODIFIER_ORDER = (
    "public",
    "protected",
    "private",
    "abstract",
    "static",
    "final",
    "sealed",
    "non-sealed",
    "strictfp",
)


def _with_modifiers(node, source: bytes, modifiers: frozenset[str]) -> str:
    """Returns a type's signature with ``modifiers`` in place of its own."""
    rest = next(
        (c.end_byte for c in node.children if c.type == "modifiers"),
        node.start_byte,
    )
    return " ".join(
        [
            *_modifier_prefix(node, source, modifiers),
            _signature(node, source, start=rest),
        ]
    )


def _modifier_prefix(
    node, source: bytes, modifiers: frozenset[str]
) -> list[str]:
    """Returns ``node``'s annotations, then ``modifiers`` in the usual order."""
    annotations = []
    for child in node.children:
        if child.type == "modifiers":
            annotations = [
                _one_line(source, token, token.start_byte, token.end_byte)
                for token in child.children
                if token.type in ("marker_annotation", "annotation")
            ]
    ordered = sorted(
        modifiers,
        key=lambda m: MODIFIER_ORDER.index(m) if m in MODIFIER_ORDER else 99,
    )
    return [*annotations, *ordered]


def _annotations(node) -> frozenset[str]:
    for child in node.children:
        if child.type == "modifiers":
            return frozenset(
                _text(token.child_by_field_name("name")).rsplit(".", 1)[-1]
                for token in child.children
                if token.type in ("marker_annotation", "annotation")
            )
    return frozenset()


def _modifiers(node) -> frozenset[str]:
    for child in node.children:
        if child.type == "modifiers":
            return frozenset(
                _text(token)
                for token in child.children
                if token.type
                not in ("marker_annotation", "annotation", *COMMENT_TYPES)
            )
    return frozenset()


def _doc_comment(node):
    """Returns the Javadoc comment that documents ``node``, if any.

    Other comments and the comma between enum constants may come in between.
    """
    previous = node.prev_sibling
    while previous is not None and (
        previous.type in ("line_comment", ",")
        or (
            previous.type == "block_comment"
            and not previous.text.startswith(b"/**")
        )
    ):
        previous = previous.prev_sibling
    if (
        previous is not None
        and previous.type == "block_comment"
        and previous.text.startswith(b"/**")
    ):
        return previous
    return None


def _signature(node, source: bytes, start: int | None = None) -> str:
    """Returns ``node``'s source up to its body, on one line.

    It starts at ``start``, or else at the start of ``node``.
    """
    end = node.end_byte
    for child in node.children:
        if child.type in BODY_TYPES or child.type == ";":
            end = child.start_byte
            break
    return _one_line(
        source, node, node.start_byte if start is None else start, end
    )


def _one_line(source: bytes, node, start: int, end: int) -> str:
    """Returns the source from ``start`` to ``end`` on one line.

    ``node`` contains that range. Comments are left out, and whitespace is
    collapsed everywhere but inside string and character literals.
    """
    parts = []
    literals = []
    position = start
    for child in _comments_and_literals(node, start, end):
        parts.append(source[position : child.start_byte].decode("utf-8"))
        if child.type in COMMENT_TYPES:
            parts.append(" ")
        else:
            # A placeholder without spaces or parentheses, restored below.
            parts.append(f"\0{len(literals)}\0")
            literals.append(_text(child))
        position = child.end_byte
    parts.append(source[position:end].decode("utf-8"))
    text = " ".join("".join(parts).split())
    # A line break or a comment just inside parentheses leaves a space there.
    text = text.replace("( ", "(").replace(" )", ")").replace(" ,", ",")
    for index, literal in enumerate(literals):
        if literal.startswith('"""'):
            # A text block spans lines, which a signature does not.
            literal = '"""…"""'
        text = text.replace(f"\0{index}\0", literal)
    return text


def _is_literal(node) -> bool:
    if node.type == "unary_expression":
        operand = node.child_by_field_name("operand")
        return operand is not None and _is_literal(operand)
    return node.type.endswith("_literal") or node.type in ("true", "false")


def _comments_and_literals(node, start: int, end: int) -> list:
    """Returns the comments and string and character literals in a range."""
    found = []
    stack = list(node.children)
    while stack:
        child = stack.pop()
        if child.end_byte <= start or child.start_byte >= end:
            continue
        if child.type in (*COMMENT_TYPES, *LITERAL_TYPES):
            found.append(child)
        else:
            stack.extend(child.children)
    return sorted(found, key=lambda child: child.start_byte)


def _supertypes(node) -> list[str]:
    names = []
    for field_name in ("superclass", "interfaces"):
        clause = node.child_by_field_name(field_name)
        if clause is not None:
            names.extend(_simple_type_names(clause))
    # An interface's supertypes are not in a field.
    for child in node.named_children:
        if child.type == "extends_interfaces":
            names.extend(_simple_type_names(child))
    return names


def _simple_type_names(clause) -> list[str]:
    """Returns the simple names of the types a supertype clause lists.

    Type arguments are left out.
    """
    names = []
    stack = list(reversed(clause.named_children))
    while stack:
        child = stack.pop()
        if child.type == "type_identifier":
            names.append(_text(child))
        elif child.type == "scoped_type_identifier":
            names.append(_text(child.named_children[-1]))
        elif child.type == "generic_type":
            stack.append(child.named_children[0])
        else:
            stack.extend(reversed(child.named_children))
    return names


def _parameter_types(node) -> tuple[str, ...]:
    parameters = node.child_by_field_name("parameters")
    if parameters is None or parameters.type != "formal_parameters":
        return ()
    types = []
    for parameter in parameters.named_children:
        if parameter.type == "formal_parameter":
            types.append(
                _type_text(parameter.child_by_field_name("type"))
                + "[]" * _dimensions(parameter)
            )
        elif parameter.type == "spread_parameter":
            type_node = next(
                child
                for child in parameter.named_children
                if child.type not in ("modifiers", "variable_declarator")
                and child.type not in COMMENT_TYPES
            )
            types.append(_type_text(type_node) + "...")
    return tuple(types)


def _dimensions(parameter) -> int:
    """Counts the ``[]`` after a parameter's name, as in ``int values[]``."""
    dimensions = parameter.child_by_field_name("dimensions")
    return _text(dimensions).count("[") if dimensions is not None else 0


def _type_text(node) -> str:
    """Returns a type without annotations, comments or whitespace."""
    parts = []
    stack = [node]
    while stack:
        current = stack.pop()
        if current.type in ("marker_annotation", "annotation", *COMMENT_TYPES):
            continue
        if current.child_count == 0:
            parts.append(_text(current))
        else:
            stack.extend(reversed(current.children))
    return "".join(parts)


def _first_error(node):
    stack = [node]
    while stack:
        current = stack.pop()
        if current.is_error or current.is_missing:
            return current
        stack.extend(reversed(current.children))
    return node


def _text(node) -> str:
    return node.text.decode("utf-8")
