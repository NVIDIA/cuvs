# =============================================================================
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# =============================================================================
"""Expand JIT-LTO kernel matrices, batch distinct-symbol fragments, and emit CMake rules."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from compute_matrix_product import iterate_matrix_product  # noqa: E402

PLACEHOLDER_RE = re.compile(r"@([A-Za-z0-9_]+)@")
INCLUDE_RE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', re.MULTILINE)
DEFINE_RE = re.compile(r"^\s*#\s*define\s+([A-Za-z_][A-Za-z0-9_]*)\b")
LOCAL_DECL_RE = re.compile(
    r"^\s*(?:using\s+([A-Za-z_][A-Za-z0-9_]*)\s*=|constexpr\s+[^=;]+\s+([A-Za-z_][A-Za-z0-9_]*)\s*=)",
    re.MULTILINE,
)


@dataclass
class _PendingUnit:
    cu_path: Path
    fatbin_path: Path
    cu_text: str
    template_path: Path
    extra_opts: list[str]
    local_deps: list[Path]
    tags: list[tuple[str, list[str]]]
    subsystem: str | None
    family_key: str


def _substitute(template: str, variables: Mapping[str, Any]) -> str:
    def repl(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in variables:
            raise KeyError(f"Unknown template variable @{key}@")
        val = variables[key]
        if isinstance(val, bool):
            return "true" if val else "false"
        return str(val)

    return PLACEHOLDER_RE.sub(repl, template)


def _write_if_changed(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        try:
            if path.read_text(encoding="utf-8") == text:
                return
        except OSError:
            pass
    path.write_text(text, encoding="utf-8")


def _cmake_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')


def _collect_local_headers(
    source_text: str,
    source_dir: Path,
    scan_dirs: list[Path],
    header_cache: dict[Path, list[Path]],
) -> list[Path]:
    visited: set[Path] = set()
    stack: list[tuple[str, Path]] = [(source_text, source_dir)]

    while stack:
        text, cur_dir = stack.pop()
        for inc in INCLUDE_RE.findall(text):
            resolved: Path | None = None
            cand = cur_dir / inc
            if cand.is_file():
                resolved = cand.resolve()
            else:
                for root in scan_dirs:
                    cand = root / inc
                    if cand.is_file():
                        resolved = cand.resolve()
                        break
            if resolved is None or resolved in visited:
                continue
            visited.add(resolved)
            if resolved not in header_cache:
                try:
                    hdr_text = resolved.read_text(
                        encoding="utf-8", errors="ignore"
                    )
                except OSError:
                    hdr_text = ""
                header_cache[resolved] = _collect_local_headers(
                    hdr_text, resolved.parent, scan_dirs, header_cache
                )
            visited.update(header_cache[resolved])

    return sorted(visited)


def _split_preamble_and_body(
    rendered: str, template_path: str
) -> tuple[list[str], str]:
    m = re.search(r"^namespace\s*(?:\{|cuvs::)", rendered, re.MULTILINE)
    if m is None:
        raise ValueError(
            f"Batched kernel template {template_path} must contain a top-level namespace block"
        )
    preamble = rendered[: m.start()].splitlines()
    body = rendered[m.start() :].rstrip()
    return preamble, body


def _scope_entry_locals(body: str, entry_idx: int, prefix: str = "__b") -> str:
    """Suffix file-scope using/constexpr alias names so multiple entries coexist in one TU."""
    names: list[str] = []
    for m in LOCAL_DECL_RE.finditer(body):
        name = m.group(1) or m.group(2)
        if name and name not in names:
            names.append(name)
    if not names:
        return body
    # Replace longest names first, skipping qualified members (::name, .name, ->name).
    for name in sorted(names, key=len, reverse=True):
        body = re.sub(
            rf"(?<!::)(?<!\.)(?<!->)\b{re.escape(name)}\b",
            f"{name}{prefix}{entry_idx}",
            body,
        )
    return body


def _merge_batched_cu(rendered_entries: list[str], template_path: str) -> str:
    if len(rendered_entries) == 1:
        return rendered_entries[0]

    header_lines: list[str] = []
    seen_header_lines: set[str] = set()
    bodies: list[str] = []

    for idx, entry in enumerate(rendered_entries):
        preamble, body = _split_preamble_and_body(entry, template_path)
        if idx == 0:
            header_lines = list(preamble)
            seen_header_lines = {ln.strip() for ln in preamble if ln.strip()}
        else:
            # Append any extra #include lines (e.g. per-metric distance_ops headers) while keeping
            # macro guards identical.
            for ln in preamble:
                stripped = ln.strip()
                if not stripped:
                    continue
                if stripped.startswith("#include"):
                    if stripped not in seen_header_lines:
                        header_lines.append(ln)
                        seen_header_lines.add(stripped)
                elif (
                    stripped not in seen_header_lines
                    and not stripped.startswith(("/*", "*", "//"))
                ):
                    raise ValueError(
                        f"Conflicting preamble line {ln!r} when batching {template_path}"
                    )
        bodies.append(_scope_entry_locals(body, idx))

    return (
        "\n".join(header_lines).rstrip() + "\n\n" + "\n\n".join(bodies) + "\n"
    )


def _classify_subsystem(out_dir: Path) -> str | None:
    """Return disjoint nvJitLink subsystem name, or None for shared/heavy-header families."""
    p = out_dir.as_posix()
    if "/cagra/filter" in p or "/common/filter" in p:
        return None
    for name in (
        "cagra",
        "ivf_pq",
        "ivf_flat",
        "ivf_sq",
        "ivf_rabitq",
        "distance",
    ):
        if f"/{name}/" in p or p.endswith(f"/{name}"):
            return name
    return None


def _merge_zipped_units(units: list[_PendingUnit]) -> str:
    sections: list[str] = []
    for z_idx, unit in enumerate(units):
        preamble, body = _split_preamble_and_body(
            unit.cu_text, str(unit.template_path)
        )
        scoped_body = _scope_entry_locals(body, z_idx, prefix="__z")
        defined_macros: list[str] = []
        for ln in preamble:
            m = DEFINE_RE.match(ln)
            if m and m.group(1) not in defined_macros:
                defined_macros.append(m.group(1))
        undef_lines = [f"#undef {macro}" for macro in defined_macros]
        part = "\n".join(preamble).rstrip() + "\n\n" + scoped_body
        if undef_lines:
            part += "\n\n" + "\n".join(undef_lines)
        sections.append(part)
    return "\n\n".join(sections) + "\n"


def _zip_disjoint_subsystems(
    pending: list[_PendingUnit],
    output_dir: Path,
) -> list[
    tuple[Path, Path, list[str], list[Path], list[tuple[str, list[str]]]]
]:
    """Zip units from mutually disjoint nvJitLink subsystems so each slot has at most one family per subsystem.

    Within any single nvJitLink program (which belongs to one subsystem S), at most one bundle is
    loaded per slot (at most one variant of one family of S). Across distinct slots, every other
    subsystem S' contributes distinct families whose symbols are already pairwise disjoint, so
    nvJitLink never sees duplicate definitions and dead-strips unused symbols from other subsystems.
    """
    # Partition by extra_opts first so families with special flags (e.g. --maxrregcount=64)
    # do not occupy slots in the default-options pool and never alter other subsystems flags.
    by_opts_sub: dict[
        tuple[str, ...], dict[str, dict[str, list[_PendingUnit]]]
    ] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    passthrough: list[_PendingUnit] = []

    for u in pending:
        # Never zip __global__ entry kernels across subsystems: nvJitLink emits PTX for every
        # __global__ in a loaded fatbin, so a foreign entry kernel with extern __device__ calls
        # would fail ptxas with unresolved symbols. Pure __device__ fragments are dead-stripped.
        if u.subsystem is None or "__global__" in u.cu_text:
            passthrough.append(u)
        else:
            by_opts_sub[tuple(u.extra_opts)][u.subsystem][u.family_key].append(
                u
            )

    final_units: list[
        tuple[Path, Path, list[str], list[Path], list[tuple[str, list[str]]]]
    ] = []
    zip_dir = output_dir / "zipped"

    for opt_i, opts_key in enumerate(sorted(by_opts_sub.keys())):
        sub_families = by_opts_sub[opts_key]
        slots: dict[int, list[list[_PendingUnit]]] = defaultdict(list)
        for sub in sorted(sub_families.keys()):
            fams = sorted(
                sub_families[sub].items(),
                key=lambda kv: (-len(kv[1]), kv[0]),
            )
            for slot_idx, (_, fam_units) in enumerate(fams):
                slots[slot_idx].append(fam_units)

        for slot_idx in sorted(slots.keys()):
            fam_lists = slots[slot_idx]
            max_len = max(len(fl) for fl in fam_lists)
            for item_idx in range(max_len):
                group = [
                    fl[item_idx] for fl in fam_lists if item_idx < len(fl)
                ]
                if len(group) == 1:
                    u = group[0]
                    _write_if_changed(u.cu_path, u.cu_text)
                    final_units.append(
                        (
                            u.cu_path,
                            u.fatbin_path,
                            u.extra_opts,
                            u.local_deps,
                            u.tags,
                        )
                    )
                else:
                    suffix = f"_o{opt_i}" if opt_i > 0 else ""
                    stem = f"jit_lto_zip_s{slot_idx}_{item_idx}{suffix}"
                    cu_path = zip_dir / f"{stem}.cu"
                    fatbin_path = zip_dir / f"{stem}.fatbin"
                    cu_text = _merge_zipped_units(group)
                    _write_if_changed(cu_path, cu_text)
                    deps = sorted({d for u in group for d in u.local_deps})
                    tags = [t for u in group for t in u.tags]
                    final_units.append(
                        (cu_path, fatbin_path, list(opts_key), deps, tags)
                    )

    for u in passthrough:
        _write_if_changed(u.cu_path, u.cu_text)
        final_units.append(
            (u.cu_path, u.fatbin_path, u.extra_opts, u.local_deps, u.tags)
        )

    return final_units


def _group_entries(
    entries: Sequence[Mapping[str, Any]],
    symbol_keys: list[str],
    group_by: list[str],
    max_batch_size: int | None,
) -> list[list[Mapping[str, Any]]]:
    if not symbol_keys:
        return [[e] for e in entries]

    buckets: dict[tuple[object, ...], list[Mapping[str, Any]]] = defaultdict(
        list
    )
    bucket_order: list[tuple[object, ...]] = []
    for e in entries:
        gkey = tuple(e[k] for k in group_by) if group_by else ()
        if gkey not in buckets:
            bucket_order.append(gkey)
        buckets[gkey].append(e)

    batches: list[list[Mapping[str, Any]]] = []
    for gkey in bucket_order:
        # Greedy bin-pack within each bucket so no two entries in a batch share a symbol key.
        bucket_bins: list[
            tuple[set[tuple[object, ...]], list[Mapping[str, Any]]]
        ] = []
        for e in buckets[gkey]:
            skey = tuple(e[k] for k in symbol_keys)
            placed = False
            for used_syms, items in bucket_bins:
                if skey not in used_syms and (
                    max_batch_size is None or len(items) < max_batch_size
                ):
                    used_syms.add(skey)
                    items.append(e)
                    placed = True
                    break
            if not placed:
                bucket_bins.append(({skey}, [e]))
        for _, items in bucket_bins:
            batches.append(items)

    return batches


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--specs-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest-out", type=Path, required=True)
    parser.add_argument("--embed-script", type=Path, required=True)
    parser.add_argument("--batch-reg-size", type=int, default=64)
    parser.add_argument(
        "--include-scan-dir", type=Path, action="append", default=[]
    )
    args = parser.parse_args()

    specs = json.loads(args.specs_json.read_text(encoding="utf-8"))
    scan_dirs = [d.resolve() for d in args.include_scan_dir]
    header_cache: dict[Path, list[Path]] = {}

    pending_units: list[_PendingUnit] = []

    for spec in specs:
        matrix_path = Path(spec["matrix_json_file"])
        template_path = Path(spec["kernel_input_file"])
        out_dir = Path(spec["output_directory"])
        name_format: str = spec["name_format"]
        tag_format: str = spec["fragment_tag_format"]
        tag_headers: list[str] = list(
            spec.get("fragment_tag_header_files", [])
        )
        extra_opts: list[str] = list(spec.get("extra_compile_options", []))
        symbol_keys: list[str] = list(spec.get("batch_symbol_keys", []))
        group_by: list[str] = list(spec.get("batch_group_by", []))
        max_batch_size: int | None = spec.get("batch_max_size")

        matrix_data = json.loads(matrix_path.read_text(encoding="utf-8"))
        entries = list(iterate_matrix_product(matrix=matrix_data))
        template_text = template_path.read_text(encoding="utf-8")

        batches = _group_entries(
            entries, symbol_keys, group_by, max_batch_size
        )
        is_batched = bool(symbol_keys)
        subsystem = _classify_subsystem(out_dir)

        for batch_idx, batch in enumerate(batches):
            rendered_list = [_substitute(template_text, e) for e in batch]
            if is_batched and len(batch) > 1:
                base_stem = template_path.name
                if base_stem.endswith(".cu.in"):
                    base_stem = base_stem[: -len(".cu.in")]
                else:
                    base_stem = template_path.stem
                stem = f"{base_stem}_batch_{batch_idx}"
                cu_text = _merge_batched_cu(rendered_list, str(template_path))
            else:
                stem = f"{_substitute(name_format, batch[0])}_kernel"
                cu_text = rendered_list[0]

            cu_path = out_dir / f"{stem}.cu"
            fatbin_path = out_dir / f"{stem}.fatbin"

            local_deps = _collect_local_headers(
                cu_text, template_path.parent, scan_dirs, header_cache
            )
            tags = [(_substitute(tag_format, e), tag_headers) for e in batch]
            pending_units.append(
                _PendingUnit(
                    cu_path=cu_path,
                    fatbin_path=fatbin_path,
                    cu_text=cu_text,
                    template_path=template_path,
                    extra_opts=extra_opts,
                    local_deps=local_deps,
                    tags=tags,
                    subsystem=subsystem,
                    family_key=template_path.name,
                )
            )

    fatbin_units = _zip_disjoint_subsystems(pending_units, args.output_dir)

    manifest_lines: list[str] = [
        "# Auto-generated JIT-LTO fatbin custom commands and batched registration rules.\n"
    ]

    # Emit direct nvcc --fatbin custom commands (no -MD/-MT/-MF, honoring launcher).
    for cu_path, fatbin_path, extra_opts, local_deps, _ in fatbin_units:
        extra_str = " ".join(f'"{_cmake_escape(o)}"' for o in extra_opts)
        deps_str = " ".join(
            f'"{_cmake_escape(str(d))}"' for d in [cu_path, *local_deps]
        )
        manifest_lines.append(
            "add_custom_command(\n"
            f'  OUTPUT "{_cmake_escape(str(fatbin_path))}"\n'
            "  COMMAND\n"
            "    ${_cuvs_jit_nvcc_prefix}\n"
            '    "${_cuvs_jit_nvcc_defines}"\n'
            '    "${_cuvs_jit_nvcc_includes}"\n'
            "    ${_cuvs_jit_nvcc_sys_includes}\n"
            "    ${_cuvs_jit_nvcc_base_flags}\n"
            + (f"    {extra_str}\n" if extra_str else "")
            + f'    -x cu -rdc=true -fatbin "{_cmake_escape(str(cu_path))}" -o "{_cmake_escape(str(fatbin_path))}"\n'
            f"  DEPENDS {deps_str}\n"
            f'  COMMENT "Building CUDA JIT-LTO fatbin {fatbin_path.name}"\n'
            "  COMMAND_EXPAND_LISTS\n"
            "  VERBATIM\n"
            ")\n"
        )

    # Group fatbin units into registration batches (never splitting a grouped fatbin).
    reg_dir = args.output_dir / "batched_reg"
    reg_dir.mkdir(parents=True, exist_ok=True)
    reg_batch_size = max(1, args.batch_reg_size)

    gen_sources: list[str] = []
    for reg_idx in range(0, len(fatbin_units), reg_batch_size):
        chunk = fatbin_units[reg_idx : reg_idx + reg_batch_size]
        batch_num = reg_idx // reg_batch_size

        list_file = reg_dir / f"jit_lto_reg_batch_{batch_num}.list"
        asm_file = reg_dir / f"jit_lto_reg_batch_{batch_num}.s"
        hpp_file = reg_dir / f"jit_lto_reg_batch_{batch_num}_sizes.hpp"
        cpp_file = reg_dir / f"jit_lto_reg_batch_{batch_num}.cpp"

        list_lines: list[str] = []
        chunk_fatbins: list[Path] = []
        sys_includes: set[str] = set()
        body_lines: list[str] = []

        for unit_i, (_, fatbin_path, _, _, tags) in enumerate(chunk):
            sym = f"_cuvs_jit_fb_{batch_num}_{unit_i}"
            list_lines.append(f"{sym};{fatbin_path}")
            chunk_fatbins.append(fatbin_path)
            for tag, hdrs in tags:
                for h in hdrs:
                    if h.startswith(("<", '"')):
                        sys_includes.add(f"#include {h}")
                    else:
                        sys_includes.add(f'#include "{h}"')
                body_lines.append(
                    "template <>\n"
                    f"const uint8_t* const rtcx::static_fatbin_fragment_entry<{tag}>::data = {sym};\n"
                    "template <>\n"
                    f"const size_t rtcx::static_fatbin_fragment_entry<{tag}>::length = {sym}_len;\n"
                )

        _write_if_changed(list_file, "\n".join(list_lines) + "\n")

        cpp_text = (
            "/*\n"
            " * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n"
            " * SPDX-License-Identifier: Apache-2.0\n"
            " */\n\n"
            f'#include "{hpp_file.name}"\n'
            "#include <rtcx/fragment_entry.hpp>\n"
            + "\n".join(sorted(sys_includes))
            + "\n\n"
            + "\n".join(body_lines)
        )
        _write_if_changed(cpp_file, cpp_text)

        fb_deps = " ".join(
            f'"{_cmake_escape(str(p))}"'
            for p in [list_file, args.embed_script, *chunk_fatbins]
        )
        fb_only_deps = ";".join(_cmake_escape(str(p)) for p in chunk_fatbins)
        manifest_lines.append(
            "add_custom_command(\n"
            f'  OUTPUT "{_cmake_escape(str(asm_file))}" "{_cmake_escape(str(hpp_file))}"\n'
            '  COMMAND "${CMAKE_COMMAND}"\n'
            f'    "-DBATCH_LIST_FILE={_cmake_escape(str(list_file))}"\n'
            f'    "-DOUT_ASM={_cmake_escape(str(asm_file))}"\n'
            f'    "-DOUT_HPP={_cmake_escape(str(hpp_file))}"\n'
            f'    -P "{_cmake_escape(str(args.embed_script))}"\n'
            f"  DEPENDS {fb_deps}\n"
            f'  COMMENT "Generating JIT-LTO fatbin embed batch {batch_num}"\n'
            "  VERBATIM\n"
            ")\n"
            f'set_source_files_properties("{_cmake_escape(str(asm_file))}" "{_cmake_escape(str(hpp_file))}" PROPERTIES GENERATED TRUE)\n'
            f'set_source_files_properties("{_cmake_escape(str(asm_file))}" PROPERTIES OBJECT_DEPENDS "{fb_only_deps}")\n'
            f'set_source_files_properties("{_cmake_escape(str(cpp_file))}" PROPERTIES OBJECT_DEPENDS "{_cmake_escape(str(hpp_file))}")\n'
        )
        gen_sources.extend([str(hpp_file), str(asm_file), str(cpp_file)])

    srcs_str = "\n  ".join(f'"{_cmake_escape(s)}"' for s in gen_sources)
    manifest_lines.append(
        f"set(_cuvs_jit_lto_generated_sources\n  {srcs_str}\n)\n"
    )
    _write_if_changed(args.manifest_out, "".join(manifest_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
