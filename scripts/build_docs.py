#!/usr/bin/env python3
"""SynOP Developer Docs Site & AI-Readable Document Generator (Zero-Drift, Zero-Dep).

Generates BOTH:
1. Interactive Developer Docs Website (`docs/site/` — GitHub Pages & local-ready):
   - Landing page with 6-language tabs & live source-extracted metrics
   - All 8 developer guides (`docs/guides/*.md` -> HTML with TOC, prev/next, Mermaid, copy buttons)
   - Interactive API / FFI / POD / Core Op / RL / Hub Rewrite Explorer (`api-explorer.html`)
   - Architecture & UML Specifications browser (`architecture.html`)
   - AI Agent Integration Hub (`ai-docs.html`)
   - Instant Ctrl/Cmd+K search modal backed by `search-index.json`
2. AI-Readable & Offline Document Files:
   - `llms.txt` & `llms-full.txt` (repo root + `docs/site/`, llmstxt.org standard)
   - `docs/dist/synop-api-catalog.json` (+ `docs/site/`, live-extracted from Cargo/C99/Rust sources)
   - `docs/dist/synop-rag-chunks.jsonl` (+ `docs/site/`, section-level RAG chunks)
   - `docs/dist/SynOP-Handbook.html` (single self-contained offline & PDF-printable handbook)

Uses Python 3 standard library only (zero external packages required).
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import pathlib
import re
import shutil
import sys
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "docs"
GUIDES_DIR = DOCS_DIR / "guides"
ARCH_DIR = DOCS_DIR / "architecture"
SITE_DIR = DOCS_DIR / "site"
DIST_DIR = DOCS_DIR / "dist"

SITE_BASE_URL = "https://synop-rs.github.io/SynOP"
REPO_URL = "https://github.com/synop-rs/SynOP"

GUIDE_META = [
    ("01-getting-started", "01. Getting Started & Build Matrix", "Toolchains, quickstarts, build & test commands across 6 languages"),
    ("02-safety-and-numeric-integrity", "02. Safety & Numeric Integrity", "Compile-time NULL/NaN/Inf elimination, TypedTensor<S>, VerifiedGrads"),
    ("03-core-stack-compute-nn-domains", "03. Core Stack: HAL, Compute & Domains", "13-row OS PAL, FlashAttn 1-4, Quant, FSDP2, Autograd, NN, SNN, GNN, Vision, Audio, 3D"),
    ("04-models-and-serving", "04. Models & High-Throughput Serving", "31+ model families, tokenizers, Paged KV, Prefix Radix Cache, Multi-LoRA, Speculative Decoding"),
    ("05-universal-rl-and-post-training", "05. Universal RL & Post-Training", "20 live callback-bridged RL/distillation trainers across LLM, Diffusion, Video, Audio-LM & Control"),
    ("06-deep-diagnostics-suite", "06. Deep Diagnostics Suite", "JacobianLens SVD/Hutchinson, 4-mode GradientChecker, NormChecker, SVG-HTML DiagnosticsSuite"),
    ("07-synop-central-hub-transpiler", "07. SynOP Central Hub Transpiler", "Hub-and-Spoke N->SynOP->N transpiler, 11 HF families, WeightTranslator & Hybrid AST SourceRewriter"),
    ("08-polyglot-interop-and-engines", "08. Polyglot Interop & Engines", "C99/C++20, Unreal Engine 5.3+, C#/Unity IL2CPP UPM, Java 23 Panama FFM, KMP, Android AAR & iOS"),
]


# ============================================================================
# 1. Zero-Drift Live Source Introspection
# ============================================================================

def extract_workspace_crates() -> list[dict[str, Any]]:
    root_toml = (REPO_ROOT / "Cargo.toml").read_text(encoding="utf-8")
    m_members = re.search(r"members\s*=\s*\[(.*?)\]", root_toml, re.S)
    member_paths = re.findall(r'"([^"]+)"', m_members.group(1)) if m_members else []

    crates: list[dict[str, Any]] = []
    for rel in member_paths:
        c_dir = REPO_ROOT if rel == "." else REPO_ROOT / rel
        toml_path = c_dir / "Cargo.toml"
        if not toml_path.exists():
            continue
        txt = toml_path.read_text(encoding="utf-8")
        name_m = re.search(r'(?m)^name\s*=\s*"([^"]+)"', txt)
        desc_m = re.search(r'(?m)^description\s*=\s*"([^"]+)"', txt)
        deps = sorted(set(re.findall(r'(?m)^(synop(?:-[a-z0-9]+)?)\s*=', txt)))
        # Detect #![forbid(unsafe_code)] in src/lib.rs
        lib_rs = c_dir / "src" / "lib.rs"
        forbids_unsafe = bool(lib_rs.exists() and "#![forbid(unsafe_code)]" in lib_rs.read_text(encoding="utf-8"))
        crates.append(
            {
                "name": name_m.group(1) if name_m else rel,
                "path": rel,
                "description": desc_m.group(1) if desc_m else "",
                "internal_deps": deps,
                "forbids_unsafe": forbids_unsafe,
            }
        )
    return crates


def extract_core_ops() -> list[dict[str, Any]]:
    py_schema = REPO_ROOT / "generated" / "python" / "synop_opschema.py"
    if not py_schema.exists():
        return []
    txt = py_schema.read_text(encoding="utf-8")
    ops: list[dict[str, Any]] = []
    for m in re.finditer(
        r"^\s+(0x[0-9A-Fa-f]+):\s*\(\"([^\"]+)\",\s*(\d+),\s*(\d+),\s*(\d+),\s*(0x[0-9A-Fa-f]+)\)",
        txt,
        re.M,
    ):
        code = int(m.group(1), 0)
        ops.append(
            {
                "name": m.group(2),
                "opcode": code,
                "hex": f"0x{code:04X}",
                "category": int(m.group(3)),
                "num_inputs": int(m.group(4)),
                "num_outputs": int(m.group(5)),
                "flags_hex": m.group(6),
            }
        )
    return ops


def extract_ffi_symbols_and_pods() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    headers = sorted((REPO_ROOT / "cpp" / "include" / "synop").glob("synop_c*.h"))
    seen_syms: set[str] = set()
    symbols: list[dict[str, Any]] = []
    pods: list[dict[str, Any]] = []

    for h in headers:
        txt = h.read_text(encoding="utf-8")
        module_tag = h.stem.replace("synop_c_", "") if h.stem != "synop_c" else "core"
        for m in re.finditer(r"\b(synop_[a-z0-9_]+)\s*\(", txt):
            sym = m.group(1)
            if sym not in seen_syms:
                seen_syms.add(sym)
                symbols.append({"symbol": sym, "header": h.name, "module": module_tag})
        for m in re.finditer(
            r"SYNOP_STATIC_ASSERT\s*\(\s*sizeof\s*\(\s*([A-Za-z0-9_]+)\s*\)\s*==\s*(\d+)",
            txt,
        ):
            pods.append({"name": m.group(1), "size_bytes": int(m.group(2)), "header": h.name, "module": module_tag})

    symbols.sort(key=lambda x: (x["module"], x["symbol"]))
    pods.sort(key=lambda x: (x["module"], x["name"]))
    return symbols, pods


def extract_rl_trainers() -> list[dict[str, str]]:
    mod_rs = REPO_ROOT / "crates" / "synop-framework" / "src" / "rl" / "trainers" / "mod.rs"
    if not mod_rs.exists():
        return []
    txt = mod_rs.read_text(encoding="utf-8")
    trainers: list[dict[str, str]] = []
    for m_block in re.finditer(r"pub use ([a-z_]+)::\{(.*?)\};", txt, re.S):
        family = m_block.group(1)
        for name in re.findall(r"\b([A-Z][A-Za-z0-9]*Trainer)\b", m_block.group(2)):
            trainers.append({"name": name, "family": family})
    return trainers


def extract_translate_metadata() -> dict[str, Any]:
    ir_rs = (REPO_ROOT / "crates" / "synop-translate" / "src" / "ir.rs").read_text(encoding="utf-8")
    hf_rs = (REPO_ROOT / "crates" / "synop-translate" / "src" / "hf_ingest.rs").read_text(encoding="utf-8")
    rw_rs = (REPO_ROOT / "crates" / "synop-translate" / "src" / "rewriter.rs").read_text(encoding="utf-8")

    # 7 target dialects
    m_dial = re.search(r"impl FrameworkDialect\s*\{.*?fn as_str.*?match self\s*\{(.*?)\}", ir_rs, re.S)
    dialects = re.findall(r'"([a-z0-9_]+)"', m_dial.group(1)) if m_dial else []

    # HF families
    m_hf = re.search(r"SUPPORTED_HF_FAMILIES[^=]*=\s*&?\[(.*?)\];", hf_rs, re.S)
    hf_families = re.findall(r'"([^"]+)"', m_hf.group(1)) if m_hf else []

    # 58 CanonicalOpKeys
    m_rw = re.search(r"impl CanonicalOpKey\s*\{.*?fn as_str.*?match self\s*\{(.*?)\}", rw_rs, re.S)
    rewrite_ops: list[dict[str, str]] = []
    if m_rw:
        for m in re.finditer(r'Self::([A-Za-z0-9]+)\s*=>\s*"([^"]+)"', m_rw.group(1)):
            key = m.group(2)
            parts = key.split("::")
            cat = parts[1] if len(parts) >= 3 else "op"
            rewrite_ops.append({"variant": m.group(1), "canonical_key": key, "category": cat})

    return {
        "dialects": dialects,
        "hf_families": hf_families,
        "rewrite_ops": rewrite_ops,
    }


def extract_architecture_docs_and_diagrams() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    arch_docs: list[dict[str, str]] = []
    for p in sorted(ARCH_DIR.glob("*.md")):
        if p.name == "README.md":
            continue
        first_h1 = ""
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.startswith("# "):
                first_h1 = line[2:].strip()
                break
        arch_docs.append({"file": p.name, "title": first_h1 or p.stem, "path": f"docs/architecture/{p.name}"})

    diagrams: list[dict[str, str]] = []
    diag_root = ARCH_DIR / "diagrams"
    if diag_root.exists():
        for png in sorted(diag_root.glob("**/rendered/*.png")):
            rel = png.relative_to(ARCH_DIR).as_posix()
            layer = png.parts[-3] if len(png.parts) >= 3 else "misc"
            diagrams.append({"name": png.stem, "layer": layer, "rel_path": rel})
    return arch_docs, diagrams


def build_api_catalog() -> dict[str, Any]:
    crates = extract_workspace_crates()
    core_ops = extract_core_ops()
    ffi_symbols, ffi_pods = extract_ffi_symbols_and_pods()
    rl_trainers = extract_rl_trainers()
    tr_meta = extract_translate_metadata()
    arch_docs, diagrams = extract_architecture_docs_and_diagrams()

    return {
        "schema_version": 1,
        "project": "SynOP",
        "version": "0.0.1",
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "repository": REPO_URL,
        "docs_url": SITE_BASE_URL,
        "summary": {
            "workspace_crates": len(crates),
            "forbid_unsafe_crates": sum(1 for c in crates if c["forbids_unsafe"]),
            "core_ops": len(core_ops),
            "ffi_c99_symbols": len(ffi_symbols),
            "ffi_fixed_pods": len(ffi_pods),
            "live_rl_trainers": len(rl_trainers),
            "translate_dialects": len(tr_meta["dialects"]),
            "translate_hf_families": len(tr_meta["hf_families"]),
            "translate_rewrite_ops": len(tr_meta["rewrite_ops"]),
            "architecture_specs": len(arch_docs),
            "rendered_uml_diagrams": len(diagrams),
            "host_languages": [
                "Rust",
                "Python (PyO3)",
                "TypeScript (Node-API v9)",
                "C99 / C++20 (-fno-exceptions -fno-rtti)",
                "C# / .NET / Unity (netstandard2.1 + IL2CPP)",
                "Java 23 (Panama FFM) / Kotlin Multiplatform / Android JNI / iOS cinterop",
            ],
        },
        "crates": crates,
        "core_ops": core_ops,
        "rl_trainers": rl_trainers,
        "translate": tr_meta,
        "ffi_pods": ffi_pods,
        "ffi_symbols": ffi_symbols,
        "architecture_specs": arch_docs,
    }


# ============================================================================
# 2. Clean Zero-Dependency Markdown -> HTML Renderer + TOC + Chunk Extractor
# ============================================================================

def slugify(text: str) -> str:
    clean = re.sub(r"`([^`]+)`", r"\1", text)
    clean = re.sub(r"[^a-zA-Z0-9\s\-_]", "", clean).strip().lower()
    clean = re.sub(r"[\s_]+", "-", clean)
    return clean or "section"


def _rewrite_md_link(url: str, page_is_guide: bool) -> str:
    if url.startswith(("http://", "https://", "mailto:", "#")):
        return url
    # Rewrite `.md` links between guides & docs cleanly to `.html`
    if url.endswith(".md") or ".md#" in url:
        base, _, frag = url.partition("#")
        frag_sfx = f"#{frag}" if frag else ""
        if base.startswith("guides/"):
            return base[:-3] + ".html" + frag_sfx
        if base.startswith("docs/guides/"):
            return base[len("docs/") : -3] + ".html" + frag_sfx
        if page_is_guide and "/" not in base:
            return base[:-3] + ".html" + frag_sfx
        if base in ("README.md", "../README.md"):
            return ("../index.html" if page_is_guide else "index.html") + frag_sfx
        if "architecture/" in base:
            return ("../architecture.html" if page_is_guide else "architecture.html") + frag_sfx
    return url


def render_inline(text: str, page_is_guide: bool = True) -> str:
    # Protect inline code spans first
    code_tokens: list[str] = []

    def _stash_code(m: re.Match[str]) -> str:
        idx = len(code_tokens)
        code_tokens.append(f"<code>{html.escape(m.group(1))}</code>")
        return f"\x00CODE{idx}\x00"

    s = re.sub(r"`([^`]+)`", _stash_code, text)
    s = html.escape(s)

    # Links [label](url)
    def _link(m: re.Match[str]) -> str:
        label = m.group(1)
        href = _rewrite_md_link(html.unescape(m.group(2)), page_is_guide)
        ext = ' target="_blank" rel="noopener"' if href.startswith(("http://", "https://")) else ""
        return f'<a href="{html.escape(href, quote=True)}"{ext}>{label}</a>'

    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", _link, s)
    # Bold & italic
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", s)
    # Clean KaTeX inline $...$ markers into styled math spans
    s = re.sub(r"\$([^$]+)\$", r'<span class="math">\1</span>', s)

    for idx, tok in enumerate(code_tokens):
        s = s.replace(f"\x00CODE{idx}\x00", tok)
    return s


def render_markdown(md_text: str, *, page_is_guide: bool = True) -> tuple[str, list[dict[str, Any]]]:
    """Converts GFM Markdown to clean HTML and extracts a structured heading TOC."""
    lines = md_text.splitlines()
    out: list[str] = []
    toc: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    i = 0
    n = len(lines)

    def _unique_id(title: str) -> str:
        base = slugify(title)
        cand = base
        k = 2
        while cand in used_ids:
            cand = f"{base}-{k}"
            k += 1
        used_ids.add(cand)
        return cand

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # Horizontal rule
        if re.match(r"^-{3,}$|^\*{3,}$", stripped):
            out.append("<hr />")
            i += 1
            continue

        # Fenced code block
        if stripped.startswith("```"):
            lang = stripped[3:].strip().lower()
            code_lines: list[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1  # consume closing fence
            raw_code = "\n".join(code_lines)
            if lang == "mermaid":
                out.append(f'<div class="mermaid-wrap"><pre class="mermaid">{html.escape(raw_code)}</pre></div>')
            else:
                lang_label = lang or "text"
                out.append(
                    f'<div class="code-block"><div class="code-bar"><span>{html.escape(lang_label)}</span>'
                    f'<button class="copy-btn" type="button" data-copy>Copy</button></div>'
                    f'<pre><code class="language-{html.escape(lang_label)}">{html.escape(raw_code)}</code></pre></div>'
                )
            continue

        # Heading
        m_h = re.match(r"^(#{1,4})\s+(.*)$", line)
        if m_h:
            level = len(m_h.group(1))
            raw_title = m_h.group(2).strip()
            hid = _unique_id(raw_title)
            if level in (2, 3):
                toc.append({"level": level, "id": hid, "text": re.sub(r"`([^`]+)`", r"\1", raw_title)})
            out.append(
                f'<h{level} id="{hid}">{render_inline(raw_title, page_is_guide)}'
                f'<a class="anchor" href="#{hid}" aria-label="Link to section">#</a></h{level}>'
            )
            i += 1
            continue

        # Blockquote / Callout
        if stripped.startswith(">"):
            q_lines: list[str] = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(re.sub(r"^>\s?", "", lines[i].strip()))
                i += 1
            out.append(f'<blockquote class="callout"><p>{render_inline(" ".join(q_lines), page_is_guide)}</p></blockquote>')
            continue

        # GFM Table
        if "|" in line and i + 1 < n and re.match(r"^\s*\|?[\s:\-|]+\|[\s:\-|]*$", lines[i + 1]):
            def _split_row(r: str) -> list[str]:
                r = r.strip()
                if r.startswith("|"):
                    r = r[1:]
                if r.endswith("|"):
                    r = r[:-1]
                return [c.strip() for c in r.split("|")]

            headers = _split_row(line)
            i += 2  # skip separator
            rows: list[list[str]] = []
            while i < n and "|" in lines[i] and lines[i].strip():
                rows.append(_split_row(lines[i]))
                i += 1
            th_html = "".join(f"<th>{render_inline(h, page_is_guide)}</th>" for h in headers)
            body_html = []
            for row in rows:
                tds = "".join(f"<td>{render_inline(c, page_is_guide)}</td>" for c in row)
                body_html.append(f"<tr>{tds}</tr>")
            out.append(
                f'<div class="table-wrap"><table><thead><tr>{th_html}</tr></thead>'
                f'<tbody>{"".join(body_html)}</tbody></table></div>'
            )
            continue

        # Unordered / Ordered list
        if re.match(r"^\s*([-*]|\d+\.)\s+", line):
            is_ol = bool(re.match(r"^\s*\d+\.\s+", line))
            tag = "ol" if is_ol else "ul"
            items: list[str] = []
            while i < n and re.match(r"^\s*([-*]|\d+\.)\s+", lines[i]):
                item_text = re.sub(r"^\s*([-*]|\d+\.)\s+", "", lines[i]).strip()
                i += 1
                while i < n and lines[i].startswith("  ") and not re.match(r"^\s*([-*]|\d+\.)\s+", lines[i]) and lines[i].strip():
                    item_text += " " + lines[i].strip()
                    i += 1
                items.append(f"<li>{render_inline(item_text, page_is_guide)}</li>")
            out.append(f"<{tag}>{''.join(items)}</{tag}>")
            continue

        # Paragraph
        para_lines: list[str] = [stripped]
        i += 1
        while (
            i < n
            and lines[i].strip()
            and not lines[i].strip().startswith(("#", "```", ">", "- ", "* "))
            and not re.match(r"^\s*\d+\.\s+", lines[i])
            and not re.match(r"^-{3,}$", lines[i].strip())
        ):
            if "|" in lines[i] and i + 1 < n and re.match(r"^\s*\|?[\s:\-|]+\|[\s:\-|]*$", lines[i + 1]):
                break
            para_lines.append(lines[i].strip())
            i += 1
        out.append(f"<p>{render_inline(' '.join(para_lines), page_is_guide)}</p>")

    return "\n".join(out), toc


def chunk_markdown_for_rag(doc_id: str, url: str, md_text: str, tags: list[str]) -> list[dict[str, Any]]:
    """Splits a markdown guide into clean section-level RAG chunks."""
    chunks: list[dict[str, Any]] = []
    current_heading = doc_id
    buf: list[str] = []

    def _flush() -> None:
        text = "\n".join(buf).strip()
        if len(text) < 40:
            return
        sec_slug = slugify(current_heading)
        chunks.append(
            {
                "id": f"{doc_id}#{sec_slug}",
                "doc_id": doc_id,
                "url": f"{url}#{sec_slug}",
                "section": current_heading,
                "tags": tags,
                "char_len": len(text),
                "approx_tokens": max(1, len(text) // 4),
                "content": text,
            }
        )

    for line in md_text.splitlines():
        m = re.match(r"^#{1,3}\s+(.*)$", line)
        if m:
            _flush()
            current_heading = re.sub(r"`([^`]+)`", r"\1", m.group(1).strip())
            buf = [line]
        else:
            buf.append(line)
    _flush()
    return chunks


# ============================================================================
# 3. AI-Readable Document Generators (`llms.txt`, `llms-full.txt`, JSONL)
# ============================================================================

def generate_llms_txt(catalog: dict[str, Any]) -> str:
    s = catalog["summary"]
    lines = [
        "# SynOP",
        "",
        "> Pure Rust-native multi-hardware (CPU / GPU / TPU / NPU) deep learning, high-throughput serving, "
        "universal RL, deep diagnostics, and cross-framework central-hub transpilation framework engineered for "
        "compile-time NULL / NaN / Inf elimination and 100% 6-language native parity.",
        "",
        "## Live Verified System Metrics",
        f"- Workspace Crates: {s['workspace_crates']} ({s['forbid_unsafe_crates']} `#![forbid(unsafe_code)]` pure-Rust crates)",
        f"- Core Operator Schema (`synop-opschema`): {s['core_ops']} core ops with 6-language SSOT codegen",
        f"- Pure C99 FFI ABI (`libsynop_ffi`): {s['ffi_c99_symbols']} symbols, {s['ffi_fixed_pods']} fixed-layout `#[repr(C)]` PODs",
        f"- Live Universal RL & Distillation Trainers: {s['live_rl_trainers']} across 7 modality families (6-language callback parity)",
        f"- SynOP Central Hub Transpiler (`synop-translate`): {s['translate_dialects']} target dialects, "
        f"{s['translate_hf_families']} HuggingFace families, {s['translate_rewrite_ops']} canonical source-rewrite ops",
        "",
        "## Developer Guides",
    ]
    for slug, title, desc in GUIDE_META:
        lines.append(f"- [{title}]({SITE_BASE_URL}/guides/{slug}.html): {desc}")
    lines.extend(
        [
            "",
            "## Machine-Readable AI & API Artifacts",
            f"- [Full Single-File LLM Reference (llms-full.txt)]({SITE_BASE_URL}/llms-full.txt): Complete guides, safety contracts, APIs, and examples in one context file",
            f"- [Zero-Drift API & FFI Catalog (synop-api-catalog.json)]({SITE_BASE_URL}/synop-api-catalog.json): All {s['workspace_crates']} crates, {s['core_ops']} core ops, {s['ffi_c99_symbols']} C99 symbols, {s['ffi_fixed_pods']} PODs, {s['live_rl_trainers']} RL trainers, and {s['translate_rewrite_ops']} rewrite ops",
            f"- [Section-Chunked RAG Dataset (synop-rag-chunks.jsonl)]({SITE_BASE_URL}/synop-rag-chunks.jsonl): Pre-chunked JSONL sections with URLs and token estimates",
            f"- [Interactive API Explorer]({SITE_BASE_URL}/api-explorer.html): Browser filter across all FFI symbols, PODs, ops, RL trainers, and rewrite rules",
            f"- [Rustdoc API Reference]({SITE_BASE_URL}/rustdoc/synop/index.html): Full 22-crate Rust API documentation",
            "",
            "## Architecture Specifications (UML)",
            f"- [Architecture Index]({SITE_BASE_URL}/architecture.html): {s['architecture_specs']} formal specs & {s['rendered_uml_diagrams']} rendered PlantUML diagrams",
            f"- [Source Repository]({REPO_URL})",
        ]
    )
    return "\n".join(lines) + "\n"


def generate_llms_full_txt(catalog: dict[str, Any]) -> str:
    s = catalog["summary"]
    parts = [
        "# SynOP — Complete AI Reference (`llms-full.txt`)",
        "",
        f"Generated UTC: {catalog['generated_utc']} | Workspace Crates: {s['workspace_crates']} | "
        f"C99 FFI Symbols: {s['ffi_c99_symbols']} | PODs: {s['ffi_fixed_pods']} | "
        f"Core Ops: {s['core_ops']} | Live RL Trainers: {s['live_rl_trainers']}",
        "",
        "## 22-Crate Workspace Inventory",
    ]
    for c in catalog["crates"]:
        flag = " [forbid(unsafe_code)]" if c["forbids_unsafe"] else ""
        deps = ", ".join(c["internal_deps"]) if c["internal_deps"] else "none"
        parts.append(f"- `{c['name']}` ({c['path']}){flag}: {c['description']} | internal_deps=[{deps}]")

    parts.append("\n## 20 Live RL & Distillation Trainers")
    for t in catalog["rl_trainers"]:
        parts.append(f"- `{t['name']}` (family: `{t['family']}`)")

    parts.append("\n## SynOP Central Hub Transpiler (`synop-translate`)")
    parts.append(f"- Target Dialects ({len(catalog['translate']['dialects'])}): {', '.join(catalog['translate']['dialects'])}")
    parts.append(f"- Supported HF Config Families ({len(catalog['translate']['hf_families'])}): {', '.join(catalog['translate']['hf_families'])}")
    parts.append(
        f"- Canonical Hub Rewrite Ops ({len(catalog['translate']['rewrite_ops'])}): "
        + ", ".join(r["canonical_key"] for r in catalog["translate"]["rewrite_ops"])
    )

    for slug, title, _ in GUIDE_META:
        md_path = GUIDES_DIR / f"{slug}.md"
        if md_path.exists():
            parts.append("\n" + "=" * 78)
            parts.append(f"SOURCE: docs/guides/{slug}.md — {title}")
            parts.append("=" * 78 + "\n")
            parts.append(md_path.read_text(encoding="utf-8").strip())

    return "\n".join(parts) + "\n"


# ============================================================================
# 4. Interactive Developer Website Templates (CSS / JS / HTML Layout)
# ============================================================================

SITE_CSS = """\
:root {
  --bg: #0b0f17;
  --bg-elev: #111827;
  --bg-card: #151e2e;
  --bg-code: #0d1320;
  --border: #233046;
  --text: #e6edf7;
  --text-muted: #93a4bd;
  --accent: #38bdf8;
  --accent-2: #818cf8;
  --accent-bg: rgba(56, 189, 248, 0.12);
  --ok: #34d399;
  --warn: #fbbf24;
  --shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
  --radius: 10px;
  --font-sans: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  --font-mono: "JetBrains Mono", "Fira Code", ui-monospace, SFMono-Regular, Menlo, monospace;
}
[data-theme="light"] {
  --bg: #f8fafc;
  --bg-elev: #ffffff;
  --bg-card: #ffffff;
  --bg-code: #f1f5f9;
  --border: #dbe4f0;
  --text: #0f172a;
  --text-muted: #475569;
  --accent: #0284c7;
  --accent-2: #4f46e5;
  --accent-bg: rgba(2, 132, 199, 0.10);
  --ok: #059669;
  --warn: #d97706;
  --shadow: 0 10px 26px rgba(15, 23, 42, 0.08);
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  font-family: var(--font-sans);
  background: var(--bg);
  color: var(--text);
  line-height: 1.68;
  font-size: 15.5px;
}
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
code {
  font-family: var(--font-mono);
  font-size: 0.88em;
  background: var(--bg-code);
  border: 1px solid var(--border);
  border-radius: 5px;
  padding: 0.12em 0.38em;
}
pre code { border: none; background: transparent; padding: 0; font-size: 0.86rem; }

/* Top Header */
.topbar {
  position: sticky; top: 0; z-index: 40;
  display: flex; align-items: center; justify-content: space-between; gap: 1rem;
  height: 60px; padding: 0 1.4rem;
  background: var(--bg-elev);
  border-bottom: 1px solid var(--border);
  backdrop-filter: blur(10px);
}
.brand { display: flex; align-items: center; gap: 0.65rem; font-weight: 800; font-size: 1.05rem; color: var(--text); }
.brand-badge {
  font-size: 0.72rem; font-weight: 700; padding: 0.18rem 0.5rem;
  border-radius: 999px; background: var(--accent-bg); color: var(--accent);
  border: 1px solid var(--border);
}
.top-nav { display: flex; align-items: center; gap: 1.1rem; font-size: 0.92rem; }
.top-nav a { color: var(--text-muted); font-weight: 500; }
.top-nav a:hover, .top-nav a.active { color: var(--accent); text-decoration: none; }
.top-actions { display: flex; align-items: center; gap: 0.6rem; }
.search-trigger, .theme-btn, .menu-btn {
  background: var(--bg-card); color: var(--text); border: 1px solid var(--border);
  border-radius: 8px; padding: 0.38rem 0.72rem; cursor: pointer; font-size: 0.86rem;
  display: inline-flex; align-items: center; gap: 0.5rem;
}
.search-trigger:hover, .theme-btn:hover { border-color: var(--accent); }
.kbd {
  font-family: var(--font-mono); font-size: 0.72rem; color: var(--text-muted);
  border: 1px solid var(--border); border-radius: 4px; padding: 0.05rem 0.32rem;
}
.menu-btn { display: none; }

/* Main 3-Column Layout */
.layout {
  display: grid;
  grid-template-columns: 270px minmax(0, 1fr) 230px;
  max-width: 1460px;
  margin: 0 auto;
  min-height: calc(100vh - 60px);
}
.layout.wide { grid-template-columns: 270px minmax(0, 1fr); }
.sidebar {
  border-right: 1px solid var(--border);
  padding: 1.3rem 1rem 2rem;
  position: sticky; top: 60px; height: calc(100vh - 60px); overflow-y: auto;
  background: var(--bg);
}
.nav-group { margin-bottom: 1.25rem; }
.nav-group-title {
  font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08em;
  color: var(--text-muted); font-weight: 700; margin: 0 0 0.45rem 0.5rem;
}
.sidebar a {
  display: block; padding: 0.42rem 0.65rem; border-radius: 7px;
  color: var(--text-muted); font-size: 0.89rem; margin-bottom: 2px;
}
.sidebar a:hover { background: var(--bg-card); color: var(--text); text-decoration: none; }
.sidebar a.active { background: var(--accent-bg); color: var(--accent); font-weight: 600; }

.content { padding: 2rem 2.6rem 4rem; min-width: 0; }
.content h1 { font-size: 2rem; line-height: 1.25; margin: 0 0 1rem; letter-spacing: -0.02em; }
.content h2 {
  font-size: 1.35rem; margin: 2.2rem 0 0.8rem; padding-bottom: 0.4rem;
  border-bottom: 1px solid var(--border); letter-spacing: -0.01em;
}
.content h3 { font-size: 1.08rem; margin: 1.5rem 0 0.5rem; }
.anchor { opacity: 0; margin-left: 0.4rem; font-weight: 400; color: var(--text-muted); }
h1:hover .anchor, h2:hover .anchor, h3:hover .anchor { opacity: 1; }
hr { border: none; border-top: 1px solid var(--border); margin: 1.8rem 0; }

.toc {
  padding: 1.5rem 1rem; position: sticky; top: 60px; height: calc(100vh - 60px);
  overflow-y: auto; border-left: 1px solid var(--border); font-size: 0.83rem;
}
.toc-title {
  font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08em;
  color: var(--text-muted); font-weight: 700; margin-bottom: 0.6rem;
}
.toc a { display: block; color: var(--text-muted); padding: 0.24rem 0; }
.toc a.lvl-3 { padding-left: 0.85rem; font-size: 0.8rem; }
.toc a:hover { color: var(--accent); text-decoration: none; }

/* Hero & Cards */
.hero {
  background: linear-gradient(135deg, rgba(56, 189, 248, 0.14), rgba(129, 140, 248, 0.14));
  border: 1px solid var(--border); border-radius: 14px; padding: 2rem 2.2rem; margin-bottom: 1.8rem;
}
.hero h1 { font-size: 2.35rem; margin-bottom: 0.6rem; }
.hero p { color: var(--text-muted); font-size: 1.04rem; max-width: 780px; margin: 0 0 1.2rem; }
.hero-actions { display: flex; flex-wrap: wrap; gap: 0.7rem; }
.btn {
  display: inline-flex; align-items: center; gap: 0.45rem;
  padding: 0.58rem 1.05rem; border-radius: 8px; font-weight: 600; font-size: 0.9rem;
  border: 1px solid var(--border); background: var(--bg-card); color: var(--text);
}
.btn.primary { background: var(--accent); color: #06131f; border-color: transparent; }
.btn:hover { text-decoration: none; filter: brightness(1.06); }

.stats-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(155px, 1fr));
  gap: 0.85rem; margin: 1.4rem 0 2rem;
}
.stat-card {
  background: var(--bg-card); border: 1px solid var(--border);
  border-radius: var(--radius); padding: 0.95rem 1.05rem;
}
.stat-val { font-size: 1.55rem; font-weight: 800; color: var(--accent); line-height: 1.15; }
.stat-lbl { font-size: 0.8rem; color: var(--text-muted); margin-top: 0.25rem; }

.card-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(270px, 1fr));
  gap: 1rem; margin: 1rem 0 1.8rem;
}
.card {
  background: var(--bg-card); border: 1px solid var(--border);
  border-radius: var(--radius); padding: 1.15rem 1.25rem;
  transition: border-color 0.15s ease, transform 0.15s ease;
}
.card:hover { border-color: var(--accent); transform: translateY(-2px); text-decoration: none; }
.card h3 { margin: 0 0 0.4rem; color: var(--text); font-size: 1rem; }
.card p { margin: 0; color: var(--text-muted); font-size: 0.88rem; }

/* Code Blocks & Tabs */
.code-block {
  border: 1px solid var(--border); border-radius: var(--radius);
  background: var(--bg-code); margin: 1rem 0; overflow: hidden;
}
.code-bar {
  display: flex; justify-content: space-between; align-items: center;
  padding: 0.35rem 0.85rem; border-bottom: 1px solid var(--border);
  font-family: var(--font-mono); font-size: 0.75rem; color: var(--text-muted);
}
.copy-btn {
  background: transparent; color: var(--text-muted); border: 1px solid var(--border);
  border-radius: 5px; padding: 0.15rem 0.5rem; font-size: 0.72rem; cursor: pointer;
}
.copy-btn:hover { color: var(--accent); border-color: var(--accent); }
.code-block pre { margin: 0; padding: 0.95rem 1.1rem; overflow-x: auto; line-height: 1.52; }

.tabs-bar { display: flex; flex-wrap: wrap; gap: 0.4rem; margin-bottom: -1px; }
.tab-btn {
  background: var(--bg-card); color: var(--text-muted); border: 1px solid var(--border);
  border-bottom: none; border-radius: 8px 8px 0 0; padding: 0.42rem 0.85rem;
  cursor: pointer; font-weight: 600; font-size: 0.84rem;
}
.tab-btn.active { background: var(--bg-code); color: var(--accent); border-color: var(--accent); }
.tab-panel { display: none; }
.tab-panel.active { display: block; }

/* Tables & Callouts */
.table-wrap { overflow-x: auto; margin: 1rem 0 1.4rem; border: 1px solid var(--border); border-radius: var(--radius); }
table { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
th, td { padding: 0.62rem 0.85rem; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; }
th { background: var(--bg-card); font-weight: 700; color: var(--text); }
tr:last-child td { border-bottom: none; }
.callout {
  margin: 1.1rem 0; padding: 0.85rem 1.1rem;
  border-left: 3px solid var(--accent); background: var(--accent-bg);
  border-radius: 0 8px 8px 0;
}
.callout p { margin: 0; }
.mermaid-wrap {
  background: var(--bg-card); border: 1px solid var(--border);
  border-radius: var(--radius); padding: 1rem; margin: 1.1rem 0; overflow-x: auto;
}

/* Prev / Next */
.pager {
  display: flex; justify-content: space-between; gap: 1rem;
  margin-top: 3rem; padding-top: 1.4rem; border-top: 1px solid var(--border);
}
.pager a {
  background: var(--bg-card); border: 1px solid var(--border);
  border-radius: 9px; padding: 0.7rem 1rem; font-size: 0.9rem; font-weight: 600;
}
.pager a:hover { border-color: var(--accent); text-decoration: none; }

/* Search Modal */
.modal-backdrop {
  position: fixed; inset: 0; background: rgba(0, 0, 0, 0.62); z-index: 80;
  display: none; align-items: flex-start; justify-content: center; padding-top: 10vh;
}
.modal-backdrop.open { display: flex; }
.modal {
  width: min(680px, 92vw); background: var(--bg-elev);
  border: 1px solid var(--border); border-radius: 12px; box-shadow: var(--shadow); overflow: hidden;
}
.modal input {
  width: 100%; padding: 0.95rem 1.1rem; background: transparent; color: var(--text);
  border: none; border-bottom: 1px solid var(--border); font-size: 1rem; outline: none;
}
.search-results { max-height: 55vh; overflow-y: auto; padding: 0.5rem; }
.search-item {
  display: block; padding: 0.65rem 0.85rem; border-radius: 8px; color: var(--text);
}
.search-item:hover { background: var(--accent-bg); text-decoration: none; }
.search-item small { display: block; color: var(--text-muted); font-size: 0.8rem; margin-top: 0.15rem; }

/* Explorer Controls */
.explorer-bar { display: flex; flex-wrap: wrap; gap: 0.7rem; margin: 1rem 0; }
.explorer-bar input, .explorer-bar select {
  background: var(--bg-card); color: var(--text); border: 1px solid var(--border);
  border-radius: 8px; padding: 0.5rem 0.8rem; font-size: 0.9rem;
}
.explorer-bar input { flex: 1 1 260px; }
.pill {
  display: inline-block; font-family: var(--font-mono); font-size: 0.74rem;
  padding: 0.12rem 0.45rem; border-radius: 999px; background: var(--accent-bg); color: var(--accent);
}

@media (max-width: 1120px) {
  .layout { grid-template-columns: 245px minmax(0, 1fr); }
  .toc { display: none; }
}
@media (max-width: 820px) {
  .layout, .layout.wide { grid-template-columns: 1fr; }
  .sidebar { display: none; position: fixed; left: 0; top: 60px; width: 280px; z-index: 50; box-shadow: var(--shadow); }
  .sidebar.open { display: block; }
  .menu-btn { display: inline-flex; }
  .top-nav { display: none; }
  .content { padding: 1.4rem 1.1rem 3rem; }
}
"""

SITE_JS = """\
(function () {
  const root = document.documentElement;
  const saved = localStorage.getItem("synop-docs-theme");
  if (saved) root.setAttribute("data-theme", saved);

  const themeBtn = document.getElementById("theme-toggle");
  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      const next = root.getAttribute("data-theme") === "light" ? "dark" : "light";
      root.setAttribute("data-theme", next);
      localStorage.setItem("synop-docs-theme", next);
    });
  }

  const menuBtn = document.getElementById("menu-toggle");
  const sidebar = document.getElementById("sidebar");
  if (menuBtn && sidebar) {
    menuBtn.addEventListener("click", () => sidebar.classList.toggle("open"));
  }

  // Copy buttons
  document.querySelectorAll("[data-copy]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const code = btn.closest(".code-block")?.querySelector("code")?.textContent || "";
      navigator.clipboard?.writeText(code).then(() => {
        const old = btn.textContent;
        btn.textContent = "Copied!";
        setTimeout(() => (btn.textContent = old), 1200);
      });
    });
  });

  // Language quickstart tabs
  document.querySelectorAll(".tabs-container").forEach((box) => {
    const btns = box.querySelectorAll(".tab-btn");
    const panels = box.querySelectorAll(".tab-panel");
    btns.forEach((b) => {
      b.addEventListener("click", () => {
        const key = b.getAttribute("data-tab");
        btns.forEach((x) => x.classList.toggle("active", x === b));
        panels.forEach((p) => p.classList.toggle("active", p.getAttribute("data-panel") === key));
      });
    });
  });

  // Instant Ctrl/Cmd+K Search
  const modal = document.getElementById("search-modal");
  const input = document.getElementById("search-input");
  const resultsEl = document.getElementById("search-results");
  const basePrefix = document.body.getAttribute("data-base") || "";
  let searchIndex = null;

  async function ensureIndex() {
    if (searchIndex) return searchIndex;
    try {
      const resp = await fetch(basePrefix + "search-index.json");
      searchIndex = await resp.json();
    } catch {
      searchIndex = [];
    }
    return searchIndex;
  }

  function renderResults(q) {
    if (!resultsEl || !searchIndex) return;
    const terms = q.trim().toLowerCase().split(/\\s+/).filter(Boolean);
    if (!terms.length) {
      resultsEl.innerHTML = '<div style="padding:0.9rem;color:var(--text-muted)">Type to search guides, APIs, FFI symbols, RL trainers, or transpiler rules...</div>';
      return;
    }
    const hits = [];
    for (const item of searchIndex) {
      const hay = (item.title + " " + item.section + " " + item.excerpt).toLowerCase();
      if (terms.every((t) => hay.includes(t))) hits.push(item);
      if (hits.length >= 25) break;
    }
    if (!hits.length) {
      resultsEl.innerHTML = '<div style="padding:0.9rem;color:var(--text-muted)">No matches found.</div>';
      return;
    }
    resultsEl.innerHTML = hits
      .map(
        (h) =>
          `<a class="search-item" href="${basePrefix}${h.url}"><strong>${h.title}</strong> — ${h.section}<small>${h.excerpt.slice(0, 140)}...</small></a>`
      )
      .join("");
  }

  function openSearch() {
    if (!modal || !input) return;
    modal.classList.add("open");
    input.focus();
    ensureIndex().then(() => renderResults(input.value));
  }
  function closeSearch() {
    modal?.classList.remove("open");
  }

  document.getElementById("search-trigger")?.addEventListener("click", openSearch);
  modal?.addEventListener("click", (e) => {
    if (e.target === modal) closeSearch();
  });
  input?.addEventListener("input", () => renderResults(input.value));
  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      openSearch();
    } else if (e.key === "Escape") {
      closeSearch();
    }
  });
})();
"""


def render_shell(
    *,
    title: str,
    body_html: str,
    active_key: str,
    base: str = "",
    toc: list[dict[str, Any]] | None = None,
    wide: bool = False,
    extra_scripts: str = "",
) -> str:
    def _nav_link(href: str, label: str, key: str) -> str:
        cls = ' class="active"' if key == active_key else ""
        return f'<a href="{base}{href}"{cls}>{html.escape(label)}</a>'

    guide_links = "\n".join(_nav_link(f"guides/{s}.html", t, s) for s, t, _ in GUIDE_META)
    toc_html = ""
    if not wide:
        toc_items = "".join(
            f'<a class="lvl-{item["level"]}" href="#{item["id"]}">{html.escape(item["text"])}</a>'
            for item in (toc or [])
        )
        toc_html = f'<aside class="toc"><div class="toc-title">On This Page</div>{toc_items or "<span style=color:var(--text-muted)>Overview</span>"}</aside>'

    return f"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{html.escape(title)} — SynOP Docs</title>
  <link rel="stylesheet" href="{base}assets/style.css" />
</head>
<body data-base="{base}">
  <header class="topbar">
    <div style="display:flex;align-items:center;gap:0.75rem;">
      <button id="menu-toggle" class="menu-btn" type="button">Menu</button>
      <a class="brand" href="{base}index.html">SynOP <span class="brand-badge">Docs v1.5</span></a>
    </div>
    <nav class="top-nav">
      {_nav_link("index.html", "Home", "home")}
      {_nav_link("guides/01-getting-started.html", "Guides", "01-getting-started")}
      {_nav_link("api-explorer.html", "API Explorer", "api-explorer")}
      {_nav_link("architecture.html", "Architecture", "architecture")}
      {_nav_link("ai-docs.html", "AI / llms.txt", "ai-docs")}
      <a href="{base}rustdoc/synop/index.html">Rustdoc</a>
      <a href="{REPO_URL}" target="_blank" rel="noopener">GitHub</a>
    </nav>
    <div class="top-actions">
      <button id="search-trigger" class="search-trigger" type="button">Search <span class="kbd">Ctrl K</span></button>
      <button id="theme-toggle" class="theme-btn" type="button" title="Toggle light/dark theme">Theme</button>
    </div>
  </header>

  <div class="layout{' wide' if wide else ''}">
    <aside id="sidebar" class="sidebar">
      <div class="nav-group">
        <div class="nav-group-title">Overview</div>
        {_nav_link("index.html", "Documentation Home", "home")}
        {_nav_link("api-explorer.html", "Interactive API & FFI Explorer", "api-explorer")}
        {_nav_link("ai-docs.html", "AI & LLM Docs (llms.txt)", "ai-docs")}
        {_nav_link("architecture.html", "UML Architecture & Diagrams", "architecture")}
      </div>
      <div class="nav-group">
        <div class="nav-group-title">Developer Manual</div>
        {guide_links}
      </div>
      <div class="nav-group">
        <div class="nav-group-title">Downloads &amp; Reference</div>
        <a href="{base}llms.txt">llms.txt (AI Index)</a>
        <a href="{base}llms-full.txt">llms-full.txt (Full Context)</a>
        <a href="{base}synop-api-catalog.json">synop-api-catalog.json</a>
        <a href="{base}synop-rag-chunks.jsonl">synop-rag-chunks.jsonl</a>
        <a href="{base}SynOP-Handbook.html">Offline Single-File Handbook</a>
        <a href="{base}rustdoc/synop/index.html">Rustdoc API (22 Crates)</a>
      </div>
    </aside>

    <main class="content">
      {body_html}
    </main>
    {toc_html}
  </div>

  <div id="search-modal" class="modal-backdrop" role="dialog" aria-modal="true" aria-label="Search documentation">
    <div class="modal">
      <input id="search-input" type="search" placeholder="Search SynOP guides, APIs, FFI symbols, RL trainers..." autocomplete="off" />
      <div id="search-results" class="search-results"></div>
    </div>
  </div>

  <script src="{base}assets/app.js"></script>
  <script type="module">
    if (document.querySelector(".mermaid")) {{
      try {{
        const {{ default: mermaid }} = await import("https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs");
        mermaid.initialize({{ startOnLoad: true, theme: document.documentElement.getAttribute("data-theme") === "light" ? "default" : "dark" }});
      }} catch (_) {{ /* offline fallback displays clean pre block */ }}
    }}
  </script>
  {extra_scripts}
</body>
</html>
"""


def build_index_page(catalog: dict[str, Any]) -> str:
    s = catalog["summary"]
    cards = "\n".join(
        f'<a class="card" href="guides/{slug}.html"><h3>{html.escape(title)}</h3><p>{html.escape(desc)}</p></a>'
        for slug, title, desc in GUIDE_META
    )
    body = f"""
<section class="hero">
  <h1>SynOP Developer &amp; AI Documentation</h1>
  <p>Pure Rust-native multi-hardware (CPU / GPU / TPU / NPU) deep learning, serving, universal RL, deep diagnostics, and cross-framework central-hub transpilation — engineered for compile-time NULL / NaN / Inf elimination and 100% 6-language parity.</p>
  <div class="hero-actions">
    <a class="btn primary" href="guides/01-getting-started.html">Get Started</a>
    <a class="btn" href="api-explorer.html">Interactive API Explorer</a>
    <a class="btn" href="ai-docs.html">AI / llms.txt Hub</a>
    <a class="btn" href="SynOP-Handbook.html">Single-File Handbook (PDF-Ready)</a>
  </div>
</section>

<div class="stats-grid">
  <div class="stat-card"><div class="stat-val">{s['workspace_crates']}</div><div class="stat-lbl">Workspace Crates ({s['forbid_unsafe_crates']} 0-unsafe)</div></div>
  <div class="stat-card"><div class="stat-val">{s['ffi_c99_symbols']:,}</div><div class="stat-lbl">Pure C99 FFI Symbols</div></div>
  <div class="stat-card"><div class="stat-val">{s['ffi_fixed_pods']}</div><div class="stat-lbl">Fixed-Layout PODs</div></div>
  <div class="stat-card"><div class="stat-val">{s['live_rl_trainers']}</div><div class="stat-lbl">Live RL Trainers (6 Langs)</div></div>
  <div class="stat-card"><div class="stat-val">{s['translate_dialects']}</div><div class="stat-lbl">Transpiler Target Dialects</div></div>
  <div class="stat-card"><div class="stat-val">{s['core_ops']}</div><div class="stat-lbl">SSOT Core Ops</div></div>
</div>

<h2>Quickstart Across 6 Languages</h2>
<div class="tabs-container">
  <div class="tabs-bar">
    <button class="tab-btn active" data-tab="py" type="button">Python (Central Hub)</button>
    <button class="tab-btn" data-tab="rs" type="button">Rust</button>
    <button class="tab-btn" data-tab="ts" type="button">TypeScript (N-API v9)</button>
    <button class="tab-btn" data-tab="cpp" type="button">C++20 (-fno-exceptions)</button>
    <button class="tab-btn" data-tab="cs" type="button">C# / Unity IL2CPP</button>
    <button class="tab-btn" data-tab="java" type="button">Java 23 Panama FFM</button>
  </div>
  <div class="tab-panel active" data-panel="py">
    <div class="code-block"><div class="code-bar"><span>python</span><button class="copy-btn" data-copy type="button">Copy</button></div><pre><code>from synop import translate as st

# Automatically routes static models through Canonical IR + HubOracle
# and dynamic if/for/KV-cache models through the Surgical AST Rewriter
receipt = st.transpile_code(source_code, target="jax_flax_nnx", mode="auto")
print(receipt.code)
print(receipt.weight_remap_script)</code></pre></div>
  </div>
  <div class="tab-panel" data-panel="rs">
    <div class="code-block"><div class="code-bar"><span>rust</span><button class="copy-btn" data-copy type="button">Copy</button></div><pre><code>use synop_translate::{{FrameworkDialect, SynopTranslationHub, ingest_hf_config_json}};

let model = ingest_hf_config_json(llama_cfg_json, Some("TinyLlama"))?;
let (_verified, report, all_seven) = SynopTranslationHub::weave_all(model)?;
assert!(report.passed);
let flax_code = &amp;all_seven[&amp;FrameworkDialect::JaxFlaxLinen].0.code;</code></pre></div>
  </div>
  <div class="tab-panel" data-panel="ts">
    <div class="code-block"><div class="code-bar"><span>typescript</span><button class="copy-btn" data-copy type="button">Copy</button></div><pre><code>import {{ SynopTranslateHub }} from "@synop-rs/synop";

const ir = SynopTranslateHub.ingestHfConfig(llamaConfigJson, "TinyLlama");
const woven = SynopTranslateHub.weaveAll(ir);
console.log(Object.keys(woven.targets)); // all 7 target dialects</code></pre></div>
  </div>
  <div class="tab-panel" data-panel="cpp">
    <div class="code-block"><div class="code-bar"><span>cpp</span><button class="copy-btn" data-copy type="button">Copy</button></div><pre><code>#include "synop/synop.hpp"

auto woven = synop::translate::weave_all(canonical_ir_json);
auto probs = fin.value().apply_additive_mask(mask.value()).value().softmax_mask_safe();</code></pre></div>
  </div>
  <div class="tab-panel" data-panel="cs">
    <div class="code-block"><div class="code-bar"><span>csharp</span><button class="copy-btn" data-copy type="button">Copy</button></div><pre><code>using SynOP.Translate;

string ir = SynopTranslationHub.IngestHfConfig(llamaConfigJson, "TinyLlama");
string wovenJson = SynopTranslationHub.WeaveAll(ir);</code></pre></div>
  </div>
  <div class="tab-panel" data-panel="java">
    <div class="code-block"><div class="code-bar"><span>java</span><button class="copy-btn" data-copy type="button">Copy</button></div><pre><code>import rs.synop.translate.SynopTranslate;

String ir = SynopTranslate.ingestHfConfig(llamaConfigJson, "TinyLlama").unwrap();
String wovenJson = SynopTranslate.weaveAll(ir).unwrap();</code></pre></div>
  </div>
</div>

<h2>Developer Manual (8 Guides)</h2>
<div class="card-grid">{cards}</div>

<h2>AI-Readable &amp; Machine-Consumable Documents</h2>
<div class="card-grid">
  <a class="card" href="llms.txt"><h3>llms.txt</h3><p>Concise llmstxt.org standard entry index for AI coding assistants (Claude Code, Cursor, Gemini, Copilot).</p></a>
  <a class="card" href="llms-full.txt"><h3>llms-full.txt</h3><p>Full single-file LLM context bundle combining all 8 guides, 22 crates, 20 RL trainers, and Hub rules.</p></a>
  <a class="card" href="synop-api-catalog.json"><h3>synop-api-catalog.json</h3><p>Zero-drift JSON catalog directly extracted from source: {s['ffi_c99_symbols']:,} FFI symbols, {s['ffi_fixed_pods']} PODs, {s['core_ops']} core ops, {s['translate_rewrite_ops']} rewrite rules.</p></a>
  <a class="card" href="synop-rag-chunks.jsonl"><h3>synop-rag-chunks.jsonl</h3><p>Pre-chunked section JSONL dataset ready for vector databases and local RAG retrieval.</p></a>
</div>
"""
    return render_shell(title="Home", body_html=body, active_key="home", base="", wide=True)


def build_api_explorer_page(catalog: dict[str, Any]) -> str:
    s = catalog["summary"]
    body = f"""
<h1>Interactive API, FFI &amp; Hub Explorer</h1>
<p>Live, zero-drift index extracted directly from SynOP's Rust workspace, <code>synop-opschema</code> SSOT, C99 FFI headers, RL trainer registry, and <code>synop-translate</code> RewriteRegistry.</p>

<div class="explorer-bar">
  <select id="exp-kind">
    <option value="ffi_symbols">C99 FFI Symbols ({s['ffi_c99_symbols']:,})</option>
    <option value="ffi_pods">Fixed-Layout PODs ({s['ffi_fixed_pods']})</option>
    <option value="crates">Workspace Crates ({s['workspace_crates']})</option>
    <option value="core_ops">SSOT Core Ops ({s['core_ops']})</option>
    <option value="rl_trainers">Live RL Trainers ({s['live_rl_trainers']})</option>
    <option value="rewrite_ops">Hub Rewrite Ops ({s['translate_rewrite_ops']})</option>
  </select>
  <input id="exp-query" type="search" placeholder="Filter by symbol, crate, header, module, or op name..." />
  <span id="exp-count" class="pill">Loading...</span>
</div>

<div class="table-wrap">
  <table id="exp-table">
    <thead id="exp-head"></thead>
    <tbody id="exp-body"></tbody>
  </table>
</div>
"""
    script = """<script>
(async function () {
  const kindEl = document.getElementById("exp-kind");
  const queryEl = document.getElementById("exp-query");
  const headEl = document.getElementById("exp-head");
  const bodyEl = document.getElementById("exp-body");
  const countEl = document.getElementById("exp-count");
  const resp = await fetch("synop-api-catalog.json");
  const cat = await resp.json();

  function render() {
    const kind = kindEl.value;
    const q = queryEl.value.trim().toLowerCase();
    let cols = [], rows = [];
    if (kind === "ffi_symbols") {
      cols = ["C99 Symbol", "Module", "Header"];
      rows = cat.ffi_symbols
        .filter((x) => !q || (x.symbol + " " + x.module + " " + x.header).toLowerCase().includes(q))
        .map((x) => [`<code>${x.symbol}</code>`, `<span class="pill">${x.module}</span>`, `<code>${x.header}</code>`]);
    } else if (kind === "ffi_pods") {
      cols = ["POD Struct", "Exact Size (Bytes)", "Module", "Header"];
      rows = cat.ffi_pods
        .filter((x) => !q || (x.name + " " + x.module + " " + x.header).toLowerCase().includes(q))
        .map((x) => [`<code>${x.name}</code>`, `${x.size_bytes} B`, `<span class="pill">${x.module}</span>`, `<code>${x.header}</code>`]);
    } else if (kind === "crates") {
      cols = ["Crate", "Path", "Safety", "Internal Dependencies", "Description"];
      rows = cat.crates
        .filter((x) => !q || (x.name + " " + x.description + " " + x.path).toLowerCase().includes(q))
        .map((x) => [
          `<code>${x.name}</code>`,
          `<code>${x.path}</code>`,
          x.forbids_unsafe ? '<span class="pill">forbid(unsafe)</span>' : "audited-boundary",
          x.internal_deps.map((d) => `<code>${d}</code>`).join(" ") || "—",
          x.description || "—"
        ]);
    } else if (kind === "core_ops") {
      cols = ["OpCode", "Hex", "Decimal"];
      rows = cat.core_ops
        .filter((x) => !q || x.name.toLowerCase().includes(q))
        .map((x) => [`<code>${x.name}</code>`, `<code>${x.hex}</code>`, String(x.opcode)]);
    } else if (kind === "rl_trainers") {
      cols = ["Trainer", "Family"];
      rows = cat.rl_trainers
        .filter((x) => !q || (x.name + " " + x.family).toLowerCase().includes(q))
        .map((x) => [`<code>${x.name}</code>`, `<span class="pill">${x.family}</span>`]);
    } else if (kind === "rewrite_ops") {
      cols = ["Canonical Hub Key", "Rust Variant", "Category"];
      rows = cat.translate.rewrite_ops
        .filter((x) => !q || (x.canonical_key + " " + x.variant + " " + x.category).toLowerCase().includes(q))
        .map((x) => [`<code>${x.canonical_key}</code>`, `<code>${x.variant}</code>`, `<span class="pill">${x.category}</span>`]);
    }

    const limit = 250;
    countEl.textContent = rows.length > limit ? `Showing ${limit} of ${rows.length}` : `${rows.length} items`;
    headEl.innerHTML = "<tr>" + cols.map((c) => `<th>${c}</th>`).join("") + "</tr>";
    bodyEl.innerHTML = rows.slice(0, limit).map((r) => "<tr>" + r.map((c) => `<td>${c}</td>`).join("") + "</tr>").join("");
  }

  kindEl.addEventListener("change", render);
  queryEl.addEventListener("input", render);
  render();
})();
</script>"""
    return render_shell(
        title="API & FFI Explorer",
        body_html=body,
        active_key="api-explorer",
        base="",
        wide=True,
        extra_scripts=script,
    )


def build_ai_docs_page(catalog: dict[str, Any], chunk_count: int) -> str:
    s = catalog["summary"]
    body = f"""
<h1>AI Agent &amp; LLM Documentation Hub</h1>
<p>SynOP publishes first-class, machine-readable documentation artifacts alongside the human developer portal so coding agents, IDE assistants, and RAG pipelines always consume exact, zero-drift API contracts.</p>

<div class="table-wrap">
<table>
  <thead><tr><th>Artifact</th><th>Standard / Format</th><th>Contents</th><th>Direct Download</th></tr></thead>
  <tbody>
    <tr><td><code>llms.txt</code></td><td><a href="https://llmstxt.org" target="_blank" rel="noopener">llmstxt.org</a></td><td>Concise top-level index of SynOP architecture, metrics, and guide URLs</td><td><a href="llms.txt">Open llms.txt</a></td></tr>
    <tr><td><code>llms-full.txt</code></td><td>Plain Markdown Context</td><td>Complete single-file context combining all 8 guides, 22 crates, 20 RL trainers &amp; 58 Hub rewrite rules</td><td><a href="llms-full.txt">Open llms-full.txt</a></td></tr>
    <tr><td><code>synop-api-catalog.json</code></td><td>Strict RFC 8259 JSON</td><td>Live source-extracted inventory: {s['ffi_c99_symbols']:,} C99 FFI symbols, {s['ffi_fixed_pods']} PODs, {s['core_ops']} core ops, {s['workspace_crates']} crates</td><td><a href="synop-api-catalog.json">Open JSON Catalog</a></td></tr>
    <tr><td><code>synop-rag-chunks.jsonl</code></td><td>JSON Lines (RAG)</td><td>{chunk_count} pre-chunked documentation sections with stable anchor URLs &amp; token counts</td><td><a href="synop-rag-chunks.jsonl">Open RAG JSONL</a></td></tr>
    <tr><td><code>SynOP-Handbook.html</code></td><td>Offline Standalone HTML</td><td>Self-contained printable reference handbook (Save as PDF via browser print)</td><td><a href="SynOP-Handbook.html">Open Handbook</a></td></tr>
  </tbody>
</table>
</div>

<h2>Using SynOP Docs with AI Coding Agents</h2>
<div class="code-block"><div class="code-bar"><span>bash</span><button class="copy-btn" data-copy type="button">Copy</button></div><pre><code># 1. Point Claude Code / Cursor / Gemini / Copilot at the llms.txt entrypoint:
curl -s {SITE_BASE_URL}/llms.txt

# 2. Query exact FFI symbols or POD byte sizes programmatically (zero hallucination):
python3 -c 'import json; cat = json.load(open("docs/dist/synop-api-catalog.json")); print(cat["summary"])'

# 3. Rebuild all developer &amp; AI docs directly from source after any code change:
python3 scripts/build_docs.py</code></pre></div>
"""
    return render_shell(title="AI & LLM Docs", body_html=body, active_key="ai-docs", base="", wide=True)


def build_architecture_page(catalog: dict[str, Any]) -> str:
    s = catalog["summary"]
    rows = "\n".join(
        f'<tr><td><code>{html.escape(d["file"])}</code></td><td>{html.escape(d["title"])}</td>'
        f'<td><a href="{REPO_URL}/blob/main/{html.escape(d["path"])}" target="_blank" rel="noopener">View Spec on GitHub</a></td></tr>'
        for d in catalog["architecture_specs"]
    )
    body = f"""
<h1>Formal UML Architecture &amp; Diagrams</h1>
<p>SynOP maintains <strong>{s['architecture_specs']} formal architecture specification documents</strong> and <strong>{s['rendered_uml_diagrams']} rendered PlantUML diagrams</strong> covering Architecture Overviews, Deployment (13 views), Component (22 views), Object (64 atomic runtime snapshots), Sequence (62 protocols), and Class (206 source-module views).</p>

<div class="table-wrap">
<table>
  <thead><tr><th>Specification</th><th>Title</th><th>Source</th></tr></thead>
  <tbody>{rows}</tbody>
</table>
</div>
"""
    return render_shell(title="Architecture", body_html=body, active_key="architecture", base="", wide=True)


def build_offline_handbook(catalog: dict[str, Any], guide_html_sections: list[tuple[str, str]]) -> str:
    s = catalog["summary"]
    toc_links = "\n".join(
        f'<li><a href="#guide-{slug}">{html.escape(title)}</a></li>'
        for slug, title, _ in GUIDE_META
    )
    crate_rows = "\n".join(
        f'<tr><td><code>{html.escape(c["name"])}</code></td><td><code>{html.escape(c["path"])}</code></td>'
        f'<td>{"forbid(unsafe)" if c["forbids_unsafe"] else "audited"}</td><td>{html.escape(c["description"])}</td></tr>'
        for c in catalog["crates"]
    )
    pod_rows = "\n".join(
        f'<tr><td><code>{html.escape(p["name"])}</code></td><td>{p["size_bytes"]} B</td><td><code>{html.escape(p["header"])}</code></td></tr>'
        for p in catalog["ffi_pods"]
    )
    sections_html = "\n".join(
        f'<section id="guide-{slug}" class="chapter">{inner}</section>'
        for slug, inner in guide_html_sections
    )
    return f"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>SynOP Complete Reference Handbook</title>
  <style>
    {SITE_CSS}
    body {{ max-width: 980px; margin: 0 auto; padding: 2rem 2.2rem 4rem; }}
    .chapter {{ margin-top: 3rem; padding-top: 1.5rem; border-top: 2px solid var(--border); }}
    @media print {{
      body {{ padding: 0; font-size: 11pt; }}
      .chapter {{ page-break-before: always; border-top: none; }}
      .copy-btn {{ display: none; }}
    }}
  </style>
</head>
<body>
  <header class="hero">
    <h1>SynOP Complete Reference Handbook</h1>
    <p>Self-contained offline developer &amp; architecture manual (browser Print &rarr; Save as PDF supported). Generated UTC: {catalog['generated_utc']}.</p>
    <p><strong>{s['workspace_crates']} Crates</strong> &middot; <strong>{s['ffi_c99_symbols']:,} C99 FFI Symbols</strong> &middot; <strong>{s['ffi_fixed_pods']} Fixed-Layout PODs</strong> &middot; <strong>{s['live_rl_trainers']} Live RL Trainers</strong> &middot; <strong>{s['translate_dialects']} Transpiler Targets</strong> &middot; <strong>{s['core_ops']} Core Ops</strong></p>
  </header>

  <h2>Table of Contents</h2>
  <ol>{toc_links}<li><a href="#appendix-crates">Appendix A — 22 Workspace Crates</a></li><li><a href="#appendix-pods">Appendix B — {s['ffi_fixed_pods']} Fixed-Layout FFI PODs</a></li></ol>

  {sections_html}

  <section id="appendix-crates" class="chapter">
    <h1>Appendix A — 22 Workspace Crates</h1>
    <div class="table-wrap"><table><thead><tr><th>Crate</th><th>Path</th><th>Safety</th><th>Description</th></tr></thead><tbody>{crate_rows}</tbody></table></div>
  </section>

  <section id="appendix-pods" class="chapter">
    <h1>Appendix B — {s['ffi_fixed_pods']} Fixed-Layout C99 FFI PODs</h1>
    <div class="table-wrap"><table><thead><tr><th>POD Struct</th><th>Size</th><th>Header</th></tr></thead><tbody>{pod_rows}</tbody></table></div>
  </section>
</body>
</html>
"""


# ============================================================================
# 5. Main Orchestrator
# ============================================================================

def build_all() -> dict[str, Any]:
    catalog = build_api_catalog()

    # Clean & prepare output directories
    if SITE_DIR.exists():
        shutil.rmtree(SITE_DIR)
    (SITE_DIR / "assets").mkdir(parents=True, exist_ok=True)
    (SITE_DIR / "guides").mkdir(parents=True, exist_ok=True)
    DIST_DIR.mkdir(parents=True, exist_ok=True)

    (SITE_DIR / "assets" / "style.css").write_text(SITE_CSS, encoding="utf-8")
    (SITE_DIR / "assets" / "app.js").write_text(SITE_JS, encoding="utf-8")
    (SITE_DIR / ".nojekyll").write_text("", encoding="utf-8")

    # Render all 8 guides + collect RAG chunks & search index
    search_index: list[dict[str, str]] = []
    rag_chunks: list[dict[str, Any]] = []
    handbook_sections: list[tuple[str, str]] = []

    for idx, (slug, title, desc) in enumerate(GUIDE_META):
        md_path = GUIDES_DIR / f"{slug}.md"
        md_text = md_path.read_text(encoding="utf-8")
        body_html, toc = render_markdown(md_text, page_is_guide=True)
        handbook_sections.append((slug, body_html))

        prev_link = (
            f'<a href="{GUIDE_META[idx - 1][0]}.html">&larr; {html.escape(GUIDE_META[idx - 1][1])}</a>'
            if idx > 0
            else "<span></span>"
        )
        next_link = (
            f'<a href="{GUIDE_META[idx + 1][0]}.html">{html.escape(GUIDE_META[idx + 1][1])} &rarr;</a>'
            if idx + 1 < len(GUIDE_META)
            else '<a href="../api-explorer.html">Interactive API Explorer &rarr;</a>'
        )
        full_body = body_html + f'<nav class="pager">{prev_link}{next_link}</nav>'
        page_html = render_shell(
            title=title,
            body_html=full_body,
            active_key=slug,
            base="../",
            toc=toc,
            wide=False,
        )
        (SITE_DIR / "guides" / f"{slug}.html").write_text(page_html, encoding="utf-8")

        chunks = chunk_markdown_for_rag(slug, f"{SITE_BASE_URL}/guides/{slug}.html", md_text, ["guide", slug])
        rag_chunks.extend(chunks)
        for ch in chunks:
            plain = re.sub(r"[#*`>\[\]()]", " ", ch["content"])
            plain = re.sub(r"\s+", " ", plain).strip()
            search_index.append(
                {
                    "title": title,
                    "section": ch["section"],
                    "url": f"guides/{slug}.html#{slugify(ch['section'])}",
                    "excerpt": plain[:240],
                }
            )

    # Also index key catalog entries in search-index.json
    for t in catalog["rl_trainers"]:
        search_index.append(
            {
                "title": f"RL Trainer: {t['name']}",
                "section": f"family={t['family']}",
                "url": "api-explorer.html",
                "excerpt": f"Live universal RL trainer {t['name']} in family {t['family']} with 6-language callback bridge parity.",
            }
        )
    for c in catalog["crates"]:
        search_index.append(
            {
                "title": f"Crate: {c['name']}",
                "section": c["path"],
                "url": "api-explorer.html",
                "excerpt": c["description"] or f"SynOP workspace crate {c['name']}.",
            }
        )

    # Write AI-readable standard artifacts (both repo/dist and site root)
    llms_txt = generate_llms_txt(catalog)
    llms_full_txt = generate_llms_full_txt(catalog)
    catalog_json = json.dumps(catalog, indent=2) + "\n"
    rag_jsonl = "\n".join(json.dumps(ch, ensure_ascii=False) for ch in rag_chunks) + "\n"
    handbook_html = build_offline_handbook(catalog, handbook_sections)

    (REPO_ROOT / "llms.txt").write_text(llms_txt, encoding="utf-8")
    (REPO_ROOT / "llms-full.txt").write_text(llms_full_txt, encoding="utf-8")
    (DIST_DIR / "synop-api-catalog.json").write_text(catalog_json, encoding="utf-8")
    (DIST_DIR / "synop-rag-chunks.jsonl").write_text(rag_jsonl, encoding="utf-8")
    (DIST_DIR / "SynOP-Handbook.html").write_text(handbook_html, encoding="utf-8")

    # Mirror machine artifacts into docs/site/ for GitHub Pages single-origin serving
    (SITE_DIR / "llms.txt").write_text(llms_txt, encoding="utf-8")
    (SITE_DIR / "llms-full.txt").write_text(llms_full_txt, encoding="utf-8")
    (SITE_DIR / "synop-api-catalog.json").write_text(catalog_json, encoding="utf-8")
    (SITE_DIR / "synop-rag-chunks.jsonl").write_text(rag_jsonl, encoding="utf-8")
    (SITE_DIR / "SynOP-Handbook.html").write_text(handbook_html, encoding="utf-8")
    (SITE_DIR / "search-index.json").write_text(json.dumps(search_index, ensure_ascii=False), encoding="utf-8")

    # Build top-level site pages
    (SITE_DIR / "index.html").write_text(build_index_page(catalog), encoding="utf-8")
    (SITE_DIR / "api-explorer.html").write_text(build_api_explorer_page(catalog), encoding="utf-8")
    (SITE_DIR / "ai-docs.html").write_text(build_ai_docs_page(catalog, len(rag_chunks)), encoding="utf-8")
    (SITE_DIR / "architecture.html").write_text(build_architecture_page(catalog), encoding="utf-8")

    return {
        "summary": catalog["summary"],
        "rag_chunks": len(rag_chunks),
        "search_entries": len(search_index),
        "site_files": len(list(SITE_DIR.rglob("*"))),
    }


def verify_built_site() -> None:
    """Validates generated JSON/JSONL syntax and checks that every local href in `docs/site/*.html` resolves."""
    json.loads((DIST_DIR / "synop-api-catalog.json").read_text(encoding="utf-8"))
    json.loads((SITE_DIR / "search-index.json").read_text(encoding="utf-8"))
    for idx, line in enumerate((DIST_DIR / "synop-rag-chunks.jsonl").read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            json.loads(line)

    broken: list[tuple[str, str]] = []
    for html_file in sorted(SITE_DIR.rglob("*.html")):
        if html_file.name == "SynOP-Handbook.html":
            continue
        text = html_file.read_text(encoding="utf-8")
        for m in re.finditer(r'href="([^"]+)"', text):
            href = m.group(1)
            if href.startswith(("http://", "https://", "mailto:", "#")) or "rustdoc/" in href:
                continue
            rel = href.split("#", 1)[0]
            if not rel:
                continue
            target = (html_file.parent / rel).resolve()
            if not target.exists():
                broken.append((str(html_file.relative_to(SITE_DIR)), href))
    if broken:
        raise RuntimeError(f"Broken internal links in docs/site: {broken[:10]}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build SynOP Developer Docs Site & AI Document Suite")
    parser.add_argument("--verify", action="store_true", help="Verify generated artifacts and links after build")
    args = parser.parse_args()

    stats = build_all()
    if args.verify:
        verify_built_site()
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
