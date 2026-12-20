#!/usr/bin/env python3
"""Automated C99 Fixed-Layout POD Schema Extractor & Explorer Page Builder (179 PODs).

Extracts every `typedef struct { ... } Synop*;` definition directly from `cpp/include/synop/synop_c*.h`,
cross-references exact byte sizes from `build_api_catalog()` (`ffi_pods`), computes approximate C99
field offsets & alignments (LP64 x86_64/arm64 rules), and renders a searchable, grouped reference page
at `/reference/ffi-pods.html` (and `/<lang>/reference/ffi-pods.html`).
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any


POD_UI: dict[str, dict[str, str]] = {
    "en": {
        "title": "179 Fixed-Layout C99 FFI PODs (Fields & Sizes)",
        "nav": "179 FFI POD Schemas",
        "desc": "Live-extracted C99 `#[repr(C)]` struct fields, types, exact verified byte sizes, and headers backing C++20, Unreal Engine 5, C#/Unity IL2CPP, Java 23 Panama FFM, Android, and iOS.",
        "filter_ph": "Filter POD name, field name, type, or header...",
        "all_hdrs": "All Headers",
        "col_pod": "POD Struct",
        "col_size": "Exact Size",
        "col_header": "C99 Header",
        "col_fields": "Fields (LP64 Approx. Offset)",
        "note": "Exact total byte sizes come from compile-time `size_of` / `_Static_assert` checks in Rust, C99, C#, and Java 23. Individual field offsets shown follow standard LP64 C99 alignment rules.",
    },
    "ko": {
        "title": "179개 고정 레이아웃 C99 FFI POD (필드 · 크기 명세)",
        "nav": "179 FFI POD 명세",
        "desc": "C++20 · Unreal Engine 5 · C#/Unity IL2CPP · Java 23 Panama FFM · Android · iOS가 공유하는 179개 `#[repr(C)]` 구조체의 실제 필드, 타입, 검증된 바이트 크기 및 헤더를 자동 추출한 명세서입니다.",
        "filter_ph": "POD 구조체명, 필드명, 타입, 헤더 검색...",
        "all_hdrs": "전체 헤더",
        "col_pod": "POD 구조체",
        "col_size": "검증 크기",
        "col_header": "C99 헤더",
        "col_fields": "필드 목록 (LP64 예상 오프셋)",
        "note": "전체 바이트 크기는 Rust `size_of` · C99 `_Static_assert` · C# · Java 23 컴파일 타임 단언에서 추출한 정확값입니다. 개별 필드 오프셋은 표준 LP64 C99 정렬 규칙 기준 근사값입니다.",
    },
}


def _c_type_size_align(c_type: str) -> tuple[int, int]:
    t = re.sub(r"\bconst\b|\bvolatile\b|\bstruct\b", "", c_type).strip()
    if "*" in t:
        return 8, 8
    prim = {
        "uint8_t": (1, 1), "int8_t": (1, 1), "char": (1, 1), "bool": (1, 1), "_Bool": (1, 1),
        "uint16_t": (2, 2), "int16_t": (2, 2),
        "uint32_t": (4, 4), "int32_t": (4, 4), "float": (4, 4), "SynopStatus": (4, 4),
        "uint64_t": (8, 8), "int64_t": (8, 8), "double": (8, 8), "size_t": (8, 8), "uintptr_t": (8, 8), "intptr_t": (8, 8),
    }
    if t in prim:
        return prim[t]
    return 4, 4


def _parse_field_line(raw: str) -> dict[str, Any] | None:
    s = re.sub(r"//.*", "", raw).strip().rstrip(";").strip()
    if not s or s.startswith("/*"):
        return None
    m = re.match(r"^(.+?)\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s*\[([^\]]+)\])?$", s)
    if not m:
        return {"raw": s, "type": "", "name": s, "array": "", "size": 0, "align": 1}
    ctype, fname, arr = m.group(1).strip(), m.group(2).strip(), (m.group(3) or "").strip()
    base_sz, align = _c_type_size_align(ctype)
    count = 1
    if arr:
        try:
            count = int(arr, 0)
        except ValueError:
            count = 1
    return {"raw": s, "type": ctype, "name": fname, "array": arr, "size": base_sz * count, "align": align}


def extract_pod_schemas(repo_root: Path, catalog: dict[str, Any]) -> list[dict[str, Any]]:
    """Extracts all `typedef struct { ... } Synop*;` definitions and joins verified sizes from catalog."""
    size_lookup: dict[str, int] = {}
    for p in catalog.get("ffi_pods", []):
        size_lookup[p["name"]] = int(p["size_bytes"])

    schemas: list[dict[str, Any]] = []
    seen: set[str] = set()
    hdr_dir = repo_root / "cpp" / "include" / "synop"
    for hdr in sorted(hdr_dir.glob("synop_c*.h")):
        txt = hdr.read_text(encoding="utf-8", errors="ignore")
        for m in re.finditer(r"typedef\s+struct(?:\s+\w+)?\s*\{([^}]*)\}\s*(Synop[A-Za-z0-9_]+)\s*;", txt, re.S):
            body, name = m.group(1), m.group(2)
            if name in seen:
                continue
            seen.add(name)
            fields: list[dict[str, Any]] = []
            offset = 0
            max_align = 1
            for ln in body.splitlines():
                fl = _parse_field_line(ln)
                if not fl:
                    continue
                al = max(1, fl["align"])
                if offset % al != 0:
                    offset += al - (offset % al)
                fl["offset"] = offset
                offset += fl["size"]
                max_align = max(max_align, al)
                fields.append(fl)
            exact_size = size_lookup.get(name, 0)
            if exact_size == 0 and offset > 0:
                rem = offset % max_align
                exact_size = offset + (max_align - rem if rem else 0)
            schemas.append({
                "name": name,
                "header": hdr.name,
                "module": hdr.stem.replace("synop_c_", "").replace("synop_c", "core"),
                "size_bytes": exact_size,
                "verified_size": name in size_lookup,
                "field_count": len(fields),
                "fields": fields,
            })
    schemas.sort(key=lambda x: (x["header"], x["name"]))
    return schemas


def build_pods_page(
    lang: str,
    pod_schemas: list[dict[str, Any]],
    root_base: str,
) -> tuple[str, str]:
    ui = POD_UI.get(lang, POD_UI["en"])
    hdrs = sorted(set(p["header"] for p in pod_schemas))
    hdr_opts = [f'<option value="all">{html.escape(ui["all_hdrs"])} ({len(pod_schemas)})</option>']
    for h in hdrs:
        cnt = sum(1 for p in pod_schemas if p["header"] == h)
        hdr_opts.append(f'<option value="{html.escape(h)}">{html.escape(h)} ({cnt})</option>')

    body = f"""
<div class="ref-top-links">
  <a href="index.html">&larr; API &amp; Command Reference</a>
  <a class="pill pill-accent" href="../concepts/c99-abi-firewall-and-pod-verification.html">C99 ABI Firewall Primer &rarr;</a>
</div>
<h1>{html.escape(ui["title"])}</h1>
<p>{html.escape(ui["desc"])}</p>
<blockquote class="callout"><p>{html.escape(ui["note"])}</p></blockquote>

<div class="explorer-bar">
  <select id="pod-hdr">{"".join(hdr_opts)}</select>
  <input id="pod-q" type="search" placeholder="{html.escape(ui["filter_ph"])}" />
  <span id="pod-count" class="pill pill-accent">{len(pod_schemas)} PODs</span>
</div>

<div id="pod-list" class="pod-list"></div>
"""
    script = f"""<script>
(async function () {{
  const hdrEl = document.getElementById("pod-hdr");
  const qEl = document.getElementById("pod-q");
  const cntEl = document.getElementById("pod-count");
  const listEl = document.getElementById("pod-list");
  const resp = await fetch("{root_base}synop-pods-schema.json");
  const pods = await resp.json();

  function esc(s) {{
    return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
  }}

  function render() {{
    const h = hdrEl.value;
    const q = qEl.value.trim().toLowerCase();
    const filtered = pods.filter((p) => {{
      if (h !== "all" && p.header !== h) return false;
      if (!q) return true;
      const ftxt = p.fields.map((f) => f.name + " " + f.type).join(" ");
      return (p.name + " " + p.header + " " + p.module + " " + ftxt).toLowerCase().includes(q);
    }});
    cntEl.textContent = filtered.length + " PODs";
    listEl.innerHTML = filtered.map((p) => {{
      const rows = p.fields.map((f) => {{
        const arr = f.array ? `[${{esc(f.array)}}]` : "";
        return `<tr><td><code>+${{f.offset}}B</code></td><td><code>${{esc(f.name)}}${{arr}}</code></td><td><code>${{esc(f.type || f.raw)}}</code></td></tr>`;
      }}).join("");
      const badge = p.verified_size ? `<span class="pill pill-teal">${{p.size_bytes}} B verified</span>` : `<span class="pill">${{p.size_bytes}} B</span>`;
      return `<details class="ref-fold pod-card">
        <summary>
          <span class="pod-sum-left"><code>${{esc(p.name)}}</code> <span class="pill">${{esc(p.header)}}</span></span>
          <span class="pod-sum-right">${{badge}} <span class="pill">${{p.field_count}} fields</span></span>
        </summary>
        <div class="ref-fold-body">
          <div class="table-wrap"><table><thead><tr><th>Offset</th><th>Field</th><th>C99 Type</th></tr></thead><tbody>${{rows}}</tbody></table></div>
        </div>
      </details>`;
    }}).join("");
  }}

  hdrEl.addEventListener("change", render);
  qEl.addEventListener("input", render);
  render();
}})();
</script>"""
    return body, script
