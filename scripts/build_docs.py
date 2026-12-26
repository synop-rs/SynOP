#!/usr/bin/env python3
"""SynOP Multi-Language Developer Docs Site & AI Document Generator (Zero-Drift, Zero-Dep).

Generates BOTH:
1. Interactive 6-Language Developer Docs Website (`docs/site/` — GitHub Pages & local-ready):
   - Locales: English (root `/`), Korean (`/ko/`), French (`/fr/`), German (`/de/`),
     Spanish (`/es/`), and Simplified Chinese (`/zh/`)
   - Refined Rust-Copper + Carbon + Warm-Alabaster editorial theme (zero purple!),
     dark/light mode toggle, seamless cross-page language switcher, Ctrl/Cmd+K per-locale
     instant search, interactive live-extracted API/FFI Explorer, Mermaid rendering, and
     embedded `SynOP_logo.png`.
2. AI-Readable & Offline Document Files:
   - `llms.txt` & `llms-full.txt` (repo root + `docs/site/`, llmstxt.org standard)
   - `docs/dist/synop-api-catalog.json` (+ `docs/site/`, live-extracted from Cargo/C99/Rust sources)
   - `docs/dist/synop-rag-chunks.jsonl` (+ `docs/site/`, section-level RAG chunks)
   - `docs/dist/SynOP-Handbook.html` (+ per-locale printable offline handbooks)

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
import unicodedata
import xml.etree.ElementTree as ET
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import docs_reference
import docs_specs
import docs_pods

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "docs"
GUIDES_DIR = DOCS_DIR / "guides"
I18N_DIR = DOCS_DIR / "i18n"
ARCH_DIR = DOCS_DIR / "architecture"
SITE_DIR = DOCS_DIR / "site"
DIST_DIR = DOCS_DIR / "dist"

SITE_BASE_URL = "https://synop-rs.github.io/SynOP"
REPO_URL = "https://github.com/synop-rs/SynOP"

LOCALES: list[tuple[str, str, str]] = [
    ("en", "EN", "English"),
    ("ko", "KO", "한국어"),
    ("fr", "FR", "Français"),
    ("de", "DE", "Deutsch"),
    ("es", "ES", "Español"),
    ("zh", "ZH", "中文"),
]

EN_UI: dict[str, Any] = {
    "lang": "en",
    "native_name": "English",
    "site_tagline": "Pure Rust Multi-Hardware Deep Learning, Serving, Universal RL & Central Hub Transpiler",
    "nav_home": "Home",
    "nav_guides": "Guides",
    "nav_api": "API Explorer",
    "nav_arch": "Architecture",
    "nav_ai": "AI / llms.txt",
    "nav_rustdoc": "Rustdoc",
    "sidebar_overview": "Overview",
    "sidebar_manual": "Developer Manual",
    "sidebar_downloads": "Downloads & Reference",
    "toc_title": "On This Page",
    "search_btn": "Search",
    "search_placeholder": "Search guides, APIs, FFI symbols, RL trainers...",
    "search_empty": "Type to search guides, APIs, FFI symbols, RL trainers, or transpiler rules...",
    "search_no_hits": "No matches found.",
    "theme_btn": "Theme",
    "copy_btn": "Copy",
    "copied_btn": "Copied",
    "hero_title": "SynOP Developer & AI Documentation",
    "hero_desc": (
        "Pure Rust-native multi-hardware (CPU / GPU / TPU / NPU) deep learning, serving, "
        "universal RL, calibrated System-1 decisions, deep diagnostics, and cross-framework central-hub transpilation — "
        "engineered for compile-time NULL / NaN / Inf elimination and 100% 7-language parity."
    ),
    "cta_start": "Get Started",
    "cta_api": "Interactive API Explorer",
    "cta_ai": "AI / llms.txt Hub",
    "cta_handbook": "Offline Handbook (PDF)",
    "stat_crates": "Workspace Crates",
    "stat_ffi": "Pure C99 FFI Symbols",
    "stat_pods": "Fixed-Layout PODs",
    "stat_rl": "Live RL & Post-Training Trainers",
    "stat_dialects": "Transpiler Dialects",
    "stat_ops": "SSOT Core Ops",
    "sec_quickstart": "Quickstart Across 7 Languages",
    "sec_manual": "Developer Manual (10 Guides)",
    "sec_ai": "AI-Readable & Machine-Consumable Documents",
    "api_title": "Interactive API, FFI & Hub Explorer",
    "api_desc": (
        "Live, zero-drift index extracted directly from SynOP's Rust workspace, synop-opschema SSOT, "
        "C99 FFI headers, RL trainer registry, and synop-translate RewriteRegistry."
    ),
    "api_filter_placeholder": "Filter by symbol, crate, header, module, or op name...",
    "ai_title": "AI Agent & LLM Documentation Hub",
    "ai_desc": (
        "SynOP publishes first-class, machine-readable documentation artifacts alongside the developer "
        "portal so coding agents, IDE assistants, and RAG pipelines consume exact, zero-drift contracts."
    ),
    "arch_title": "Formal UML Architecture & Diagrams",
    "arch_desc": (
        "Formal architecture specification documents and rendered PlantUML diagrams covering "
        "Deployment, Component, Object, Sequence, and Class views."
    ),
    "guides": [
        {
            "slug": "01-getting-started",
            "title": "01. Getting Started & Build Matrix",
            "desc": "Toolchains, quickstarts, build & test commands across 7 host languages",
        },
        {
            "slug": "02-safety-and-numeric-integrity",
            "title": "02. Safety & Numeric Integrity",
            "desc": "Compile-time NULL/NaN/Inf elimination, TypedTensor<S>, VerifiedGrads",
        },
        {
            "slug": "03-core-stack-compute-nn-domains",
            "title": "03. Core Stack: HAL, Compute & Domains",
            "desc": "13-row OS PAL, FlashAttn 1-4, Quant, FSDP2, Autograd, NN, SNN, GNN, Vision, Audio, 3D",
        },
        {
            "slug": "04-models-and-serving",
            "title": "04. Models & High-Throughput Serving",
            "desc": "31+ model families, tokenizers, Paged KV, Prefix Radix Cache, Multi-LoRA, Speculative Decoding",
        },
        {
            "slug": "05-universal-rl-and-post-training",
            "title": "05. Universal RL & Post-Training",
            "desc": "31 live post-training & RL trainers (15 RL + 11 Distill/Direct-Reward + 4 Alignment + 1 SFT: RLVR, CascadeRL, GRPO-Guard, MeanFlow, Shortcut/SCFM, ASR Consistency, CausVid, ReinFlow, FQL, RLCD & Depth Distillation)",
        },
        {
            "slug": "06-deep-diagnostics-suite",
            "title": "06. Deep Diagnostics Suite",
            "desc": "JacobianLens SVD/Hutchinson, 4-mode GradientChecker, NormChecker, SVG-HTML DiagnosticsSuite",
        },
        {
            "slug": "07-synop-central-hub-transpiler",
            "title": "07. SynOP Central Hub Transpiler",
            "desc": "Hub-and-Spoke N->SynOP->N transpiler, 20 HF families, WeightTranslator & Hybrid AST SourceRewriter",
        },
        {
            "slug": "08-polyglot-interop-and-engines",
            "title": "08. Polyglot Interop & Engines",
            "desc": "C99/C++20, Unreal Engine 5.3+, C#/Unity IL2CPP UPM, Java 23 Panama FFM, KMP, Go cgo, Android AAR & iOS",
        },
        {
            "slug": "09-what-is-hal-and-hardware-abstraction",
            "title": "09. What Is HAL? Hardware Abstraction Layer",
            "desc": "Runtime dlopen OS PAL, zero-NULL DeviceBacking, CPU/CUDA/ROCm/Metal/Vulkan/TPU & OOT NPU",
        },
        {
            "slug": "10-model-io-hf-acceleration-and-benchmarks",
            "title": "10. Model I/O (GGUF/Safetensors), HF Accelerate & Benchmarks",
            "desc": "GGUF & Safetensors primary I/O (with .pt/.pth/.bin/.h5 import), synop.accelerate, accel(), 470+ PyTorch APIs & 7-Gen HW",
        },
    ],
}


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


EXTRA_CONCEPTS_META: list[dict[str, Any]] = [
    {
        "slug": "cutlass-cute-evt-and-subcubic-llm",
        "titles": {
            "en": "Native CUTLASS 3.x Engine (CuTe + PVT/EVT) & SubCubic-LLM",
            "ko": "네이티브 CUTLASS 3.x 엔진(CuTe + PVT/EVT) 및 SubCubic-LLM",
            "fr": "Moteur CUTLASS 3.x natif (CuTe + PVT/EVT) & SubCubic-LLM",
            "de": "Native CUTLASS-3.x-Engine (CuTe + PVT/EVT) & SubCubic-LLM",
            "es": "Motor nativo CUTLASS 3.x (CuTe + PVT/EVT) y SubCubic-LLM",
            "zh": "原生 CUTLASS 3.x 引擎（CuTe + PVT/EVT）与 SubCubic-LLM",
        },
        "descs": {
            "en": "Pure-Rust CuTe Layout/Swizzle/TiledMMA/MainloopSchedule algebra, composable PVT/EVT visitor trees, NVRTC CUDA PTX shaders, and SubCubic-LLM (arXiv:2612.40290) Strassen–Winograd K1+6×K4 SwiGLU fusion, TP tile-interleaved AllReduce, and 4-state KV↔Iw dyadic controller.",
            "ko": "순수 Rust CuTe 레이아웃·스위즐·TiledMMA·MainloopSchedule 대수, 조립형 PVT/EVT 방문자 트리, NVRTC CUDA PTX 셰이더, 그리고 SubCubic-LLM(arXiv:2612.40290) Strassen–Winograd K1+6×K4 SwiGLU 퓨전·TP 타일 인터리빙 AllReduce·4-상태 KV↔Iw 이진 퇴거 컨트롤러.",
            "fr": "Algèbre CuTe Layout/Swizzle/TiledMMA en Rust pur, arbres visiteurs PVT/EVT composables, shaders PTX NVRTC et SubCubic-LLM (arXiv:2612.40290) : fusion Strassen–Winograd K1+6×K4 SwiGLU, AllReduce TP entrelacé et contrôleur dyadique KV↔Iw à 4 états.",
            "de": "Reine Rust-CuTe-Layout/Swizzle/TiledMMA-Algebra, komponierbare PVT/EVT-Visitor-Bäume, NVRTC-PTX-Shader sowie SubCubic-LLM (arXiv:2612.40290) mit Strassen–Winograd-K1+6×K4-SwiGLU-Fusion, verschachteltem TP-AllReduce und 4-Zustands-KV↔Iw-Dyadic-Controller.",
            "es": "Álgebra CuTe Layout/Swizzle/TiledMMA en Rust puro, árboles visitantes PVT/EVT componibles, shaders NVRTC PTX y SubCubic-LLM (arXiv:2612.40290) con fusión Strassen–Winograd K1+6×K4 SwiGLU, AllReduce TP intercalado y controlador diádico KV↔Iw de 4 estados.",
            "zh": "纯 Rust CuTe Layout/Swizzle/TiledMMA 代数、可组合 PVT/EVT 访问者树、NVRTC CUDA PTX 着色器，以及 SubCubic-LLM（arXiv:2612.40290）Strassen–Winograd K1+6×K4 SwiGLU 融合、TP 交错 AllReduce 与四状态 KV↔Iw 二分逐出控制器。",
        },
        "category": "dtype-opschema",
    },
    {
        "slug": "calibrated-decisions-and-rlcd",
        "titles": {
            "en": "Calibrated System-1 Decisions & RLCD",
            "ko": "보정된 System-1 의사결정과 RLCD",
            "fr": "Décisions calibrées Système-1 & RLCD",
            "de": "Kalibrierte System-1-Entscheidungen & RLCD",
            "es": "Decisiones calibradas Sistema-1 y RLCD",
            "zh": "校准 System-1 决策与 RLCD",
        },
        "descs": {
            "en": "Prefix-free CandidateSuffixTrie scoring, DecisionPrimitive, Newton-Raphson TemperatureScaler, EscalationPolicy gating, and Layer 6 proper-scoring RLCD.",
            "ko": "접두사 자유 CandidateSuffixTrie, DecisionPrimitive, 뉴턴-랩슨 TemperatureScaler, EscalationPolicy 게이트 및 레이어 6 적정 점수 규칙 RLCD.",
            "fr": "Trie sans préfixe CandidateSuffixTrie, DecisionPrimitive, TemperatureScaler Newton-Raphson, EscalationPolicy et RLCD.",
            "de": "Präfixfreier CandidateSuffixTrie, DecisionPrimitive, Newton-Raphson TemperatureScaler, EscalationPolicy und RLCD.",
            "es": "CandidateSuffixTrie libre de prefijos, DecisionPrimitive, TemperatureScaler Newton-Raphson, EscalationPolicy y RLCD.",
            "zh": "无前缀冲突 CandidateSuffixTrie、DecisionPrimitive、牛顿-拉夫逊 TemperatureScaler、EscalationPolicy 与第 6 层 RLCD。",
        },
        "category": "model-serve",
    },
    {
        "slug": "looped-models-and-dloop-acceleration",
        "titles": {
            "en": "Looped Models & DLoop Acceleration",
            "ko": "루프 모델 및 DLoop 가속 아키텍처",
            "fr": "Modèles bouclés & accélération DLoop",
            "de": "Looped-Modelle & DLoop-Beschleunigung",
            "es": "Modelos en bucle y aceleración DLoop",
            "zh": "循环模型与 DLoop 加速架构",
        },
        "descs": {
            "en": "CUDA L2 persistence pinning, Gated DeltaProduct (GDP) & AdaLN-RMSNorm kernels, NAVER DLoop confidence-gated drafting, LastLoop KV / CDB / LoopFold / LoopCache, Elastic Depth Distillation, and Dory 2.0.",
            "ko": "CUDA L2 영속 피닝, Gated DeltaProduct(GDP)·AdaLN-RMSNorm 커널, NAVER DLoop 신뢰도 게이트 추측 디코딩, LastLoop KV·CDB·LoopFold·LoopCache, 탄성 깊이 증류 및 Dory 2.0.",
            "fr": "Épinglage persistant L2 CUDA, noyaux Gated DeltaProduct (GDP) et AdaLN-RMSNorm, décodage spéculatif NAVER DLoop, KV LastLoop / CDB / LoopFold / LoopCache, distillation de profondeur élastique et Dory 2.0.",
            "de": "CUDA-L2-Persistenz-Pinning, Gated-DeltaProduct-(GDP)- & AdaLN-RMSNorm-Kernel, NAVER-DLoop-Drafting, LastLoop-KV / CDB / LoopFold / LoopCache, elastische Tiefendestillation und Dory 2.0.",
            "es": "Fijación persistente L2 CUDA, núcleos Gated DeltaProduct (GDP) y AdaLN-RMSNorm, decodificación especulativa NAVER DLoop, KV LastLoop / CDB / LoopFold / LoopCache, destilación elástica de profundidad y Dory 2.0.",
            "zh": "CUDA L2 持久驻留固定、Gated DeltaProduct (GDP) 与 AdaLN-RMSNorm 算子、NAVER DLoop 置信度门控草稿、LastLoop KV / CDB / LoopFold / LoopCache、弹性深度蒸馏与 Dory 2.0。",
        },
        "category": "model-serve",
    },
    {
        "slug": "multimodal-looped-diffusion-and-physical-ai",
        "titles": {
            "en": "Multimodal, Looped Diffusion, Intern-S2-Mobius & Physical AI",
            "ko": "멀티모달 · 루프 디퓨전 · Intern-S2-Mobius 및 피지컬 AI",
            "fr": "Multimodal, diffusion bouclée, Intern-S2-Mobius & IA physique",
            "de": "Multimodal, Looped Diffusion, Intern-S2-Mobius & Physical AI",
            "es": "Multimodal, difusión en bucle, Intern-S2-Mobius e IA física",
            "zh": "多模态、循环扩散、Intern-S2-Mobius 与具身物理 AI",
        },
        "descs": {
            "en": "6-domain framework across Image Diffusion (MeanFlow/SCFM/GRPO-Guard/TaylorSeer/Sage), Looped Diffusion, Intern-S2-Mobius (Shared FFN + ViR/HiCo/DvD/CascadeRL), Streaming ASR (TDT/Ergodic/DelayedStreams), Video/World (Radial/SVG2/FramePack/CausVid), and Physical AI (FAST DCT/RTC/Async Dual-System/V-JEPA 2/ReinFlow/FQL).",
            "ko": "이미지 디퓨전(MeanFlow·SCFM·GRPO-Guard·TaylorSeer·Sage), 루프 디퓨전, Intern-S2-Mobius(공유 FFN·ViR·HiCo·DvD·CascadeRL), 스트리밍 ASR(TDT·Ergodic·DelayedStreams), 비디오/월드모델(Radial·SVG2·FramePack·CausVid), 피지컬 AI(FAST DCT·RTC·비동기 듀얼시스템·V-JEPA 2·ReinFlow·FQL) 6대 영역 통합 아키텍처.",
            "fr": "Architecture unifiée sur 6 domaines : diffusion/flux (MeanFlow, SCFM, GRPO-Guard, Sage), diffusion bouclée, Intern-S2-Mobius (FFN partagé, ViR, HiCo, DvD, CascadeRL), ASR streaming (TDT, Ergodic), vidéo/monde (Radial, SVG2, FramePack, CausVid) et IA physique (FAST DCT, RTC, double système asynchrone, ReinFlow, FQL).",
            "de": "6-Domänen-Architektur für Bild-Diffusion (MeanFlow/SCFM/GRPO-Guard/Sage), Looped Diffusion, Intern-S2-Mobius (Shared FFN, ViR/HiCo/DvD/CascadeRL), Streaming-ASR (TDT/Ergodic), Video/World-Modelle (Radial/SVG2/FramePack/CausVid) und Physical AI (FAST DCT/RTC/Async Dual-System/ReinFlow/FQL).",
            "es": "Arquitectura unificada en 6 dominios: difusión/flujo (MeanFlow, SCFM, GRPO-Guard, Sage), difusión en bucle, Intern-S2-Mobius (FFN compartido, ViR/HiCo/DvD/CascadeRL), ASR en streaming (TDT/Ergodic), vídeo/mundo (Radial/SVG2/FramePack/CausVid) e IA física (FAST DCT/RTC/sistema dual asíncrono/ReinFlow/FQL).",
            "zh": "统一六大前沿领域架构：图像扩散与流匹配（MeanFlow/SCFM/GRPO-Guard/Sage）、循环扩散、Intern-S2-Mobius（共享 FFN/ViR/HiCo/DvD/CascadeRL）、流式语音识别（TDT/Ergodic/DelayedStreams）、视频与世界模型（Radial/SVG2/FramePack/CausVid）及物理 AI（FAST DCT/RTC/异步双系统/ReinFlow/FQL）。",
        },
        "category": "model-serve",
    },
    {
        "slug": "papers-research-catalog",
        "titles": {
            "en": "Research Paper-to-Object Encyclopedia (Master Catalog)",
            "ko": "연구 논문-구현 객체 레퍼런스 백과 (마스터 카탈로그)",
            "fr": "Encyclopédie Recherche-vers-Code (Catalogue maître)",
            "de": "Forschungs- & Implementierungs-Enzyklopädie (Hauptkatalog)",
            "es": "Enciclopedia de Artículos a Objetos (Catálogo maestro)",
            "zh": "研究论文与实现对象百科全书（总目录）",
        },
        "descs": {
            "en": "Master directory mapping 316 unique verified research papers and technical specs (365 volume citations) across 6 volumes onto 2,092 live Rust symbols, 7 host languages, and external SynOP-Serve.",
            "ko": "중복 제거 기준 316편의 검증 연구 논문·기술 명세(권별 365건 인용)를 6권 백과사전과 2,092개 라이브 Rust 심볼, 7개 호스트 언어 및 외부 SynOP-Serve에 매핑하는 마스터 카탈로그.",
            "fr": "Répertoire maître reliant 316 articles scientifiques et spécifications vérifiés (6 volumes) à 2 092 symboles Rust, 7 langages hôtes et SynOP-Serve.",
            "de": "Hauptverzeichnis für 316 verifizierte Forschungsarbeiten und Spezifikationen (6 Bände), abgebildet auf 2.092 Rust-Symbole, 7 Host-Sprachen und SynOP-Serve.",
            "es": "Directorio maestro que enlaza 316 artículos y especificaciones verificadas (6 volúmenes) con 2.092 símbolos Rust, 7 lenguajes y SynOP-Serve.",
            "zh": "总索引目录：将 6 卷共 316 篇去重验证论文与技术规范（365 卷次引用）精确映射到 2,092 个 Rust 符号、7 种宿主语言及外部 SynOP-Serve。",
        },
        "category": "nn-layers",
    },
    {
        "slug": "papers-attention-kv-and-sequence-mixing",
        "titles": {
            "en": "Papers Vol. 1: Attention, KV Compression & Sequence Mixing",
            "ko": "논문 백과 제1권: 어텐션, KV 압축 및 시퀀스 믹싱",
            "fr": "Articles Vol. 1 : Attention, compression KV & mixage séquentiel",
            "de": "Papers Bd. 1: Attention, KV-Kompression & Sequence Mixing",
            "es": "Artículos Vol. 1: Atención, compresión KV y mezcla de secuencias",
            "zh": "论文百科第 1 卷：注意力、KV 压缩与序列混合",
        },
        "descs": {
            "en": "66 verified papers mapped onto 250+ objects across FlashAttention 1–4, MLA/GQA/RoPE, NSA/DSA/Sage/Radial/SVG2, Paged/Radix/TurboQuant KV, Mamba-2/DeltaNet/RWKV-7/TTT, mHC/Engram/H-Net, MoE & SE(3) IPA.",
            "ko": "66편의 검증 논문을 FlashAttention 1–4, MLA/GQA/RoPE, NSA/DSA/Sage/Radial/SVG2, Paged/Radix/TurboQuant KV, Mamba-2/DeltaNet/RWKV-7/TTT, mHC/Engram/H-Net, MoE 및 SE(3) IPA의 250+ 객체에 매핑.",
            "fr": "66 articles vérifiés couvrant FlashAttention 1–4, MLA/GQA, NSA/Sage/Radial/SVG2, KV Paged/Radix/TurboQuant, Mamba-2/DeltaNet/RWKV-7/TTT, mHC/Engram/H-Net et MoE.",
            "de": "66 verifizierte Papers zu FlashAttention 1–4, MLA/GQA, NSA/Sage/Radial/SVG2, Paged/Radix/TurboQuant KV, Mamba-2/DeltaNet/RWKV-7/TTT, mHC/Engram/H-Net und MoE.",
            "es": "66 artículos verificados sobre FlashAttention 1–4, MLA/GQA, NSA/Sage/Radial/SVG2, KV Paged/Radix/TurboQuant, Mamba-2/DeltaNet/RWKV-7/TTT, mHC/Engram/H-Net y MoE.",
            "zh": "66 篇验证论文映射至 FlashAttention 1–4、MLA/GQA、NSA/Sage/Radial/SVG2、Paged/Radix/TurboQuant KV、Mamba-2/DeltaNet/RWKV-7/TTT、mHC/Engram/H-Net 与 MoE 实现对象。",
        },
        "category": "nn-layers",
    },
    {
        "slug": "papers-looped-models-mobius-and-speculative",
        "titles": {
            "en": "Papers Vol. 2: Looped Models, Intern-S2-Mobius & Speculative Serving",
            "ko": "논문 백과 제2권: 루프 모델, Intern-S2-Mobius 및 추측 서빙",
            "fr": "Articles Vol. 2 : Modèles bouclés, Intern-S2-Mobius & spéculatif",
            "de": "Papers Bd. 2: Looped-Modelle, Intern-S2-Mobius & Speculative Serving",
            "es": "Artículos Vol. 2: Modelos en bucle, Intern-S2-Mobius y especulativo",
            "zh": "论文百科第 2 卷：循环模型、Intern-S2-Mobius 与投机推理",
        },
        "descs": {
            "en": "35 verified papers and specs mapped onto 116 objects across CUDA L2 pinning, ACT/Huginn/Ouro/Dory 2.0, Householder DeltaProduct, Intern-S2-Mobius, MDLM/LLaDA/BD3-LM, EAGLE/DFlash/DLoop, CDB/LoopFold/LoopCache & Depth Distillation.",
            "ko": "35편의 검증 논문·명세를 CUDA L2 피닝, ACT/Huginn/Ouro/Dory 2.0, Householder DeltaProduct, Intern-S2-Mobius, MDLM/LLaDA/BD3-LM, EAGLE/DFlash/DLoop, CDB/LoopFold/LoopCache 및 깊이 증류의 116개 객체에 매핑.",
            "fr": "35 articles et spécifications sur l'épinglage L2 CUDA, ACT/Dory 2.0, DeltaProduct, Intern-S2-Mobius, MDLM/LLaDA, EAGLE/DLoop, CDB/LoopFold/LoopCache et distillation de profondeur.",
            "de": "35 verifizierte Papers und Spezifikationen zu CUDA-L2-Pinning, ACT/Dory 2.0, DeltaProduct, Intern-S2-Mobius, MDLM/LLaDA, EAGLE/DLoop, CDB/LoopFold/LoopCache und Tiefendestillation.",
            "es": "35 artículos y especificaciones sobre fijación L2 CUDA, ACT/Dory 2.0, DeltaProduct, Intern-S2-Mobius, MDLM/LLaDA, EAGLE/DLoop, CDB/LoopFold/LoopCache y destilación de profundidad.",
            "zh": "35 篇验证论文与规范映射至 CUDA L2 固定、ACT/Dory 2.0、DeltaProduct、Intern-S2-Mobius、MDLM/LLaDA、EAGLE/DLoop、CDB/LoopFold/LoopCache 与深度蒸馏的 116 个对象。",
        },
        "category": "model-serve",
    },
    {
        "slug": "papers-diffusion-flow-video-and-world-models",
        "titles": {
            "en": "Papers Vol. 3: Diffusion, Flow Matching, Video & World Models",
            "ko": "논문 백과 제3권: 디퓨전, 플로우 매칭, 비디오 및 월드 모델",
            "fr": "Articles Vol. 3 : Diffusion, Flow Matching, vidéo & modèles du monde",
            "de": "Papers Bd. 3: Diffusion, Flow Matching, Video & Weltmodelle",
            "es": "Artículos Vol. 3: Difusión, Flow Matching, vídeo y modelos del mundo",
            "zh": "论文百科第 3 卷：扩散、流匹配、视频与世界模型",
        },
        "descs": {
            "en": "65 verified papers mapped across Flow Matching, MeanFlow/SCFM/sCM/DMD2, TeaCache/TaylorSeer, Flow-GRPO/GRPO-Guard, DiT/Wan/Radial/SVG2, FramePack/CausVid/Self-Forcing, InternVL3.5 ViR/DvD, InternVideo HiCo, V-JEPA 2 & 3DGS.",
            "ko": "65편의 검증 논문을 플로우 매칭, MeanFlow/SCFM/sCM/DMD2, TeaCache/TaylorSeer, Flow-GRPO/GRPO-Guard, DiT/Wan/Radial/SVG2, FramePack/CausVid/Self-Forcing, InternVL3.5 ViR/DvD, InternVideo HiCo, V-JEPA 2 및 3DGS에 매핑.",
            "fr": "65 articles vérifiés couvrant Flow Matching, MeanFlow/SCFM/sCM/DMD2, TeaCache/TaylorSeer, Flow-GRPO/GRPO-Guard, FramePack/CausVid, InternVL3.5 ViR/DvD, HiCo, V-JEPA 2 et 3DGS.",
            "de": "65 verifizierte Papers zu Flow Matching, MeanFlow/SCFM/sCM/DMD2, TeaCache/TaylorSeer, Flow-GRPO/GRPO-Guard, FramePack/CausVid, InternVL3.5 ViR/DvD, HiCo, V-JEPA 2 und 3DGS.",
            "es": "65 artículos verificados sobre Flow Matching, MeanFlow/SCFM/sCM/DMD2, TeaCache/TaylorSeer, Flow-GRPO/GRPO-Guard, FramePack/CausVid, InternVL3.5 ViR/DvD, HiCo, V-JEPA 2 y 3DGS.",
            "zh": "65 篇验证论文映射至流匹配、MeanFlow/SCFM/sCM/DMD2、TeaCache/TaylorSeer、Flow-GRPO/GRPO-Guard、FramePack/CausVid、InternVL3.5 ViR/DvD、HiCo、V-JEPA 2 与 3DGS。",
        },
        "category": "domains-multimodal",
    },
    {
        "slug": "papers-speech-audio-and-physical-ai-vla",
        "titles": {
            "en": "Papers Vol. 4: Speech ASR, Duplex Audio & Physical AI / VLA",
            "ko": "논문 백과 제4권: 음성 ASR, 풀듀플렉스 오디오 및 피지컬 AI VLA",
            "fr": "Articles Vol. 4 : ASR vocal, audio duplex & IA physique / VLA",
            "de": "Papers Bd. 4: Sprach-ASR, Duplex-Audio & Physical AI / VLA",
            "es": "Artículos Vol. 4: ASR de voz, audio dúplex e IA física / VLA",
            "zh": "论文百科第 4 卷：语音识别、全双工音频与具身物理 AI VLA",
        },
        "descs": {
            "en": "59 verified papers mapped across CTC/RNN-T/Conformer/Parakeet-TDT, Moonshine v2 Ergodic streaming, Moshi Delayed Streams RVQ/FSQ & CoW barge-in, FAST DCT action codec, 200 Hz RTC dual-system VLA, V-JEPA 2 WAM, ReinFlow & FQL.",
            "ko": "59편의 검증 논문을 CTC/RNN-T/Conformer/Parakeet-TDT, Moonshine v2 에르고딕 스트리밍, Moshi 지연 스트림 RVQ/FSQ·CoW 바지인, FAST DCT 액션 코덱, 200 Hz RTC 듀얼 시스템 VLA, V-JEPA 2 WAM, ReinFlow 및 FQL에 매핑.",
            "fr": "59 articles vérifiés sur CTC/RNN-T/Conformer/Parakeet-TDT, Moonshine v2 Ergodic, Moshi DSM RVQ/FSQ, codec d'actions FAST DCT, VLA 200 Hz RTC, V-JEPA 2 WAM, ReinFlow et FQL.",
            "de": "59 verifizierte Papers zu CTC/RNN-T/Conformer/Parakeet-TDT, Moonshine v2 Ergodic, Moshi DSM RVQ/FSQ, FAST-DCT-Aktionscodec, 200-Hz-RTC-VLA, V-JEPA 2 WAM, ReinFlow und FQL.",
            "es": "59 artículos verificados sobre CTC/RNN-T/Conformer/Parakeet-TDT, Moonshine v2 Ergodic, Moshi DSM RVQ/FSQ, códec FAST DCT, VLA RTC 200 Hz, V-JEPA 2 WAM, ReinFlow y FQL.",
            "zh": "59 篇验证论文映射至 CTC/RNN-T/Conformer/Parakeet-TDT、Moonshine v2 遍历流式编码、Moshi 延迟流 RVQ/FSQ、FAST DCT 动作编解码、200 Hz RTC 双系统 VLA、V-JEPA 2 WAM、ReinFlow 与 FQL。",
        },
        "category": "domains-multimodal",
    },
    {
        "slug": "papers-rl-alignment-distillation-and-rlcd",
        "titles": {
            "en": "Papers Vol. 5: Universal RL (31 Trainers), Alignment, Distillation & RLCD",
            "ko": "논문 백과 제5권: 범용 RL(31종 트레이너), 선호 정렬, 증류 및 RLCD",
            "fr": "Articles Vol. 5 : RL universel (31 trainers), alignement, distillation & RLCD",
            "de": "Papers Bd. 5: Universelles RL (31 Trainer), Alignment, Destillation & RLCD",
            "es": "Artículos Vol. 5: RL universal (31 entrenadores), alineación, destilación y RLCD",
            "zh": "论文百科第 5 卷：通用强化学习（31 训练器）、对齐、蒸馏与 RLCD",
        },
        "descs": {
            "en": "66 verified references mapped across all 31 live Layer-6 trainers (1 SFT + 4 Alignment + 11 Distillation + 15 RL: GRPO/DAPO/CISPO/GSPO/CascadeRL/Flow-GRPO/ReinFlow/FQL/Dreamer) plus Layer 5–6 Calibrated Decisions & RLCD.",
            "ko": "66편의 검증 문헌을 31종 전체 Layer-6 라이브 트레이너(1 SFT + 4 정렬 + 11 증류 + 15 RL: GRPO/DAPO/CISPO/GSPO/CascadeRL/Flow-GRPO/ReinFlow/FQL/Dreamer)와 Layer 5–6 보정 의사결정·RLCD에 매핑.",
            "fr": "66 références vérifiées couvrant les 31 trainers Layer-6 (1 SFT, 4 Alignement, 11 Distillation, 15 RL) ainsi que les décisions calibrées Système-1 et RLCD.",
            "de": "66 verifizierte Referenzen für alle 31 Layer-6-Trainer (1 SFT, 4 Alignment, 11 Destillation, 15 RL) sowie kalibrierte System-1-Entscheidungen und RLCD.",
            "es": "66 referencias verificadas para los 31 entrenadores de Capa 6 (1 SFT, 4 Alineación, 11 Destilación, 15 RL) más decisiones calibradas Sistema-1 y RLCD.",
            "zh": "66 篇验证文献映射至全部 31 个第 6 层在线训练器（1 SFT + 4 对齐 + 11 蒸馏 + 15 RL）及第 5–6 层校准决策与 RLCD。",
        },
        "category": "rl-framework",
    },
    {
        "slug": "papers-numerics-quant-distributed-and-domains",
        "titles": {
            "en": "Papers Vol. 6: Numerics, Quantization, Autograd/JIT, FSDP2, Domains & Diagnostics",
            "ko": "논문 백과 제6권: 수치 연산, 양자화, 오토그래드/JIT, FSDP2, 도메인 및 진단",
            "fr": "Articles Vol. 6 : Numérique, quantification, Autograd/JIT, FSDP2 & diagnostics",
            "de": "Papers Bd. 6: Numerik, Quantisierung, Autograd/JIT, FSDP2 & Diagnostik",
            "es": "Artículos Vol. 6: Numérica, cuantización, Autograd/JIT, FSDP2 y diagnóstico",
            "zh": "论文百科第 6 卷：数值计算、量化、自动微分/JIT、FSDP2、科学领域与诊断",
        },
        "descs": {
            "en": "74 verified papers mapped onto 488+ substrate objects across SoftFloat, 26 quant codecs (MXFP4/NVFP4/NF4/AWQ/GPTQ/BitNet/HQQ), native CUTLASS 3.x CuTe/EVT & SubCubic-LLM (arXiv:2612.40290), Philox4x32, manifolds/linalg, dual AD & SSA JIT, 13 optimizers (Muon/AdamW/Lion), FSDP2, GNN/SNN/SciML & diagnostics.",
            "ko": "74편의 검증 논문을 SoftFloat, 26종 양자화 코덱(MXFP4/NVFP4/NF4/AWQ/GPTQ/BitNet/HQQ), 네이티브 CUTLASS 3.x CuTe/EVT·SubCubic-LLM(arXiv:2612.40290), Philox4x32, 다양체·선형대수, 이중 AD·SSA JIT, 13종 옵티마이저(Muon/AdamW/Lion), FSDP2, GNN/SNN/SciML 및 진단의 488+ 객체에 매핑.",
            "fr": "74 articles vérifiés sur SoftFloat, 26 codecs (MXFP4/NVFP4/NF4/AWQ/GPTQ/BitNet), CUTLASS 3.x CuTe/EVT & SubCubic-LLM, Philox4x32, algèbre linéaire/variétés, AD/JIT, 13 optimiseurs (Muon/AdamW), FSDP2, GNN/SNN/SciML et diagnostics.",
            "de": "74 verifizierte Papers zu SoftFloat, 26 Codecs (MXFP4/NVFP4/NF4/AWQ/GPTQ/BitNet), CUTLASS 3.x CuTe/EVT & SubCubic-LLM, Philox4x32, Mannigfaltigkeiten/Linalg, Dual-AD/JIT, 13 Optimierern (Muon/AdamW), FSDP2, GNN/SNN/SciML und Diagnostik.",
            "es": "74 artículos verificados sobre SoftFloat, 26 códecs (MXFP4/NVFP4/NF4/AWQ/GPTQ/BitNet), CUTLASS 3.x CuTe/EVT y SubCubic-LLM, Philox4x32, álgebra lineal/variedades, AD/JIT, 13 optimizadores (Muon/AdamW), FSDP2, GNN/SNN/SciML y diagnóstico.",
            "zh": "74 篇验证论文映射至 SoftFloat、26 种量化编解码器、原生 CUTLASS 3.x CuTe/EVT 与 SubCubic-LLM（arXiv:2612.40290）、Philox4x32、流形与线性代数、双模式自动微分/JIT、13 种优化器、FSDP2、GNN/SNN/科学计算与深度诊断的 488+ 对象。",
        },
        "category": "dtype-opschema",
    },
]


def _all_concepts_meta() -> list[dict[str, Any]]:
    seen = {c["slug"] for c in docs_specs.CONCEPTS_META}
    return list(docs_specs.CONCEPTS_META) + [c for c in EXTRA_CONCEPTS_META if c["slug"] not in seen]


def extract_rl_trainers() -> list[dict[str, str]]:
    fw_src = REPO_ROOT / "crates" / "synop-framework" / "src"
    sources: list[tuple[pathlib.Path, str | None]] = [
        (fw_src / "rl" / "trainers" / "mod.rs", None),
        (fw_src / "supervised" / "mod.rs", "supervised"),
        (fw_src / "alignment" / "mod.rs", "alignment"),
        (fw_src / "distill" / "mod.rs", "distill"),
    ]
    seen: set[str] = set()
    trainers: list[dict[str, str]] = []
    for mod_rs, default_family in sources:
        if not mod_rs.exists():
            continue
        txt = mod_rs.read_text(encoding="utf-8")
        for m_block in re.finditer(r"pub use ([a-z_]+)::\{(.*?)\};", txt, re.S):
            family = default_family or m_block.group(1)
            for name in re.findall(r"\b([A-Z][A-Za-z0-9]*(?:Trainer|Orchestrator))\b", m_block.group(2)):
                if name not in seen:
                    seen.add(name)
                    trainers.append({"name": name, "family": family})
    return trainers


def extract_translate_metadata() -> dict[str, Any]:
    ir_rs = (REPO_ROOT / "crates" / "synop-translate" / "src" / "ir" / "types.rs").read_text(encoding="utf-8")
    hf_rs = (REPO_ROOT / "crates" / "synop-translate" / "src" / "hf_ingest" / "mod.rs").read_text(encoding="utf-8")
    rw_rs = (REPO_ROOT / "crates" / "synop-translate" / "src" / "rewriter" / "types.rs").read_text(encoding="utf-8")

    m_dial = re.search(r"impl FrameworkDialect\s*\{.*?fn as_str.*?match self\s*\{(.*?)\}", ir_rs, re.S)
    dialects = re.findall(r'"([a-z0-9_]+)"', m_dial.group(1)) if m_dial else []

    m_hf = re.search(r"SUPPORTED_HF_FAMILIES[^=]*=\s*&?\[(.*?)\];", hf_rs, re.S)
    hf_families = re.findall(r'"([^"]+)"', m_hf.group(1)) if m_hf else []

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
        "available_locales": [code for code, _, _ in LOCALES],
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
            "docs_languages": len(LOCALES),
            "host_languages": [
                "Rust",
                "Python (PyO3)",
                "TypeScript (Node-API v9)",
                "C99 / C++20 (-fno-exceptions -fno-rtti)",
                "C# / .NET / Unity (netstandard2.1 + IL2CPP)",
                "Java 23 (Panama FFM) / Kotlin Multiplatform / Android JNI / iOS cinterop",
                "Go (cgo on libsynop_ffi)",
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


def load_locale_ui(lang: str) -> dict[str, Any]:
    if lang == "en":
        return EN_UI
    ui_path = I18N_DIR / lang / "ui.json"
    if not ui_path.exists():
        return EN_UI
    loaded = json.loads(ui_path.read_text(encoding="utf-8"))
    merged = dict(EN_UI)
    merged.update(loaded)
    if not isinstance(merged.get("guides"), list) or len(merged["guides"]) != len(EN_UI["guides"]):
        merged["guides"] = EN_UI["guides"]
    return merged


def resolve_guide_md_path(lang: str, slug: str) -> pathlib.Path:
    if lang != "en":
        cand = I18N_DIR / lang / "guides" / f"{slug}.md"
        if cand.exists():
            return cand
    return GUIDES_DIR / f"{slug}.md"


# ============================================================================
# 2. Clean Zero-Dependency Markdown -> HTML Renderer + TOC + Chunk Extractor
# ============================================================================

def slugify(text: str) -> str:
    clean = re.sub(r"`([^`]+)`", r"\1", text)
    # Preserve Unicode letters/digits for multilingual headings + ASCII hyphenation
    clean = re.sub(r"[^\w\s\-]", "", clean, flags=re.UNICODE).strip().lower()
    clean = re.sub(r"[\s_]+", "-", clean)
    return clean or "section"


def _rewrite_md_link(url: str, page_is_guide: bool) -> str:
    if url.startswith(("http://", "https://", "mailto:", "#")):
        return url
    if url.endswith(".md") or ".md#" in url:
        base, _, frag = url.partition("#")
        frag_sfx = f"#{frag}" if frag else ""
        if base.startswith("guides/"):
            return base[:-3] + ".html" + frag_sfx
        if base.startswith("../guides/"):
            return base[:-3] + ".html" + frag_sfx
        if base.startswith("docs/guides/"):
            return base[len("docs/") : -3] + ".html" + frag_sfx
        if base.startswith("concepts/"):
            return base[:-3] + ".html" + frag_sfx
        if base.startswith("../concepts/"):
            return base[:-3] + ".html" + frag_sfx
        if base.startswith("docs/concepts/"):
            return base[len("docs/") : -3] + ".html" + frag_sfx
        if page_is_guide and "/" not in base:
            return base[:-3] + ".html" + frag_sfx
        if base in ("README.md", "../README.md"):
            return ("../index.html" if page_is_guide else "index.html") + frag_sfx
        if "architecture/" in base:
            return ("../architecture.html" if page_is_guide else "architecture.html") + frag_sfx
    return url


def render_inline(text: str, page_is_guide: bool = True) -> str:
    code_tokens: list[str] = []

    def _stash_code(m: re.Match[str]) -> str:
        idx = len(code_tokens)
        code_tokens.append(f"<code>{html.escape(m.group(1))}</code>")
        return f"\x00CODE{idx}\x00"

    br_tokens: list[str] = []

    def _stash_br(m: re.Match[str]) -> str:
        idx = len(br_tokens)
        br_tokens.append("<br/>")
        return f"\x00BR{idx}\x00"

    s = re.sub(r"`([^`]+)`", _stash_code, text)
    s = re.sub(r"<br\s*/?>", _stash_br, s, flags=re.IGNORECASE)
    s = html.escape(s)

    def _link(m: re.Match[str]) -> str:
        label = m.group(1)
        href = _rewrite_md_link(html.unescape(m.group(2)), page_is_guide)
        ext = ' target="_blank" rel="noopener"' if href.startswith(("http://", "https://")) else ""
        return f'<a href="{html.escape(href, quote=True)}"{ext}>{label}</a>'

    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", _link, s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", s)
    # Keep inline $...$ intact for KaTeX auto-render (outside code spans)
    s = re.sub(r"\$([^$\n]+)\$", r'<span class="math">$\1$</span>', s)

    for idx, tok in enumerate(br_tokens):
        s = s.replace(f"\x00BR{idx}\x00", tok)
    for idx, tok in enumerate(code_tokens):
        s = s.replace(f"\x00CODE{idx}\x00", tok)
    return s


def _display_width(text: str) -> float:
    """Estimates visual character width accounting for wide CJK glyphs (KO/ZH)."""
    w = 0.0
    for ch in text:
        eaw = unicodedata.east_asian_width(ch)
        w += 1.78 if eaw in ("W", "F") else 1.0
    return w


def _render_sequence_svg(raw_lines: list[str], diagram_idx: int) -> str:
    """Compiles Mermaid `sequenceDiagram` into a crisp, theme-aware inline SVG."""
    actors: list[dict[str, str]] = []
    actor_idx: dict[str, int] = {}
    events: list[dict[str, Any]] = []
    autonumber = False

    def _ensure_actor(aid: str, label: str | None = None) -> int:
        if aid not in actor_idx:
            actor_idx[aid] = len(actors)
            actors.append({"id": aid, "label": label or aid})
        elif label:
            actors[actor_idx[aid]]["label"] = label
        return actor_idx[aid]

    msg_pat = re.compile(r"^([A-Za-z0-9_]+)\s*(-->>|->>|-->|->)\s*([A-Za-z0-9_]+)\s*:\s*(.*)$")
    part_pat = re.compile(r"^(?:participant|actor)\s+([A-Za-z0-9_]+)(?:\s+as\s+(.+))?$", re.I)
    note_pat = re.compile(r"^Note\s+(over|right of|left of)\s+([A-Za-z0-9_]+)(?:\s*,\s*([A-Za-z0-9_]+))?\s*:\s*(.*)$", re.I)

    step_no = 0
    for line in raw_lines[1:]:
        if line.lower() == "autonumber":
            autonumber = True
            continue
        mp = part_pat.match(line)
        if mp:
            lbl = html.unescape((mp.group(2) or mp.group(1)).strip()).replace("<br/>", " ").replace("<br>", " ")
            _ensure_actor(mp.group(1), lbl)
            continue
        mn = note_pat.match(line)
        if mn:
            pos = mn.group(1).lower()
            a1 = _ensure_actor(mn.group(2))
            a2 = _ensure_actor(mn.group(3)) if mn.group(3) else a1
            events.append({"kind": "note", "pos": pos, "a1": a1, "a2": a2, "text": html.unescape(mn.group(4).strip())})
            continue
        mm = msg_pat.match(line)
        if mm:
            src_i = _ensure_actor(mm.group(1))
            arrow = mm.group(2)
            dst_i = _ensure_actor(mm.group(3))
            label = html.unescape(mm.group(4).strip())
            step_no += 1
            events.append({
                "kind": "msg",
                "src": src_i,
                "dst": dst_i,
                "dashed": arrow.startswith("--"),
                "label": label,
                "num": step_no if autonumber else 0,
            })

    if not actors:
        return ""

    # Compute actor widths & column spacing
    n_act = len(actors)
    box_ws = [max(112.0, min(200.0, _display_width(a["label"]) * 7.2 + 26.0)) for a in actors]
    box_h = 38.0
    col_gap = 28.0
    # Ensure adjacent columns leave enough room for message labels
    col_x: list[float] = [0.0] * n_act
    margin_x = 26.0
    margin_y = 22.0
    for i in range(n_act):
        if i == 0:
            col_x[i] = margin_x + box_ws[0] / 2.0
        else:
            min_dist = (box_ws[i - 1] + box_ws[i]) / 2.0 + col_gap
            for ev in events:
                if ev["kind"] == "msg" and abs(ev["dst"] - ev["src"]) == 1:
                    lo, hi = min(ev["src"], ev["dst"]), max(ev["src"], ev["dst"])
                    if lo == i - 1 and hi == i:
                        lbl_w = _display_width(ev["label"]) * 6.5 + (46.0 if ev["num"] else 28.0)
                        min_dist = max(min_dist, min(280.0, lbl_w))
            col_x[i] = col_x[i - 1] + min_dist

    total_w = col_x[-1] + box_ws[-1] / 2.0 + margin_x
    row_y = margin_y + box_h + 26.0
    event_ys: list[float] = []
    for ev in events:
        event_ys.append(row_y)
        if ev["kind"] == "note":
            row_y += 42.0
        elif ev["src"] == ev["dst"]:
            row_y += 52.0
        else:
            row_y += 44.0

    bottom_box_y = row_y + 10.0
    total_h = bottom_box_y + box_h + margin_y

    m_solid = f"synop-seq-end-{diagram_idx}"
    m_dash = f"synop-seq-dash-{diagram_idx}"
    svg: list[str] = [
        f'<svg class="synop-diagram synop-seq" viewBox="0 0 {total_w:.1f} {total_h:.1f}" '
        f'width="{total_w:.0f}" height="{total_h:.0f}" role="img" aria-label="SynOP execution sequence diagram" '
        f'xmlns="http://www.w3.org/2000/svg">',
        "<defs>",
        f'  <marker id="{m_solid}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto">',
        '    <path d="M 0 1.2 L 9 5 L 0 8.8 z" class="dg-arrow-head" />',
        "  </marker>",
        f'  <marker id="{m_dash}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto">',
        '    <path d="M 0 1.2 L 9 5 L 0 8.8 z" class="dg-arrow-teal" />',
        "  </marker>",
        "</defs>",
    ]

    # Lifelines
    for i in range(n_act):
        cx = col_x[i]
        svg.append(
            f'  <line x1="{cx:.1f}" y1="{margin_y + box_h:.1f}" x2="{cx:.1f}" y2="{bottom_box_y:.1f}" class="dg-lifeline" />'
        )

    # Top & bottom actor headers
    for y_top in (margin_y, bottom_box_y):
        for i, act in enumerate(actors):
            bw = box_ws[i]
            x = col_x[i] - bw / 2.0
            bar_cls = "dg-bar-copper" if i in (0, n_act - 1) else "dg-bar-teal"
            svg.append('  <g class="dg-node">')
            svg.append(f'    <rect x="{x:.1f}" y="{y_top:.1f}" width="{bw:.1f}" height="{box_h:.1f}" rx="8" class="dg-box" />')
            svg.append(f'    <rect x="{x + 1:.1f}" y="{y_top + 1:.1f}" width="{bw - 2:.1f}" height="3" rx="1.5" class="{bar_cls}" />')
            svg.append(
                f'    <text x="{col_x[i]:.1f}" y="{y_top + box_h / 2.0 + 4.5:.1f}" text-anchor="middle" class="dg-title">'
                f'{html.escape(act["label"])}</text>'
            )
            svg.append("  </g>")

    # Messages & Notes
    for ev, y in zip(events, event_ys):
        if ev["kind"] == "note":
            x_lo = min(col_x[ev["a1"]], col_x[ev["a2"]])
            x_hi = max(col_x[ev["a1"]], col_x[ev["a2"]])
            nw = max(x_hi - x_lo + 72.0, _display_width(ev["text"]) * 6.4 + 28.0)
            cx = (x_lo + x_hi) / 2.0
            nx = max(10.0, min(total_w - nw - 10.0, cx - nw / 2.0))
            svg.append('  <g class="dg-seq-note">')
            svg.append(f'    <rect x="{nx:.1f}" y="{y - 12:.1f}" width="{nw:.1f}" height="26" rx="7" />')
            svg.append(
                f'    <text x="{nx + nw / 2.0:.1f}" y="{y + 4.5:.1f}" text-anchor="middle">{html.escape(ev["text"])}</text>'
            )
            svg.append("  </g>")
            continue

        x1, x2 = col_x[ev["src"]], col_x[ev["dst"]]
        cls = "dg-edge dg-edge-dashed" if ev["dashed"] else "dg-edge"
        marker = m_dash if ev["dashed"] else m_solid
        if ev["src"] == ev["dst"]:
            loop_w = 42.0
            path_d = f"M {x1:.1f} {y:.1f} H {x1 + loop_w:.1f} V {y + 22:.1f} H {x1 + 3:.1f}"
            svg.append(f'  <path d="{path_d}" class="{cls}" marker-end="url(#{marker})" />')
            lbl = f'{ev["num"]}. {ev["label"]}' if ev["num"] else ev["label"]
            svg.append(
                f'  <text x="{x1 + loop_w + 8:.1f}" y="{y + 14:.1f}" class="dg-seq-lbl">{html.escape(lbl)}</text>'
            )
        else:
            pad = 4.0 if x2 > x1 else -4.0
            svg.append(
                f'  <line x1="{x1:.1f}" y1="{y + 6:.1f}" x2="{x2 - pad:.1f}" y2="{y + 6:.1f}" class="{cls}" marker-end="url(#{marker})" />'
            )
            mx = (x1 + x2) / 2.0
            lbl_text = ev["label"]
            if ev["num"]:
                lbl_w = _display_width(lbl_text) * 6.3 + 32.0
                bx = mx - lbl_w / 2.0
                svg.append('  <g class="dg-edge-label">')
                svg.append(f'    <rect x="{bx:.1f}" y="{y - 15:.1f}" width="{lbl_w:.1f}" height="20" rx="10" />')
                svg.append(f'    <circle cx="{bx + 11:.1f}" cy="{y - 5:.1f}" r="7.5" class="dg-step-dot" />')
                svg.append(f'    <text x="{bx + 11:.1f}" y="{y - 1.5:.1f}" text-anchor="middle" class="dg-step-num">{ev["num"]}</text>')
                svg.append(f'    <text x="{bx + 23:.1f}" y="{y - 1.3:.1f}" text-anchor="start">{html.escape(lbl_text)}</text>')
                svg.append("  </g>")
            elif lbl_text:
                lbl_w = _display_width(lbl_text) * 6.3 + 18.0
                svg.append('  <g class="dg-edge-label">')
                svg.append(f'    <rect x="{mx - lbl_w / 2.0:.1f}" y="{y - 15:.1f}" width="{lbl_w:.1f}" height="20" rx="10" />')
                svg.append(f'    <text x="{mx:.1f}" y="{y - 1.3:.1f}" text-anchor="middle">{html.escape(lbl_text)}</text>')
                svg.append("  </g>")

    svg.append("</svg>")
    return "\n".join(svg)


def _render_state_svg(raw_lines: list[str], diagram_idx: int) -> str:
    """Compiles Mermaid `stateDiagram-v2` into a clean, theme-aware inline SVG."""
    aliases: dict[str, str] = {}
    states: dict[str, dict[str, Any]] = {}
    state_order: list[str] = []
    edges: list[dict[str, str]] = []
    direction = "LR"

    def _ensure_state(sid: str) -> str:
        if sid not in states:
            lbl = aliases.get(sid, sid)
            lines = [s.strip() for s in re.split(r"<br\s*/?>|\\n", lbl, flags=re.I) if s.strip()] or [sid]
            states[sid] = {"id": sid, "lines": lines}
            state_order.append(sid)
        return sid

    alias_pat = re.compile(r'^state\s+"([^"]+)"\s+as\s+([A-Za-z0-9_]+)$', re.I)
    trans_pat = re.compile(r"^(\[\*\]|[A-Za-z0-9_]+)\s*-->\s*(\[\*\]|[A-Za-z0-9_]+)(?:\s*:\s*(.*))?$")

    start_counter = 0
    end_counter = 0
    for line in raw_lines[1:]:
        m_dir = re.match(r"^direction\s+(LR|TD|TB)$", line, re.I)
        if m_dir:
            direction = m_dir.group(1).upper()
            continue
        ma = alias_pat.match(line)
        if ma:
            aliases[ma.group(2)] = html.unescape(ma.group(1).strip())
            _ensure_state(ma.group(2))
            continue
        mt = trans_pat.match(line)
        if mt:
            s_raw, d_raw = mt.group(1), mt.group(2)
            lbl = html.unescape((mt.group(3) or "").strip())
            if s_raw == "[*]":
                start_counter += 1
                s_id = f"__start_{start_counter}"
                states[s_id] = {"id": s_id, "kind": "start", "lines": [""]}
                state_order.append(s_id)
            else:
                s_id = _ensure_state(s_raw)
            if d_raw == "[*]":
                end_counter += 1
                d_id = f"__end_{end_counter}"
                states[d_id] = {"id": d_id, "kind": "end", "lines": [""]}
                state_order.append(d_id)
            else:
                d_id = _ensure_state(d_raw)
            edges.append({"src": s_id, "dst": d_id, "label": lbl})

    if not state_order:
        return ""

    # Size nodes
    line_h = 18.0
    for sid in state_order:
        st = states[sid]
        if st.get("kind") in ("start", "end"):
            st["w"], st["h"] = 24.0, 24.0
        else:
            max_w = max((_display_width(ln) for ln in st["lines"]), default=6.0)
            st["w"] = max(124.0, min(280.0, max_w * 7.4 + 34.0))
            st["h"] = max(46.0, len(st["lines"]) * line_h + 20.0)

    # Longest-path rank
    rank: dict[str, int] = {sid: 0 for sid in state_order}
    for _ in range(len(state_order)):
        changed = False
        for e in edges:
            if e["src"] != e["dst"] and rank[e["dst"]] < rank[e["src"]] + 1:
                rank[e["dst"]] = rank[e["src"]] + 1
                changed = True
        if not changed:
            break

    layers: dict[int, list[str]] = {}
    for sid in state_order:
        layers.setdefault(rank[sid], []).append(sid)
    sorted_ranks = sorted(layers.keys())
    is_lr = direction == "LR" and len(sorted_ranks) <= 4

    margin = 26.0
    gap_main = 84.0 if is_lr else 62.0
    gap_cross = 30.0
    if is_lr:
        col_w = {r: max(states[sid]["w"] for sid in layers[r]) for r in sorted_ranks}
        col_h = {
            r: sum(states[sid]["h"] for sid in layers[r]) + gap_cross * max(0, len(layers[r]) - 1)
            for r in sorted_ranks
        }
        max_h = max(col_h.values(), default=80.0)
        x_cur = margin
        for r in sorted_ranks:
            y_cur = margin + (max_h - col_h[r]) / 2.0
            for sid in layers[r]:
                st = states[sid]
                st["x"] = x_cur + (col_w[r] - st["w"]) / 2.0
                st["y"] = y_cur
                y_cur += st["h"] + gap_cross
            x_cur += col_w[r] + gap_main
        total_w = x_cur - gap_main + margin
        total_h = max_h + 2 * margin
    else:
        row_h = {r: max(states[sid]["h"] for sid in layers[r]) for r in sorted_ranks}
        row_w = {
            r: sum(states[sid]["w"] for sid in layers[r]) + gap_cross * max(0, len(layers[r]) - 1)
            for r in sorted_ranks
        }
        max_w = max(row_w.values(), default=240.0)
        y_cur = margin
        for r in sorted_ranks:
            x_cur = margin + (max_w - row_w[r]) / 2.0
            for sid in layers[r]:
                st = states[sid]
                st["x"] = x_cur
                st["y"] = y_cur + (row_h[r] - st["h"]) / 2.0
                x_cur += st["w"] + gap_cross
            y_cur += row_h[r] + gap_main
        total_w = max_w + 2 * margin
        total_h = y_cur - gap_main + margin

    m_end = f"synop-st-end-{diagram_idx}"
    svg: list[str] = [
        f'<svg class="synop-diagram synop-state" viewBox="0 0 {total_w:.1f} {total_h:.1f}" '
        f'width="{total_w:.0f}" height="{total_h:.0f}" role="img" aria-label="SynOP state diagram" '
        f'xmlns="http://www.w3.org/2000/svg">',
        "<defs>",
        f'  <marker id="{m_end}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto">',
        '    <path d="M 0 1.2 L 9 5 L 0 8.8 z" class="dg-arrow-head" />',
        "  </marker>",
        "</defs>",
    ]

    labels_svg: list[str] = []
    for e in edges:
        s, d = states[e["src"]], states[e["dst"]]
        if is_lr:
            x1, y1 = s["x"] + s["w"], s["y"] + s["h"] / 2.0
            x2, y2 = d["x"], d["y"] + d["h"] / 2.0
            dx = max(26.0, abs(x2 - x1) * 0.45)
            path_d = f"M {x1:.1f} {y1:.1f} C {x1 + dx:.1f} {y1:.1f}, {x2 - dx:.1f} {y2:.1f}, {x2:.1f} {y2:.1f}"
        else:
            x1, y1 = s["x"] + s["w"] / 2.0, s["y"] + s["h"]
            x2, y2 = d["x"] + d["w"] / 2.0, d["y"]
            dy = max(22.0, abs(y2 - y1) * 0.48)
            path_d = f"M {x1:.1f} {y1:.1f} C {x1:.1f} {y1 + dy:.1f}, {x2:.1f} {y2 - dy:.1f}, {x2:.1f} {y2:.1f}"
        mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        svg.append(f'  <path d="{path_d}" class="dg-edge" marker-end="url(#{m_end})" />')
        if e["label"]:
            bw = max(56.0, _display_width(e["label"]) * 6.3 + 18.0)
            labels_svg.append(
                f'  <g class="dg-edge-label">'
                f'<rect x="{mx - bw / 2.0:.1f}" y="{my - 10:.1f}" width="{bw:.1f}" height="20" rx="9" />'
                f'<text x="{mx:.1f}" y="{my + 3.8:.1f}" text-anchor="middle">{html.escape(e["label"])}</text></g>'
            )

    for sid in state_order:
        st = states[sid]
        x, y, w, h = st["x"], st["y"], st["w"], st["h"]
        cx, cy = x + w / 2.0, y + h / 2.0
        if st.get("kind") == "start":
            svg.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="8" class="dg-bar-copper" />')
            continue
        if st.get("kind") == "end":
            svg.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="10" class="dg-box" />')
            svg.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.5" class="dg-bar-teal" />')
            continue
        low = (" ".join(st["lines"]) + " " + sid).lower()
        if any(k in low for k in ("err", "reject", "fail", "panic", "halt", "abort", "오류", "거부", "실패")):
            box_cls = "dg-box-warn"
        elif any(k in low for k in ("finite", "verified", "ready", "safe", "ok", "pass", "유한", "검증", "완료")):
            box_cls = "dg-box-safe"
        else:
            box_cls = "dg-box"
        svg.append('  <g class="dg-node">')
        svg.append(f'    <rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="18" class="{box_cls}" />')
        n_lines = len(st["lines"])
        start_y = y + (h - (n_lines - 1) * line_h) / 2.0 + 4.0
        for li, text_ln in enumerate(st["lines"]):
            t_cls = "dg-title" if li == 0 else "dg-sub"
            svg.append(
                f'    <text x="{cx:.1f}" y="{start_y + li * line_h:.1f}" text-anchor="middle" class="{t_cls}">'
                f"{html.escape(text_ln)}</text>"
            )
        svg.append("  </g>")

    svg.extend(labels_svg)
    svg.append("</svg>")
    return "\n".join(svg)


def render_mermaid_to_svg(code: str, diagram_idx: int) -> str:
    """Compiles Mermaid `flowchart`, `sequenceDiagram`, and `stateDiagram-v2` into crisp, theme-aware inline SVG.

    Zero external JS/CDN dependency: renders instantly offline, inside PDF handbooks, and
    adapts dynamically to Dark / Light themes via CSS variables.
    """
    raw_lines = [ln.strip() for ln in code.splitlines() if ln.strip() and not ln.strip().startswith("%%")]
    if not raw_lines:
        return ""

    header = raw_lines[0]
    if re.match(r"^sequenceDiagram\b", header, re.I):
        return _render_sequence_svg(raw_lines, diagram_idx)
    if re.match(r"^stateDiagram(?:-v2)?\b", header, re.I):
        return _render_state_svg(raw_lines, diagram_idx)

    m_dir = re.match(r"^(?:flowchart|graph)\s+(LR|RL|TD|TB)\b", header, re.I)
    direction = m_dir.group(1).upper() if m_dir else "TD"
    is_lr = direction in ("LR", "RL")

    nodes: dict[str, dict[str, Any]] = {}
    node_order: list[str] = []
    edges: list[dict[str, Any]] = []
    subgraphs: list[dict[str, Any]] = []
    sg_stack: list[dict[str, Any]] = []
    node_tones: dict[str, str] = {}

    def _register_node(nid: str, shape: str = "box", raw_label: str | None = None, tone: str | None = None) -> None:
        if nid not in nodes:
            nodes[nid] = {"id": nid, "shape": shape, "lines": [nid], "tone": tone or ""}
            node_order.append(nid)
        if raw_label is not None:
            unesc = html.unescape(raw_label)
            split_lines = [s.strip() for s in re.split(r"<br\s*/?>", unesc, flags=re.I) if s.strip()]
            nodes[nid]["lines"] = split_lines or [nid]
            nodes[nid]["shape"] = shape
        if tone:
            nodes[nid]["tone"] = tone
            node_tones[nid] = tone
        if sg_stack and nid not in sg_stack[-1]["nodes"]:
            sg_stack[-1]["nodes"].append(nid)

    node_pat = re.compile(
        r"""([A-Za-z0-9_]+)(?:\s*(?:\["([^"]*)"\]|\{"([^"]*)"\}|\("([^"]*)"\)|\[([^\]]*)\]))?(?::::([A-Za-z0-9_-]+))?"""
    )

    def _split_top_level_amp(expr: str) -> list[str]:
        parts: list[str] = []
        buf: list[str] = []
        in_quote = False
        depth = 0
        for ch in expr:
            if ch == '"':
                in_quote = not in_quote
                buf.append(ch)
            elif not in_quote and ch in "[{(":
                depth += 1
                buf.append(ch)
            elif not in_quote and ch in "]})":
                depth = max(0, depth - 1)
                buf.append(ch)
            elif not in_quote and depth == 0 and ch == "&":
                parts.append("".join(buf).strip())
                buf = []
            else:
                buf.append(ch)
        if buf:
            parts.append("".join(buf).strip())
        return [p for p in parts if p]

    def _parse_group(expr: str) -> list[str]:
        ids: list[str] = []
        for part in _split_top_level_amp(expr):
            if not part:
                continue
            m = node_pat.match(part)
            if not m:
                continue
            nid = m.group(1)
            tone = m.group(6) or None
            if m.group(2) is not None:
                _register_node(nid, "box", m.group(2), tone)
            elif m.group(3) is not None:
                _register_node(nid, "diamond", m.group(3), tone)
            elif m.group(4) is not None:
                _register_node(nid, "round", m.group(4), tone)
            elif m.group(5) is not None:
                _register_node(nid, "box", m.group(5), tone)
            else:
                _register_node(nid, tone=tone)
            ids.append(nid)
        return ids

    arrow_split = re.compile(r"\s*(<-->|-\.->|-->)\s*(?:\|\"?([^|\"]*)\"?\|)?\s*")
    sg_pat = re.compile(r'^subgraph\s+([A-Za-z0-9_]+)(?:\s*\["([^"]*)"\]|\s+"([^"]*)"|\s+(.+))?$', re.I)

    for line in raw_lines[1:]:
        if line.startswith(("style ", "classDef ")):
            continue
        if line.startswith("class "):
            parts = line[6:].strip().split()
            if len(parts) >= 2:
                tone_name = parts[-1]
                for target_id in parts[0].split(","):
                    target_id = target_id.strip()
                    if target_id:
                        node_tones[target_id] = tone_name
            continue
        m_sg = sg_pat.match(line)
        if m_sg:
            sg_label = html.unescape((m_sg.group(2) or m_sg.group(3) or m_sg.group(4) or m_sg.group(1)).strip().strip('"'))
            sg_obj = {"id": m_sg.group(1), "label": sg_label, "nodes": []}
            subgraphs.append(sg_obj)
            sg_stack.append(sg_obj)
            continue
        if line == "end":
            if sg_stack:
                sg_stack.pop()
            continue

        # Tokenize chained edges: A --> B -->|label| C
        pos = 0
        segments: list[str] = []
        connectors: list[tuple[str, str]] = []
        for m in arrow_split.finditer(line):
            segments.append(line[pos : m.start()].strip())
            connectors.append((m.group(1), html.unescape((m.group(2) or "").strip())))
            pos = m.end()
        segments.append(line[pos:].strip())

        if len(segments) == 1:
            _parse_group(segments[0])
        else:
            parsed_groups = [_parse_group(seg) for seg in segments]
            for i_conn, (arrow, elabel) in enumerate(connectors):
                srcs = parsed_groups[i_conn]
                dsts = parsed_groups[i_conn + 1]
                for s_id in srcs:
                    for d_id in dsts:
                        edges.append(
                            {
                                "src": s_id,
                                "dst": d_id,
                                "bidir": arrow == "<-->",
                                "dashed": arrow == "-.->",
                                "label": elabel,
                            }
                        )

    if not node_order:
        return f'<pre class="mermaid-fallback">{html.escape(code)}</pre>'

    for nid, tone_name in node_tones.items():
        if nid in nodes:
            nodes[nid]["tone"] = tone_name

    # Measure each node box accurately for Latin + CJK text
    char_px = 7.4
    line_h = 18.5
    for nid in node_order:
        nd = nodes[nid]
        max_w = max((_display_width(ln) for ln in nd["lines"]), default=6.0)
        pad_x = 36 if nd["shape"] == "diamond" else 28
        pad_y = 22 if nd["shape"] == "diamond" else 18
        nd["w"] = max(136.0, min(360.0, max_w * char_px + pad_x))
        nd["h"] = max(50.0, len(nd["lines"]) * line_h + pad_y)

    # Topological longest-path layer assignment (handles cycles/bidir safely)
    rank: dict[str, int] = {nid: 0 for nid in node_order}
    for _ in range(len(node_order)):
        changed = False
        for e in edges:
            s_id, d_id = e["src"], e["dst"]
            if s_id == d_id:
                continue
            if rank[d_id] < rank[s_id] + 1:
                rank[d_id] = rank[s_id] + 1
                changed = True
        if not changed:
            break

    layers: dict[int, list[str]] = {}
    for nid in node_order:
        layers.setdefault(rank[nid], []).append(nid)
    sorted_ranks = sorted(layers.keys())

    # Wide 5+ stage LR pipelines render far crisper and more legibly as top-down flows
    if is_lr and len(sorted_ranks) >= 5:
        is_lr = False

    has_sg = any(sg["nodes"] for sg in subgraphs)
    gap_main = (62.0 if has_sg else 56.0) if is_lr else (64.0 if has_sg else 54.0)
    gap_cross = 28.0 if is_lr else 30.0
    margin = 36.0 if has_sg else 24.0

    layer_extra_gap: dict[int, float] = {r: 0.0 for r in sorted_ranks}
    for e in edges:
        if e["label"]:
            r_src = rank[e["src"]]
            layer_extra_gap[r_src] = max(layer_extra_gap.get(r_src, 0.0), 26.0 if not is_lr else 44.0)

    if is_lr:
        col_w = {r: max(nodes[nid]["w"] for nid in layers[r]) for r in sorted_ranks}
        col_h = {
            r: sum(nodes[nid]["h"] for nid in layers[r]) + gap_cross * max(0, len(layers[r]) - 1)
            for r in sorted_ranks
        }
        max_h = max(col_h.values(), default=80.0)
        x_cur = margin
        for r in sorted_ranks:
            c_nodes = layers[r]
            y_cur = margin + (max_h - col_h[r]) / 2.0
            for nid in c_nodes:
                nd = nodes[nid]
                nd["x"] = x_cur + (col_w[r] - nd["w"]) / 2.0
                nd["y"] = y_cur
                y_cur += nd["h"] + gap_cross
            x_cur += col_w[r] + gap_main + layer_extra_gap.get(r, 0.0)
        total_w = x_cur - gap_main - layer_extra_gap.get(sorted_ranks[-1], 0.0) + margin
        total_h = max_h + 2 * margin
    else:
        row_h = {r: max(nodes[nid]["h"] for nid in layers[r]) for r in sorted_ranks}
        row_w = {
            r: sum(nodes[nid]["w"] for nid in layers[r]) + gap_cross * max(0, len(layers[r]) - 1)
            for r in sorted_ranks
        }
        max_w = max(row_w.values(), default=240.0)
        y_cur = margin
        for r in sorted_ranks:
            r_nodes = layers[r]
            x_cur = margin + (max_w - row_w[r]) / 2.0
            for nid in r_nodes:
                nd = nodes[nid]
                nd["x"] = x_cur
                nd["y"] = y_cur + (row_h[r] - nd["h"]) / 2.0
                x_cur += nd["w"] + gap_cross
            y_cur += row_h[r] + gap_main + layer_extra_gap.get(r, 0.0)
        total_w = max_w + 2 * margin
        total_h = y_cur - gap_main - layer_extra_gap.get(sorted_ranks[-1], 0.0) + margin

    marker_end = f"synop-arrow-end-{diagram_idx}"
    marker_start = f"synop-arrow-start-{diagram_idx}"
    svg: list[str] = [
        f'<svg class="synop-diagram" viewBox="0 0 {total_w:.1f} {total_h:.1f}" '
        f'width="{total_w:.0f}" height="{total_h:.0f}" role="img" aria-label="SynOP architecture diagram" '
        f'xmlns="http://www.w3.org/2000/svg">',
        "<defs>",
        f'  <marker id="{marker_end}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto">',
        '    <path d="M 0 1.2 L 9 5 L 0 8.8 z" class="dg-arrow-head" />',
        "  </marker>",
        f'  <marker id="{marker_start}" viewBox="0 0 10 10" refX="1.5" refY="5" markerWidth="7" markerHeight="7" orient="auto">',
        '    <path d="M 10 1.2 L 1 5 L 10 8.8 z" class="dg-arrow-head" />',
        "  </marker>",
        "</defs>",
    ]

    # Draw subgraph lane containers behind edges & nodes
    for sg in subgraphs:
        members = [nodes[nid] for nid in sg["nodes"] if nid in nodes]
        if not members:
            continue
        pad_l, pad_r, pad_t, pad_b = 14.0, 14.0, 26.0, 12.0
        min_x = max(4.0, min(m["x"] for m in members) - pad_l)
        min_y = max(4.0, min(m["y"] for m in members) - pad_t)
        max_x = min(total_w - 4.0, max(m["x"] + m["w"] for m in members) + pad_r)
        max_y = min(total_h - 4.0, max(m["y"] + m["h"] for m in members) + pad_b)
        svg.append('  <g class="dg-subgraph">')
        svg.append(
            f'    <rect x="{min_x:.1f}" y="{min_y:.1f}" width="{max_x - min_x:.1f}" height="{max_y - min_y:.1f}" rx="11" />'
        )
        svg.append(
            f'    <text x="{min_x + 11:.1f}" y="{min_y + 16:.1f}">{html.escape(sg["label"])}</text>'
        )
        svg.append("  </g>")

    # Draw edges first so nodes sit cleanly on top
    edge_labels_svg: list[str] = []
    for e in edges:
        s = nodes[e["src"]]
        d = nodes[e["dst"]]
        if is_lr:
            x1, y1 = s["x"] + s["w"], s["y"] + s["h"] / 2.0
            x2, y2 = d["x"], d["y"] + d["h"] / 2.0
            dx = max(24.0, abs(x2 - x1) * 0.45)
            path_d = f"M {x1:.1f} {y1:.1f} C {x1 + dx:.1f} {y1:.1f}, {x2 - dx:.1f} {y2:.1f}, {x2:.1f} {y2:.1f}"
            mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        else:
            x1, y1 = s["x"] + s["w"] / 2.0, s["y"] + s["h"]
            x2, y2 = d["x"] + d["w"] / 2.0, d["y"]
            dy = max(22.0, abs(y2 - y1) * 0.48)
            path_d = f"M {x1:.1f} {y1:.1f} C {x1:.1f} {y1 + dy:.1f}, {x2:.1f} {y2 - dy:.1f}, {x2:.1f} {y2:.1f}"
            mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0

        m_start_attr = f' marker-start="url(#{marker_start})"' if e["bidir"] else ""
        e_cls = "dg-edge dg-edge-dashed" if e.get("dashed") else "dg-edge"
        svg.append(
            f'  <path d="{path_d}" class="{e_cls}" marker-end="url(#{marker_end})"{m_start_attr} />'
        )
        if e["label"]:
            lbl = e["label"]
            bw = max(56.0, _display_width(lbl) * 6.4 + 18.0)
            bh = 20.0
            edge_labels_svg.append(
                f'  <g class="dg-edge-label">'
                f'<rect x="{mx - bw / 2.0:.1f}" y="{my - bh / 2.0:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="9" />'
                f'<text x="{mx:.1f}" y="{my + 3.8:.1f}" text-anchor="middle">{html.escape(lbl)}</text>'
                f"</g>"
            )

    # Draw nodes
    for nid in node_order:
        nd = nodes[nid]
        x, y, w, h = nd["x"], nd["y"], nd["w"], nd["h"]
        is_decision = nd["shape"] == "diamond"
        tone = nd.get("tone", "").lower()
        cls = "dg-node dg-node-decision" if is_decision else "dg-node"
        svg.append(f'  <g class="{cls}">')
        if is_decision:
            ch = 12.0
            pts = (
                f"{x + ch:.1f},{y:.1f} {x + w - ch:.1f},{y:.1f} "
                f"{x + w:.1f},{y + ch:.1f} {x + w:.1f},{y + h - ch:.1f} "
                f"{x + w - ch:.1f},{y + h:.1f} {x + ch:.1f},{y + h:.1f} "
                f"{x:.1f},{y + h - ch:.1f} {x:.1f},{y + ch:.1f}"
            )
            svg.append(f'    <polygon points="{pts}" class="dg-box-decision" />')
        else:
            rx = "18" if nd["shape"] == "round" else "9"
            box_cls = "dg-box-warn" if tone in ("warn", "err", "bad") else ("dg-box-safe" if tone in ("safe", "teal", "ok") else "dg-box")
            svg.append(f'    <rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" class="{box_cls}" />')
            if tone in ("warn", "err", "bad"):
                accent_cls = "dg-bar-warn"
            elif tone in ("safe", "teal", "ok"):
                accent_cls = "dg-bar-teal"
            elif tone in ("copper", "hub"):
                accent_cls = "dg-bar-copper"
            else:
                accent_cls = "dg-bar-copper" if rank[nid] == 0 or rank[nid] == sorted_ranks[-1] else "dg-bar-teal"
            if nd["shape"] != "round":
                svg.append(
                    f'    <rect x="{x + 1:.1f}" y="{y + 1:.1f}" width="{w - 2:.1f}" height="3" rx="1.5" class="{accent_cls}" />'
                )

        n_lines = len(nd["lines"])
        start_y = y + (h - (n_lines - 1) * line_h) / 2.0 + 4.0
        cx = x + w / 2.0
        for li, text_ln in enumerate(nd["lines"]):
            t_cls = "dg-title" if li == 0 else "dg-sub"
            svg.append(
                f'    <text x="{cx:.1f}" y="{start_y + li * line_h:.1f}" text-anchor="middle" class="{t_cls}">'
                f"{html.escape(text_ln)}</text>"
            )
        svg.append("  </g>")

    svg.extend(edge_labels_svg)
    svg.append("</svg>")
    return "\n".join(svg)


def _extract_directive_block(lines: list[str], start_idx: int) -> tuple[list[str], int]:
    """Extracts lines inside a `:::kind ... :::` container block, respecting code fences."""
    inner: list[str] = []
    i = start_idx + 1
    n = len(lines)
    in_fence = False
    depth = 1
    while i < n:
        st = lines[i].strip()
        if st.startswith("```"):
            in_fence = not in_fence
            inner.append(lines[i])
            i += 1
            continue
        if not in_fence:
            if st.startswith(":::") and len(st) > 3:
                depth += 1
            elif st == ":::":
                depth -= 1
                if depth == 0:
                    return inner, i + 1
        inner.append(lines[i])
        i += 1
    return inner, i


def strip_directives_for_ai(md_text: str) -> str:
    """Converts custom UI directives (`:::tldr`, `:::steps`, `:::tabs`, etc.) into clean Markdown for llms-full.txt & RAG."""
    out: list[str] = []
    in_fence = False
    for line in md_text.splitlines():
        st = line.strip()
        if st.startswith("```"):
            in_fence = not in_fence
            out.append(line)
            continue
        if in_fence:
            out.append(line)
            continue
        if st == ":::":
            continue
        if st.startswith(":::details "):
            out.append(f"### {st[11:].strip()}")
            continue
        if st.startswith(":::"):
            continue
        m_tab = re.match(r"^@tab\s+(?:\[[^\]]+\]\s+)?(.+)$", st)
        if m_tab:
            out.append(f"#### {m_tab.group(1).strip()}")
            continue
        m_col = re.match(r"^@col\s+(?:bad|good|a|b)\s+(.+)$", st, re.I)
        if m_col:
            out.append(f"#### {m_col.group(1).strip()}")
            continue
        m_card = re.match(r"^@card\s+(?:\[([^\]]+)\]\s+)?(.+)$", st)
        if m_card:
            tag = f"[{m_card.group(1)}] " if m_card.group(1) else ""
            out.append(f"#### {tag}{m_card.group(2).strip()}")
            continue
        out.append(line)
    return "\n".join(out)


def render_markdown(
    md_text: str,
    *,
    page_is_guide: bool = True,
    copy_label: str = "Copy",
    _diagram_state: list[int] | None = None,
    _used_ids: set[str] | None = None,
    _collect_toc: bool = True,
) -> tuple[str, list[dict[str, Any]]]:
    lines = md_text.splitlines()
    out: list[str] = []
    toc: list[dict[str, Any]] = []
    used_ids: set[str] = _used_ids if _used_ids is not None else set()
    diag_state: list[int] = _diagram_state if _diagram_state is not None else [0]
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

    def _render_sub(sub_lines: list[str]) -> str:
        sub_html, _ = render_markdown(
            "\n".join(sub_lines),
            page_is_guide=page_is_guide,
            copy_label=copy_label,
            _diagram_state=diag_state,
            _used_ids=used_ids,
            _collect_toc=False,
        )
        return sub_html

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # Structured Editorial UI Directives: :::tldr, :::steps, :::tabs, :::compare, :::cards, :::details
        if stripped.startswith(":::") and len(stripped) > 3:
            header_spec = stripped[3:].strip()
            parts = header_spec.split(None, 1)
            kind = parts[0].lower()
            arg = parts[1].strip() if len(parts) > 1 else ""
            inner, next_i = _extract_directive_block(lines, i)
            i = next_i

            if kind == "tldr":
                cells: list[str] = []
                for ln in inner:
                    s_ln = ln.strip()
                    if not s_ln:
                        continue
                    s_ln = re.sub(r"^[-*]\s+", "", s_ln)
                    if "|" in s_ln:
                        k_part, v_part = s_ln.split("|", 1)
                        k_clean = re.sub(r"\*\*", "", k_part.strip())
                        cells.append(
                            f'<div class="tldr-cell"><div class="tldr-k">{render_inline(k_clean, page_is_guide)}</div>'
                            f'<div class="tldr-v">{render_inline(v_part.strip(), page_is_guide)}</div></div>'
                        )
                    else:
                        cells.append(f'<div class="tldr-cell"><div class="tldr-v">{render_inline(s_ln, page_is_guide)}</div></div>')
                out.append(f'<div class="tldr-strip">{"".join(cells)}</div>')
                continue

            if kind == "steps":
                steps_items: list[tuple[str, str, list[str]]] = []
                cur_num, cur_title, cur_body = "", "", []
                in_f = False
                for ln in inner:
                    st_ln = ln.strip()
                    if st_ln.startswith("```"):
                        in_f = not in_f
                    if not in_f:
                        ms = re.match(r"^####\s+(?:(\d+)[.)]\s*)?(.+)$", st_ln)
                        if ms:
                            if cur_title:
                                steps_items.append((cur_num, cur_title, cur_body))
                            cur_num = ms.group(1) or str(len(steps_items) + 1)
                            cur_title = ms.group(2).strip()
                            cur_body = []
                            continue
                    if cur_title:
                        cur_body.append(ln)
                if cur_title:
                    steps_items.append((cur_num, cur_title, cur_body))
                step_htmls: list[str] = []
                for idx_s, (snum, stitle, sbody) in enumerate(steps_items, 1):
                    badge = f"{int(snum):02d}" if snum.isdigit() else f"{idx_s:02d}"
                    step_htmls.append(
                        f'<div class="step-item">'
                        f'<div class="step-badge">{badge}</div>'
                        f'<div class="step-content"><div class="step-title">{render_inline(stitle, page_is_guide)}</div>'
                        f'{_render_sub(sbody)}</div></div>'
                    )
                out.append(f'<div class="stepper">{"".join(step_htmls)}</div>')
                continue

            if kind == "tabs":
                grp_m = re.search(r"group=([A-Za-z0-9_-]+)", arg)
                grp_attr = f' data-tab-group="{html.escape(grp_m.group(1))}"' if grp_m else ""
                tabs_list: list[tuple[str, str, list[str]]] = []
                cur_key, cur_lbl, cur_body = "", "", []
                in_f = False
                for ln in inner:
                    st_ln = ln.strip()
                    if st_ln.startswith("```"):
                        in_f = not in_f
                    if not in_f:
                        mt = re.match(r"^@tab\s+(?:\[([^\]]+)\]\s+)?(.+)$", st_ln)
                        if mt:
                            if cur_lbl:
                                tabs_list.append((cur_key, cur_lbl, cur_body))
                            cur_lbl = mt.group(2).strip()
                            cur_key = (mt.group(1) or slugify(cur_lbl)).strip()
                            cur_body = []
                            continue
                    if cur_lbl:
                        cur_body.append(ln)
                if cur_lbl:
                    tabs_list.append((cur_key, cur_lbl, cur_body))
                btns = "".join(
                    f'<button class="tab-btn{" active" if idx_t == 0 else ""}" data-tab="{html.escape(tk)}" type="button">'
                    f'{html.escape(tl)}</button>'
                    for idx_t, (tk, tl, _) in enumerate(tabs_list)
                )
                panels = "".join(
                    f'<div class="tab-panel{" active" if idx_t == 0 else ""}" data-panel="{html.escape(tk)}">'
                    f'{_render_sub(tb)}</div>'
                    for idx_t, (tk, _, tb) in enumerate(tabs_list)
                )
                out.append(f'<div class="tabs-container"{grp_attr}><div class="tabs-bar">{btns}</div>{panels}</div>')
                continue

            if kind == "compare":
                cols_list: list[tuple[str, str, list[str]]] = []
                cur_tone, cur_title, cur_body = "", "", []
                in_f = False
                for ln in inner:
                    st_ln = ln.strip()
                    if st_ln.startswith("```"):
                        in_f = not in_f
                    if not in_f:
                        mc = re.match(r"^@col\s+(bad|good|a|b)\s+(.+)$", st_ln, re.I)
                        if mc:
                            if cur_title:
                                cols_list.append((cur_tone, cur_title, cur_body))
                            cur_tone = mc.group(1).lower()
                            cur_title = mc.group(2).strip()
                            cur_body = []
                            continue
                    if cur_title:
                        cur_body.append(ln)
                if cur_title:
                    cols_list.append((cur_tone, cur_title, cur_body))
                col_htmls: list[str] = []
                for ctone, ctitle, cbody in cols_list:
                    mark = "✕" if ctone == "bad" else ("✓" if ctone == "good" else ("A" if ctone == "a" else "B"))
                    col_htmls.append(
                        f'<div class="compare-col compare-{ctone}">'
                        f'<div class="compare-head"><span class="compare-mark">{mark}</span>'
                        f'<span>{render_inline(ctitle, page_is_guide)}</span></div>'
                        f'<div class="compare-body">{_render_sub(cbody)}</div></div>'
                    )
                out.append(f'<div class="compare-grid">{"".join(col_htmls)}</div>')
                continue

            if kind == "cards":
                cards_list: list[tuple[str, str, list[str]]] = []
                cur_tag, cur_title, cur_body = "", "", []
                in_f = False
                for ln in inner:
                    st_ln = ln.strip()
                    if st_ln.startswith("```"):
                        in_f = not in_f
                    if not in_f:
                        mk = re.match(r"^@card\s+(?:\[([^\]]+)\]\s+)?(.+)$", st_ln)
                        if mk:
                            if cur_title:
                                cards_list.append((cur_tag, cur_title, cur_body))
                            cur_tag = (mk.group(1) or "").strip()
                            cur_title = mk.group(2).strip()
                            cur_body = []
                            continue
                    if cur_title:
                        cur_body.append(ln)
                if cur_title:
                    cards_list.append((cur_tag, cur_title, cur_body))
                card_htmls: list[str] = []
                for tag_t, title_t, body_t in cards_list:
                    tag_html = f'<span class="decision-tag">{html.escape(tag_t)}</span>' if tag_t else ""
                    card_htmls.append(
                        f'<div class="decision-card">{tag_html}'
                        f'<div class="decision-title">{render_inline(title_t, page_is_guide)}</div>'
                        f'<div class="decision-body">{_render_sub(body_t)}</div></div>'
                    )
                out.append(f'<div class="decision-grid">{"".join(card_htmls)}</div>')
                continue

            if kind == "details":
                summary_txt = arg or "Reference Details"
                out.append(
                    f'<details class="ref-fold"><summary>{render_inline(summary_txt, page_is_guide)}</summary>'
                    f'<div class="ref-fold-body">{_render_sub(inner)}</div></details>'
                )
                continue

            # Unknown directive fallback: render inner normally
            out.append(_render_sub(inner))
            continue

        if re.match(r"^-{3,}$|^\*{3,}$", stripped):
            out.append("<hr />")
            i += 1
            continue

        # Display math block $$ ... $$
        if stripped.startswith("$$"):
            if stripped.endswith("$$") and len(stripped) > 4:
                math_expr = stripped[2:-2].strip()
                out.append(f'<div class="math-block">$${html.escape(math_expr)}$$</div>')
                i += 1
                continue
            math_lines: list[str] = []
            rest_first = stripped[2:].strip()
            if rest_first:
                math_lines.append(rest_first)
            i += 1
            while i < n and not lines[i].strip().endswith("$$"):
                math_lines.append(lines[i])
                i += 1
            if i < n:
                tail = lines[i].strip()[:-2].strip()
                if tail:
                    math_lines.append(tail)
                i += 1
            out.append(f'<div class="math-block">$${html.escape(chr(10).join(math_lines))}$$</div>')
            continue

        if stripped.startswith("```"):
            lang = stripped[3:].strip().lower()
            code_lines: list[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            raw_code = "\n".join(code_lines)
            if lang == "mermaid":
                diag_state[0] += 1
                svg_html = render_mermaid_to_svg(raw_code, diag_state[0])
                out.append(f'<figure class="diagram-card">{svg_html}</figure>')
            else:
                lang_label = lang or "text"
                out.append(
                    f'<div class="code-block"><div class="code-bar">'
                    f'<span class="code-lang">{html.escape(lang_label)}</span>'
                    f'<button class="copy-btn" type="button" data-copy>{html.escape(copy_label)}</button></div>'
                    f'<pre><code class="language-{html.escape(lang_label)}">{html.escape(raw_code)}</code></pre></div>'
                )
            continue

        m_h = re.match(r"^(#{1,4})\s+(.*)$", line)
        if m_h:
            level = len(m_h.group(1))
            raw_title = m_h.group(2).strip()
            hid = _unique_id(raw_title)
            if _collect_toc and level in (2, 3):
                toc.append({"level": level, "id": hid, "text": re.sub(r"`([^`]+)`", r"\1", raw_title)})
            out.append(
                f'<h{level} id="{hid}">{render_inline(raw_title, page_is_guide)}'
                f'<a class="anchor" href="#{hid}" aria-label="Link to section">#</a></h{level}>'
            )
            i += 1
            continue

        if stripped.startswith(">"):
            q_lines: list[str] = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(re.sub(r"^>\s?", "", lines[i].strip()))
                i += 1
            out.append(f'<blockquote class="callout"><p>{render_inline(" ".join(q_lines), page_is_guide)}</p></blockquote>')
            continue

        if "|" in line and i + 1 < n and re.match(r"^\s*\|?[\s:\-|]+\|[\s:\-|]*$", lines[i + 1]):
            def _split_row(r: str) -> list[str]:
                r = r.strip()
                if r.startswith("|"):
                    r = r[1:]
                if r.endswith("|"):
                    r = r[:-1]
                return [c.strip() for c in r.split("|")]

            headers = _split_row(line)
            i += 2
            rows: list[list[str]] = []
            while i < n and "|" in lines[i] and lines[i].strip():
                rows.append(_split_row(lines[i]))
                i += 1
            th_html = "".join(f"<th>{render_inline(h, page_is_guide)}</th>" for h in headers)
            body_html = [
                "<tr>" + "".join(f"<td>{render_inline(c, page_is_guide)}</td>" for c in row) + "</tr>"
                for row in rows
            ]
            out.append(
                f'<div class="table-wrap"><table><thead><tr>{th_html}</tr></thead>'
                f'<tbody>{"".join(body_html)}</tbody></table></div>'
            )
            continue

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

        para_lines: list[str] = [stripped]
        i += 1
        while (
            i < n
            and lines[i].strip()
            and not lines[i].strip().startswith(("#", "```", ">", "- ", "* ", ":::"))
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
    md_clean = strip_directives_for_ai(md_text)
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

    for line in md_clean.splitlines():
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
# 3. AI-Readable Document Generators (`llms.txt`, `llms-full.txt`)
# ============================================================================

def generate_llms_txt(catalog: dict[str, Any]) -> str:
    s = catalog["summary"]
    lines = [
        "# SynOP",
        "",
        "> Pure Rust-native multi-hardware (CPU / GPU / TPU / NPU) deep learning, high-throughput serving, "
        "universal RL, calibrated System-1 decisions, deep diagnostics, and cross-framework central-hub transpilation framework engineered for "
        "compile-time NULL / NaN / Inf elimination and 100% 7-language native parity.",
        "",
        "## Live Verified System Metrics",
        f"- Workspace Crates: {s['workspace_crates']} ({s['forbid_unsafe_crates']} `#![forbid(unsafe_code)]` pure-Rust crates)",
        f"- Core Operator Schema (`synop-opschema`): {s['core_ops']} core ops with 6-target SSOT codegen (7 host languages incl. Go cgo)",
        f"- Pure C99 FFI ABI (`libsynop_ffi`): {s['ffi_c99_symbols']} symbols, {s['ffi_fixed_pods']} fixed-layout `#[repr(C)]` PODs",
        f"- Live Universal RL & Post-Training Trainers: {s['live_rl_trainers']} across RL, SFT, Alignment & Distillation (7-language parity)",
        f"- SynOP Central Hub Transpiler (`synop-translate`): {s['translate_dialects']} target dialects, "
        f"{s['translate_hf_families']} HuggingFace model types, {s['translate_rewrite_ops']} canonical source-rewrite ops",
        "",
        "## Multilingual Documentation Portals (6 Languages)",
        f"- [English (Default)]({SITE_BASE_URL}/)",
        f"- [한국어 (Korean)]({SITE_BASE_URL}/ko/)",
        f"- [Français (French)]({SITE_BASE_URL}/fr/)",
        f"- [Deutsch (German)]({SITE_BASE_URL}/de/)",
        f"- [Español (Spanish)]({SITE_BASE_URL}/es/)",
        f"- [中文 (Chinese)]({SITE_BASE_URL}/zh/)",
        "",
        "## Developer Guides",
    ]
    for g in EN_UI["guides"]:
        lines.append(f"- [{g['title']}]({SITE_BASE_URL}/guides/{g['slug']}.html): {g['desc']}")
    lines.extend(["", "## Core Concept Guides"])
    for c in _all_concepts_meta():
        lines.append(f"- [{c['titles']['en']}]({SITE_BASE_URL}/concepts/{c['slug']}.html): {c['descs']['en']}")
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

    parts.append(f"\n## {s['live_rl_trainers']} Live Post-Training & RL Trainers")
    for t in catalog["rl_trainers"]:
        parts.append(f"- `{t['name']}` (family: `{t['family']}`)")

    parts.append("\n## SynOP Central Hub Transpiler (`synop-translate`)")
    parts.append(f"- Target Dialects ({len(catalog['translate']['dialects'])}): {', '.join(catalog['translate']['dialects'])}")
    parts.append(f"- Supported HF Config Types ({len(catalog['translate']['hf_families'])}): {', '.join(catalog['translate']['hf_families'])}")
    parts.append(
        f"- Canonical Hub Rewrite Ops ({len(catalog['translate']['rewrite_ops'])}): "
        + ", ".join(r["canonical_key"] for r in catalog["translate"]["rewrite_ops"])
    )

    for g in EN_UI["guides"]:
        md_path = GUIDES_DIR / f"{g['slug']}.md"
        if md_path.exists():
            parts.append("\n" + "=" * 78)
            parts.append(f"SOURCE: docs/guides/{g['slug']}.md — {g['title']}")
            parts.append("=" * 78 + "\n")
            parts.append(strip_directives_for_ai(md_path.read_text(encoding="utf-8")).strip())

    for c in EXTRA_CONCEPTS_META:
        c_path = DOCS_DIR / "concepts" / f"{c['slug']}.md"
        if c_path.exists():
            parts.append("\n" + "=" * 78)
            parts.append(f"SOURCE: docs/concepts/{c['slug']}.md — {c['titles']['en']}")
            parts.append("=" * 78 + "\n")
            parts.append(strip_directives_for_ai(c_path.read_text(encoding="utf-8")).strip())

    return "\n".join(parts) + "\n"


# ============================================================================
# 4. Refined Zero-Purple Editorial Design System (Forged Rust Copper + Carbon + Warm Stone)
# ============================================================================

SITE_CSS = """\
:root {
  /* Light Theme (Default): Warm Alabaster Editorial Paper + Burnished Copper + Deep Teal */
  --bg: #f9f8f4;
  --bg-elev: rgba(255, 255, 255, 0.90);
  --bg-surface: #ffffff;
  --bg-card: #ffffff;
  --bg-code: #f3f1eb;
  --border: #e5e1d8;
  --border-strong: #cfc9bc;
  --text: #15181d;
  --text-muted: #565f6c;
  --accent: #c4491b;
  --accent-hover: #a63b14;
  --accent-soft: rgba(196, 73, 27, 0.09);
  --teal: #0f766e;
  --teal-soft: rgba(15, 118, 110, 0.10);
  --danger: #c43838;
  --danger-soft: rgba(196, 56, 56, 0.09);
  --grid-dot: rgba(21, 24, 29, 0.07);
  --shadow: 0 12px 30px rgba(21, 24, 29, 0.07);
  --radius: 11px;
  --font-sans: "Plus Jakarta Sans", "Inter", "Noto Sans KR", "Noto Sans SC", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  --font-mono: "JetBrains Mono", "Fira Code", ui-monospace, SFMono-Regular, Menlo, monospace;
}
[data-theme="dark"] {
  /* Dark Theme: Deep Neutral Carbon + Forged Rust Copper + Precision Teal */
  --bg: #0b0d10;
  --bg-elev: rgba(15, 18, 22, 0.88);
  --bg-surface: #12151b;
  --bg-card: #151920;
  --bg-code: #0e1116;
  --border: #222730;
  --border-strong: #323a46;
  --text: #eef1f5;
  --text-muted: #939da9;
  --accent: #e46c37;
  --accent-hover: #f2824f;
  --accent-soft: rgba(228, 108, 55, 0.13);
  --teal: #2ea89c;
  --teal-soft: rgba(46, 168, 156, 0.13);
  --danger: #e05252;
  --danger-soft: rgba(224, 82, 82, 0.12);
  --grid-dot: rgba(255, 255, 255, 0.055);
  --shadow: 0 18px 40px rgba(0, 0, 0, 0.42);
}
* { box-sizing: border-box; }
html {
  scroll-behavior: smooth;
  overflow-x: clip;
  -webkit-text-size-adjust: 100%;
}
body {
  margin: 0;
  font-family: var(--font-sans);
  background: var(--bg);
  color: var(--text);
  line-height: 1.72;
  font-size: 15.5px;
  overflow-x: clip;
  -webkit-font-smoothing: antialiased;
}
body.drawer-open { overflow: hidden; }
a { color: var(--accent); text-decoration: none; transition: color 0.14s ease; }
a:hover { color: var(--accent-hover); text-decoration: underline; }
code {
  font-family: var(--font-mono);
  font-size: 0.86em;
  background: var(--bg-code);
  border: 1px solid var(--border);
  border-radius: 5px;
  padding: 0.12em 0.4em;
  overflow-wrap: anywhere;
  word-break: break-word;
}
pre code {
  border: none; background: transparent; padding: 0; font-size: 0.845rem;
  overflow-wrap: normal; word-break: normal;
}
h1, h2, h3, h4 { scroll-margin-top: 78px; }

/* Sticky Glass Topbar */
.topbar {
  position: sticky; top: 0; z-index: 40;
  display: flex; align-items: center; justify-content: space-between; gap: 1rem;
  height: 62px; padding: 0 1.5rem;
  background: var(--bg-elev);
  border-bottom: 1px solid var(--border);
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
}
.brand {
  display: inline-flex; align-items: center; gap: 0.6rem;
  font-weight: 800; font-size: 1.05rem; color: var(--text); letter-spacing: -0.02em;
}
.brand:hover { text-decoration: none; color: var(--text); }
.brand-logo {
  width: 26px; height: 26px; border-radius: 6px; object-fit: contain;
  background: var(--bg-card); border: 1px solid var(--border); padding: 2px;
}
.brand-badge {
  font-family: var(--font-mono); font-size: 0.69rem; font-weight: 700;
  padding: 0.16rem 0.48rem; border-radius: 999px;
  background: var(--accent-soft); color: var(--accent);
  border: 1px solid var(--border);
}
.top-nav { display: flex; align-items: center; gap: 1.25rem; font-size: 0.9rem; }
.top-nav a { color: var(--text-muted); font-weight: 500; }
.top-nav a:hover, .top-nav a.active { color: var(--text); text-decoration: none; }
.top-nav a.active { box-shadow: inset 0 -2px 0 var(--accent); padding: 0.25rem 0; }
.top-actions { display: flex; align-items: center; gap: 0.55rem; }

.search-trigger, .theme-btn, .menu-btn, .lang-select {
  background: var(--bg-card); color: var(--text); border: 1px solid var(--border);
  border-radius: 8px; padding: 0.38rem 0.68rem; cursor: pointer; font-size: 0.84rem;
  font-family: var(--font-sans); font-weight: 500; min-height: 36px;
  display: inline-flex; align-items: center; justify-content: center; gap: 0.42rem;
  transition: border-color 0.14s ease, background 0.14s ease;
  -webkit-tap-highlight-color: transparent;
}
.search-trigger:hover, .theme-btn:hover, .lang-select:hover, .menu-btn:hover { border-color: var(--accent); }
.lang-select { padding-right: 0.55rem; outline: none; max-width: 140px; }
.icon-svg { width: 16px; height: 16px; flex-shrink: 0; stroke: currentColor; fill: none; stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; }
.kbd {
  font-family: var(--font-mono); font-size: 0.7rem; color: var(--text-muted);
  border: 1px solid var(--border); border-radius: 4px; padding: 0.04rem 0.3rem;
}
.menu-btn { display: none; }
.drawer-header { display: none; }
.sidebar-backdrop {
  position: fixed; inset: 0; background: rgba(0, 0, 0, 0.58);
  z-index: 48; opacity: 0; pointer-events: none;
  transition: opacity 0.2s ease; backdrop-filter: blur(3px);
}
.sidebar-backdrop.open { opacity: 1; pointer-events: auto; }

/* Mobile Collapsible On-This-Page TOC */
.mobile-toc {
  display: none;
  margin: 0 0 1.4rem;
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  overflow: hidden;
}
.mobile-toc summary {
  list-style: none;
  display: flex; align-items: center; justify-content: space-between;
  padding: 0.72rem 1rem; cursor: pointer; font-weight: 650; font-size: 0.88rem;
  color: var(--text); user-select: none; -webkit-tap-highlight-color: transparent;
}
.mobile-toc summary::-webkit-details-marker { display: none; }
.mobile-toc summary::after {
  content: "+"; font-family: var(--font-mono); font-size: 1rem; color: var(--accent);
}
.mobile-toc[open] summary::after { content: "−"; }
.mobile-toc-list {
  border-top: 1px solid var(--border);
  padding: 0.55rem 0.85rem 0.8rem;
  max-height: 46vh; overflow-y: auto; -webkit-overflow-scrolling: touch;
}
.mobile-toc-list a {
  display: block; padding: 0.38rem 0.45rem; border-radius: 6px;
  color: var(--text-muted); font-size: 0.85rem; line-height: 1.4;
}
.mobile-toc-list a.lvl-3 { padding-left: 1.15rem; font-size: 0.81rem; }
.mobile-toc-list a:active, .mobile-toc-list a:hover { background: var(--accent-soft); color: var(--accent); text-decoration: none; }

/* Back-to-top Floating Pill */
.back-to-top {
  position: fixed; right: 1rem; bottom: calc(1rem + env(safe-area-inset-bottom, 0px));
  z-index: 35; width: 42px; height: 42px; border-radius: 999px;
  background: var(--bg-card); color: var(--text); border: 1px solid var(--border-strong);
  box-shadow: var(--shadow); cursor: pointer;
  display: flex; align-items: center; justify-content: center;
  opacity: 0; pointer-events: none; transform: translateY(10px);
  transition: opacity 0.18s ease, transform 0.18s ease, border-color 0.15s ease;
}
.back-to-top.visible { opacity: 1; pointer-events: auto; transform: translateY(0); }
.back-to-top:hover { border-color: var(--accent); color: var(--accent); }

/* 3-Column Editorial Layout */
.layout {
  display: grid;
  grid-template-columns: 278px minmax(0, 1fr) 236px;
  max-width: 1480px;
  margin: 0 auto;
  min-height: calc(100vh - 62px);
}
.layout.wide { grid-template-columns: 278px minmax(0, 1fr); }

.sidebar {
  border-right: 1px solid var(--border);
  padding: 1.4rem 0.95rem 2.5rem;
  position: sticky; top: 62px; height: calc(100vh - 62px); overflow-y: auto;
  background: var(--bg);
}
.nav-group { margin-bottom: 1.35rem; }
.nav-group-title {
  font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.09em;
  color: var(--text-muted); font-weight: 700; margin: 0 0 0.48rem 0.6rem;
}
.sidebar a {
  display: block; padding: 0.44rem 0.68rem; border-radius: 8px;
  color: var(--text-muted); font-size: 0.88rem; margin-bottom: 2px;
  border-left: 2px solid transparent;
}
.sidebar a:hover { background: var(--bg-card); color: var(--text); text-decoration: none; }
.sidebar a.active {
  background: var(--accent-soft); color: var(--accent);
  font-weight: 650; border-left-color: var(--accent);
}

.content { padding: 2.2rem 2.9rem 4.5rem; min-width: 0; max-width: 1020px; }
.layout.wide .content { max-width: 1120px; }
.content h1 { font-size: 2.08rem; line-height: 1.22; margin: 0 0 1rem; letter-spacing: -0.025em; font-weight: 800; }
.content h2 {
  font-size: 1.35rem; margin: 2.4rem 0 0.85rem; padding-bottom: 0.45rem;
  border-bottom: 1px solid var(--border); letter-spacing: -0.015em; font-weight: 750;
}
.content h3 { font-size: 1.08rem; margin: 1.55rem 0 0.5rem; font-weight: 700; }
.anchor { opacity: 0; margin-left: 0.4rem; font-weight: 400; color: var(--text-muted); }
h1:hover .anchor, h2:hover .anchor, h3:hover .anchor { opacity: 1; }
hr { border: none; border-top: 1px solid var(--border); margin: 2rem 0; }

.toc {
  padding: 1.6rem 1.05rem; position: sticky; top: 62px; height: calc(100vh - 62px);
  overflow-y: auto; border-left: 1px solid var(--border); font-size: 0.82rem;
}
.toc-title {
  font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.09em;
  color: var(--text-muted); font-weight: 700; margin-bottom: 0.65rem;
}
.toc a { display: block; color: var(--text-muted); padding: 0.25rem 0; line-height: 1.45; }
.toc a.lvl-3 { padding-left: 0.9rem; font-size: 0.79rem; }
.toc a:hover { color: var(--accent); text-decoration: none; }

/* Architectural Hero (Clean Engineered Dot Grid) */
.hero {
  position: relative;
  background-color: var(--bg-surface);
  background-image: radial-gradient(var(--grid-dot) 1.15px, transparent 1.15px);
  background-size: 20px 20px;
  border: 1px solid var(--border);
  border-top: 3px solid var(--accent);
  border-radius: 14px;
  padding: 2.2rem 2.4rem;
  margin-bottom: 1.9rem;
  box-shadow: var(--shadow);
}
.hero-kicker {
  display: inline-flex; align-items: center; gap: 0.5rem;
  font-family: var(--font-mono); font-size: 0.75rem; font-weight: 600;
  color: var(--teal); background: var(--teal-soft);
  border: 1px solid var(--border); border-radius: 999px;
  padding: 0.22rem 0.7rem; margin-bottom: 0.95rem;
}
.hero-head { display: flex; align-items: center; gap: 1rem; margin-bottom: 0.7rem; }
.hero-logo {
  width: 52px; height: 52px; border-radius: 12px; object-fit: contain;
  background: var(--bg-card); border: 1px solid var(--border); padding: 5px;
  flex-shrink: 0;
}
.hero h1 { font-size: 2.35rem; margin: 0; line-height: 1.16; }
.hero p { color: var(--text-muted); font-size: 1.03rem; max-width: 780px; margin: 0.5rem 0 1.4rem; }
.hero-actions { display: flex; flex-wrap: wrap; gap: 0.65rem; }

.btn {
  display: inline-flex; align-items: center; gap: 0.45rem;
  padding: 0.6rem 1.1rem; border-radius: 9px; font-weight: 650; font-size: 0.89rem;
  border: 1px solid var(--border-strong); background: var(--bg-card); color: var(--text);
  transition: transform 0.12s ease, border-color 0.14s ease, background 0.14s ease;
}
.btn:hover { text-decoration: none; border-color: var(--accent); color: var(--text); transform: translateY(-1px); }
.btn.primary {
  background: var(--accent); color: #ffffff; border-color: transparent;
}
.btn.primary:hover { background: var(--accent-hover); color: #ffffff; }

/* Metrics Strip */
.stats-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(158px, 1fr));
  gap: 0.85rem; margin: 1.5rem 0 2.2rem;
}
.stat-card {
  background: var(--bg-card); border: 1px solid var(--border);
  border-top: 2px solid var(--border-strong);
  border-radius: var(--radius); padding: 1rem 1.1rem;
  transition: border-top-color 0.16s ease;
}
.stat-card:hover { border-top-color: var(--accent); }
.stat-val {
  font-family: var(--font-mono); font-variant-numeric: tabular-nums;
  font-size: 1.62rem; font-weight: 800; color: var(--text); line-height: 1.15;
}
.stat-val span { color: var(--accent); }
.stat-lbl { font-size: 0.79rem; color: var(--text-muted); margin-top: 0.3rem; font-weight: 500; }

/* Feature Cards */
.card-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 270px), 1fr));
  gap: 1rem; margin: 1.1rem 0 2rem;
}
.card {
  display: flex; flex-direction: column; justify-content: space-between;
  background: var(--bg-card); border: 1px solid var(--border);
  border-radius: var(--radius); padding: 1.2rem 1.3rem;
  transition: border-color 0.15s ease, transform 0.15s ease, box-shadow 0.15s ease;
}
.card:hover {
  border-color: var(--accent); transform: translateY(-2px);
  box-shadow: var(--shadow); text-decoration: none;
}
.card h3 { margin: 0 0 0.45rem; color: var(--text); font-size: 0.99rem; font-weight: 700; }
.card p { margin: 0; color: var(--text-muted); font-size: 0.87rem; line-height: 1.55; }

/* Code Blocks & Language Tabs */
.code-block {
  border: 1px solid var(--border); border-radius: var(--radius);
  background: var(--bg-code); margin: 1.05rem 0; overflow: hidden;
}
.code-bar {
  display: flex; justify-content: space-between; align-items: center;
  padding: 0.4rem 0.9rem; border-bottom: 1px solid var(--border);
  background: var(--bg-surface);
  font-family: var(--font-mono); font-size: 0.74rem; color: var(--text-muted);
}
.code-lang { text-transform: uppercase; letter-spacing: 0.05em; font-weight: 600; }
.copy-btn {
  background: var(--bg-card); color: var(--text-muted); border: 1px solid var(--border);
  border-radius: 6px; padding: 0.16rem 0.55rem; font-size: 0.72rem; cursor: pointer;
  font-family: var(--font-sans); font-weight: 600;
}
.copy-btn:hover { color: var(--accent); border-color: var(--accent); }
.code-block pre { margin: 0; padding: 1rem 1.15rem; overflow-x: auto; -webkit-overflow-scrolling: touch; line-height: 1.56; }

.tabs-bar { display: flex; flex-wrap: wrap; gap: 0.35rem; margin-bottom: 0.4rem; }
.tab-btn {
  background: var(--bg-card); color: var(--text-muted); border: 1px solid var(--border);
  border-radius: 8px; padding: 0.42rem 0.85rem; white-space: nowrap; flex-shrink: 0;
  cursor: pointer; font-weight: 600; font-size: 0.83rem; font-family: var(--font-sans);
  transition: all 0.14s ease;
}
.tab-btn:hover { border-color: var(--border-strong); color: var(--text); }
.tab-btn.active { background: var(--accent-soft); color: var(--accent); border-color: var(--accent); }
.tab-panel { display: none; }
.tab-panel.active { display: block; }

.dev-lang-strip {
  display: flex; flex-wrap: wrap; align-items: center; gap: 0.45rem;
  margin: 0.75rem 0 1.25rem; padding: 0.72rem 0.9rem;
  background: var(--bg-surface); border: 1px solid var(--border); border-radius: var(--radius);
}
.dev-lang-label {
  font-size: 0.8rem; font-weight: 700; color: var(--text-muted); margin-right: 0.35rem; white-space: nowrap;
}
.dev-lang-btn {
  background: var(--bg-card); color: var(--text-muted); border: 1px solid var(--border);
  border-radius: 999px; padding: 0.34rem 0.82rem; font-size: 0.82rem; font-weight: 600;
  font-family: var(--font-sans); cursor: pointer; white-space: nowrap; transition: all 0.14s ease;
}
.dev-lang-btn:hover { border-color: var(--border-strong); color: var(--text); }
.dev-lang-btn.active { background: var(--accent); color: #fff; border-color: var(--accent); }
.lang-only { display: none; }
.lang-only.active { display: block; }
.code-step-title { font-size: 0.96rem; font-weight: 700; margin: 1.15rem 0 0.35rem; color: var(--text); }
.code-step-desc { font-size: 0.86rem; color: var(--text-muted); margin: 0 0 0.45rem; }

/* Tables & Callouts */
.table-wrap {
  overflow-x: auto; -webkit-overflow-scrolling: touch;
  margin: 1.05rem 0 1.5rem; border: 1px solid var(--border); border-radius: var(--radius); background: var(--bg-card);
}
table { width: 100%; border-collapse: collapse; font-size: 0.875rem; }
th, td { padding: 0.68rem 0.9rem; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; }
th { background: var(--bg-surface); font-weight: 700; color: var(--text); font-size: 0.82rem; letter-spacing: 0.02em; }
tr:last-child td { border-bottom: none; }
tbody tr:hover { background: var(--accent-soft); }

.callout {
  margin: 1.2rem 0; padding: 0.92rem 1.15rem;
  border-left: 3px solid var(--teal); background: var(--teal-soft);
  border-radius: 0 9px 9px 0;
}
.callout p { margin: 0; }
.math-block {
  margin: 1.1rem 0;
  padding: 0.95rem 1.2rem;
  background: var(--bg-surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  overflow-x: auto;
  -webkit-overflow-scrolling: touch;
  text-align: center;
  font-family: var(--font-mono);
  font-size: 0.92rem;
}
.katex-display {
  overflow-x: auto;
  overflow-y: hidden;
  -webkit-overflow-scrolling: touch;
  padding: 0.18rem 0;
}
.math {
  font-family: var(--font-mono);
  font-size: 0.9em;
  color: var(--text);
}
.diagram-card {
  background: var(--bg-surface);
  background-image: radial-gradient(var(--grid-dot) 1px, transparent 1px);
  background-size: 16px 16px;
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 1.15rem 1rem;
  margin: 1.25rem 0 1.6rem;
  overflow-x: auto;
  -webkit-overflow-scrolling: touch;
  text-align: center;
}
.synop-diagram {
  max-width: 100%;
  height: auto;
  display: block;
  margin: 0 auto;
}
.dg-box {
  fill: var(--bg-card);
  stroke: var(--border-strong);
  stroke-width: 1.25;
}
.dg-box-safe {
  fill: var(--teal-soft);
  stroke: var(--teal);
  stroke-width: 1.45;
}
.dg-box-warn {
  fill: var(--danger-soft);
  stroke: var(--danger);
  stroke-width: 1.45;
}
.dg-box-decision {
  fill: var(--accent-soft);
  stroke: var(--accent);
  stroke-width: 1.6;
}
.dg-bar-copper { fill: var(--accent); }
.dg-bar-teal { fill: var(--teal); }
.dg-bar-warn { fill: var(--danger); }
.dg-edge {
  fill: none;
  stroke: var(--border-strong);
  stroke-width: 1.65;
}
.dg-edge-dashed { stroke-dasharray: 5 4; }
.dg-arrow-head { fill: var(--accent); }
.dg-arrow-teal { fill: var(--teal); }
.dg-subgraph rect {
  fill: var(--bg-card);
  fill-opacity: 0.45;
  stroke: var(--border-strong);
  stroke-width: 1.2;
  stroke-dasharray: 5 4;
}
.dg-subgraph text {
  fill: var(--accent);
  font-family: var(--font-mono);
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: 0.04em;
  text-transform: uppercase;
}
.dg-lifeline {
  stroke: var(--border-strong);
  stroke-width: 1.3;
  stroke-dasharray: 4 4;
}
.dg-step-dot { fill: var(--accent); }
.dg-step-num {
  fill: #ffffff !important;
  font-family: var(--font-mono);
  font-size: 9.5px !important;
  font-weight: 700;
}
.dg-seq-note rect {
  fill: var(--teal-soft);
  stroke: var(--teal);
  stroke-width: 1.1;
}
.dg-seq-note text {
  fill: var(--text);
  font-family: var(--font-sans);
  font-size: 10.8px;
  font-weight: 600;
}
.dg-seq-lbl {
  fill: var(--text-muted);
  font-family: var(--font-sans);
  font-size: 10.8px;
  font-weight: 600;
}

/* Editorial UI Directives: TL;DR Blueprint, Procedural Stepper, Compare Grid, Decision Cards, Collapsible Reference */
.tldr-strip {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 210px), 1fr));
  gap: 0.75rem;
  margin: 1rem 0 1.8rem;
  padding: 0.95rem;
  background: var(--bg-surface);
  border: 1px solid var(--border);
  border-top: 3px solid var(--accent);
  border-radius: var(--radius);
}
.tldr-cell {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 0.72rem 0.85rem;
}
.tldr-k {
  font-family: var(--font-mono);
  font-size: 0.71rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--accent);
  margin-bottom: 0.3rem;
}
.tldr-v {
  font-size: 0.87rem;
  line-height: 1.5;
  color: var(--text);
}

.stepper {
  position: relative;
  margin: 1.25rem 0 1.75rem;
  padding-left: 0.25rem;
}
.step-item {
  position: relative;
  display: grid;
  grid-template-columns: 34px minmax(0, 1fr);
  gap: 0.95rem;
  padding-bottom: 1.35rem;
}
.step-item:last-child { padding-bottom: 0; }
.step-item:not(:last-child)::before {
  content: "";
  position: absolute;
  left: 16px;
  top: 34px;
  bottom: 0;
  width: 2px;
  background: var(--border);
}
.step-badge {
  width: 34px; height: 34px;
  border-radius: 999px;
  background: var(--accent-soft);
  border: 1.5px solid var(--accent);
  color: var(--accent);
  font-family: var(--font-mono);
  font-size: 0.78rem;
  font-weight: 700;
  display: flex; align-items: center; justify-content: center;
  flex-shrink: 0;
  position: relative; z-index: 1;
}
.step-content {
  min-width: 0;
  padding-top: 0.18rem;
}
.step-title {
  font-size: 1rem;
  font-weight: 700;
  color: var(--text);
  margin: 0 0 0.45rem;
  line-height: 1.35;
}
.step-content > p:first-of-type { margin-top: 0; }
.step-content > :last-child { margin-bottom: 0; }

.compare-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 0.95rem;
  margin: 1.2rem 0 1.65rem;
}
.compare-col {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  overflow: hidden;
  min-width: 0;
}
.compare-head {
  display: flex; align-items: center; gap: 0.5rem;
  padding: 0.62rem 0.95rem;
  font-size: 0.86rem; font-weight: 700;
  border-bottom: 1px solid var(--border);
}
.compare-mark {
  width: 20px; height: 20px; border-radius: 5px;
  display: inline-flex; align-items: center; justify-content: center;
  font-family: var(--font-mono); font-size: 0.75rem; font-weight: 800; flex-shrink: 0;
}
.compare-bad .compare-head { background: var(--danger-soft); color: var(--danger); }
.compare-bad .compare-mark { background: var(--danger); color: #fff; }
.compare-good .compare-head { background: var(--teal-soft); color: var(--teal); }
.compare-good .compare-mark { background: var(--teal); color: #fff; }
.compare-a .compare-head { background: var(--accent-soft); color: var(--accent); }
.compare-a .compare-mark { background: var(--accent); color: #fff; }
.compare-b .compare-head { background: var(--teal-soft); color: var(--teal); }
.compare-b .compare-mark { background: var(--teal); color: #fff; }
.compare-body { padding: 0.82rem 0.95rem; font-size: 0.89rem; }
.compare-body > :first-child { margin-top: 0; }
.compare-body > :last-child { margin-bottom: 0; }

.decision-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 220px), 1fr));
  gap: 0.85rem;
  margin: 1.15rem 0 1.6rem;
}
.decision-card {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 0.9rem 1rem;
  min-width: 0;
}
.decision-tag {
  display: inline-block;
  font-family: var(--font-mono);
  font-size: 0.68rem;
  font-weight: 700;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  color: var(--teal);
  background: var(--teal-soft);
  border: 1px solid var(--border);
  border-radius: 999px;
  padding: 0.12rem 0.5rem;
  margin-bottom: 0.45rem;
}
.decision-title {
  font-size: 0.94rem;
  font-weight: 700;
  color: var(--text);
  margin-bottom: 0.35rem;
}
.decision-body { font-size: 0.86rem; color: var(--text-muted); line-height: 1.52; }
.decision-body > :first-child { margin-top: 0; }
.decision-body > :last-child { margin-bottom: 0; }

.ref-fold {
  margin: 1.15rem 0 1.45rem;
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  overflow: hidden;
}
.ref-fold summary {
  list-style: none;
  display: flex; align-items: center; justify-content: space-between; gap: 0.75rem;
  padding: 0.78rem 1rem;
  cursor: pointer;
  font-weight: 700;
  font-size: 0.9rem;
  color: var(--text);
  background: var(--bg-surface);
  user-select: none;
  -webkit-tap-highlight-color: transparent;
}
.ref-fold summary::-webkit-details-marker { display: none; }
.ref-fold summary::after {
  content: "+";
  font-family: var(--font-mono);
  font-size: 1.05rem;
  color: var(--accent);
  flex-shrink: 0;
}
.ref-fold[open] summary { border-bottom: 1px solid var(--border); }
.ref-fold[open] summary::after { content: "−"; }
.ref-fold-body { padding: 0.9rem 1rem 0.5rem; }
.ref-fold-body > :first-child { margin-top: 0; }

.reading-path {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 195px), 1fr));
  gap: 0.75rem;
  margin: 1rem 0 1.8rem;
}
.path-step {
  display: block;
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 0.85rem 0.95rem;
  color: var(--text);
  transition: border-color 0.15s ease, transform 0.14s ease;
}
.path-step:hover { border-color: var(--accent); transform: translateY(-2px); text-decoration: none; }
.path-num {
  font-family: var(--font-mono);
  font-size: 0.72rem;
  font-weight: 700;
  color: var(--accent);
  margin-bottom: 0.25rem;
}
.path-title { font-weight: 700; font-size: 0.92rem; margin-bottom: 0.2rem; }
.path-desc { font-size: 0.8rem; color: var(--text-muted); line-height: 1.42; }

/* PyTorch-Style Multi-Language Command & API Reference UI (Zero Purple) */
.ref-breadcrumb { margin-bottom: 0.7rem; font-size: 0.84rem; font-weight: 600; }
.ref-cat-card { display: flex; flex-direction: column; gap: 0.3rem; }
.ref-cat-top { display: flex; justify-content: flex-end; }
.cell-sub { font-size: 0.78rem; color: var(--text-muted); margin-top: 0.2rem; line-height: 1.4; }
.cmd-cell { display: flex; align-items: center; justify-content: space-between; gap: 0.5rem; }
.cmd-cell code { flex: 1; min-width: 0; }
.copy-mini {
  background: var(--bg-surface); color: var(--text-muted); border: 1px solid var(--border);
  border-radius: 6px; padding: 0.16rem 0.5rem; font-size: 0.72rem; font-weight: 600;
  cursor: pointer; flex-shrink: 0; font-family: var(--font-sans);
}
.copy-mini:hover { border-color: var(--accent); color: var(--accent); }

.lang-filter-bar {
  display: flex; flex-wrap: wrap; gap: 0.42rem; margin: 0.8rem 0 0.85rem;
}
.lang-pill {
  background: var(--bg-card); color: var(--text-muted); border: 1px solid var(--border);
  border-radius: 999px; padding: 0.34rem 0.78rem; font-size: 0.8rem; font-weight: 600;
  cursor: pointer; font-family: var(--font-sans); white-space: nowrap; flex-shrink: 0;
  transition: all 0.14s ease;
}
.lang-pill:hover { border-color: var(--accent); color: var(--text); }
.lang-pill.active { background: var(--accent-soft); border-color: var(--accent); color: var(--accent); }

.lang-badge {
  display: inline-block; font-family: var(--font-mono); font-size: 0.71rem; font-weight: 700;
  padding: 0.16rem 0.52rem; border-radius: 6px; border: 1px solid var(--border); white-space: nowrap;
}
.badge-cli { background: rgba(148, 163, 184, 0.14); color: var(--text); border-color: var(--border-strong); }
.badge-rust { background: var(--accent-soft); color: var(--accent); border-color: rgba(228, 108, 55, 0.35); }
.badge-python { background: rgba(46, 168, 156, 0.14); color: var(--teal); border-color: rgba(46, 168, 156, 0.35); }
.badge-ts { background: rgba(56, 140, 198, 0.14); color: #388cc6; border-color: rgba(56, 140, 198, 0.35); }
.badge-cpp { background: rgba(202, 138, 4, 0.14); color: #d49b1a; border-color: rgba(202, 138, 4, 0.35); }
.badge-c99 { background: rgba(168, 132, 86, 0.16); color: #b98b54; border-color: rgba(168, 132, 86, 0.35); }
.badge-csharp { background: rgba(68, 157, 102, 0.14); color: #3ea86b; border-color: rgba(68, 157, 102, 0.35); }
.badge-java { background: rgba(217, 95, 67, 0.14); color: #df6a4f; border-color: rgba(217, 95, 67, 0.35); }
.badge-go { background: rgba(0, 173, 216, 0.14); color: #0095bd; border-color: rgba(0, 173, 216, 0.35); }

/* Individual PyTorch-Style Command / API Specification Cards */
.ref-top-links {
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
  gap: 0.6rem; margin-bottom: 0.85rem; font-size: 0.84rem; font-weight: 600;
}
.api-entry {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-left: 3px solid var(--accent);
  border-radius: var(--radius);
  padding: 1rem 1.1rem;
  margin: 0.9rem 0 1.2rem;
}
.api-entry-head {
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
  gap: 0.5rem; margin-bottom: 0.55rem;
}
.api-entry-title { display: flex; flex-wrap: wrap; align-items: center; gap: 0.45rem; }
.api-entry-title code { font-size: 0.96rem; font-weight: 700; color: var(--text); }
.api-sig-bar {
  background: var(--bg-code);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 0.48rem 0.72rem;
  margin-bottom: 0.65rem;
  overflow-x: auto; -webkit-overflow-scrolling: touch;
  font-size: 0.84rem;
}
.api-sig-bar code { border: none; background: transparent; padding: 0; white-space: nowrap; }
.api-meta-lbl {
  display: inline-block;
  font-family: var(--font-mono);
  font-size: 0.7rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--accent);
  margin-right: 0.4rem;
}
.api-desc { margin: 0 0 0.5rem; font-size: 0.91rem; line-height: 1.62; color: var(--text); }
.api-params { font-size: 0.84rem; color: var(--text-muted); line-height: 1.5; margin-bottom: 0.35rem; }
.api-lang-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 240px), 1fr));
  gap: 0.55rem;
}
.api-lang-cell {
  background: var(--bg-surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 0.52rem 0.68rem;
  min-width: 0;
}
.api-lang-top {
  display: flex; align-items: center; justify-content: space-between;
  gap: 0.4rem; margin-bottom: 0.32rem;
}
.api-lang-cell code {
  display: block; font-size: 0.78rem; border: none; background: transparent; padding: 0;
  overflow-wrap: anywhere;
}
.api-ex-fold { margin-top: 0.7rem; }
.api-ex-fold summary {
  cursor: pointer; font-size: 0.81rem; font-weight: 700; color: var(--teal);
  user-select: none;
}
.api-ex-fold .code-block { margin-top: 0.45rem; margin-bottom: 0; }

/* Dedicated 1-Item-Per-Page Reference Specs & Concept Primers */
.spec-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(min(100%, 248px), 1fr));
  gap: 0.78rem;
  margin: 0.7rem 0 1.5rem;
}
.spec-card {
  display: flex; flex-direction: column; gap: 0.35rem;
  background: var(--bg-card); border: 1px solid var(--border);
  border-radius: var(--radius); padding: 0.85rem 0.95rem;
  color: var(--text); text-decoration: none;
  transition: border-color 0.14s ease, transform 0.14s ease;
}
.spec-card:hover { border-color: var(--accent); transform: translateY(-2px); text-decoration: none; }
.spec-card-top { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 0.35rem; }
.spec-card-name code {
  font-size: 0.92rem; font-weight: 700; color: var(--text);
  border: none; background: transparent; padding: 0;
}
.spec-card-desc {
  margin: 0; font-size: 0.82rem; line-height: 1.48; color: var(--text-muted); flex: 1;
}
.spec-card-cta { font-size: 0.78rem; font-weight: 700; color: var(--accent); margin-top: 0.15rem; }
.spec-hero-badges { display: flex; flex-wrap: wrap; gap: 0.42rem; margin-bottom: 0.55rem; }
.spec-title code {
  font-size: inherit; border: none; background: transparent; padding: 0; color: var(--text);
}
.spec-lead { font-size: 1.02rem; line-height: 1.65; color: var(--text); margin: 0.4rem 0 1.25rem; }
.pill-teal { background: var(--teal-soft); color: var(--teal); border-color: rgba(46, 168, 156, 0.35); }
.rel-chip-row { display: flex; flex-wrap: wrap; gap: 0.5rem; margin: 0.6rem 0 1.6rem; }
.rel-chip {
  background: var(--bg-card); border: 1px solid var(--border); border-radius: 999px;
  padding: 0.32rem 0.8rem; font-size: 0.83rem; font-weight: 600; color: var(--text);
}
.rel-chip:hover { border-color: var(--accent); color: var(--accent); text-decoration: none; }
.rel-chip code { border: none; background: transparent; padding: 0; font-size: 0.82rem; }

/* Fixed-Layout 179 POD Field & Offset Explorer */
.pod-list { display: flex; flex-direction: column; gap: 0.55rem; margin-top: 0.75rem; }
.pod-card { margin: 0; }
.pod-card summary { gap: 0.6rem; flex-wrap: wrap; }
.pod-sum-left, .pod-sum-right { display: inline-flex; align-items: center; gap: 0.45rem; flex-wrap: wrap; }
.pod-sum-right { margin-left: auto; }
.dg-edge-label rect {
  fill: var(--bg-surface);
  stroke: var(--border-strong);
  stroke-width: 1;
}
.dg-edge-label text {
  fill: var(--text-muted);
  font-family: var(--font-sans);
  font-size: 10.5px;
  font-weight: 600;
}
.dg-title {
  fill: var(--text);
  font-family: var(--font-sans);
  font-size: 12.2px;
  font-weight: 700;
}
.dg-sub {
  fill: var(--text-muted);
  font-family: var(--font-mono);
  font-size: 10.6px;
  font-weight: 500;
}
.arch-gallery {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 340px), 1fr));
  gap: 1.1rem;
  margin: 1.2rem 0 2rem;
}
.arch-fig {
  margin: 0;
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  overflow: hidden;
}
.arch-fig img {
  display: block;
  width: 100%;
  height: auto;
  background: #ffffff;
  padding: 0.65rem;
}
.arch-fig figcaption {
  padding: 0.7rem 0.95rem;
  font-size: 0.84rem;
  font-weight: 600;
  color: var(--text-muted);
  border-top: 1px solid var(--border);
}

/* Prev / Next */
.pager {
  display: flex; justify-content: space-between; gap: 1rem;
  margin-top: 3.2rem; padding-top: 1.5rem; border-top: 1px solid var(--border);
}
.pager a {
  background: var(--bg-card); border: 1px solid var(--border);
  border-radius: 10px; padding: 0.72rem 1.05rem; font-size: 0.89rem; font-weight: 600; color: var(--text);
}
.pager a:hover { border-color: var(--accent); color: var(--accent); text-decoration: none; }

/* Search Modal */
.modal-backdrop {
  position: fixed; inset: 0; background: rgba(0, 0, 0, 0.65); z-index: 80;
  display: none; align-items: flex-start; justify-content: center; padding-top: 10vh;
  backdrop-filter: blur(4px);
}
.modal-backdrop.open { display: flex; }
.modal {
  width: min(680px, 92vw); background: var(--bg-surface);
  border: 1px solid var(--border-strong); border-radius: 13px; box-shadow: var(--shadow); overflow: hidden;
}
.modal-search-bar {
  display: flex; align-items: center; border-bottom: 1px solid var(--border);
}
.modal input {
  flex: 1; min-width: 0; padding: 0.95rem 1.1rem; background: transparent; color: var(--text);
  border: none; font-size: 16px; outline: none;
  font-family: var(--font-sans);
}
.modal-close {
  background: transparent; border: none; color: var(--text-muted);
  padding: 0.65rem 1rem; font-size: 1.2rem; cursor: pointer; line-height: 1;
}
.modal-close:hover { color: var(--accent); }
.search-results { max-height: 55vh; overflow-y: auto; padding: 0.55rem; }
.search-item {
  display: block; padding: 0.68rem 0.9rem; border-radius: 8px; color: var(--text);
}
.search-item:hover { background: var(--accent-soft); text-decoration: none; }
.search-item small { display: block; color: var(--text-muted); font-size: 0.8rem; margin-top: 0.15rem; }

/* Explorer Controls */
.explorer-bar { display: flex; flex-wrap: wrap; align-items: center; gap: 0.7rem; margin: 1.1rem 0; }
.explorer-bar input, .explorer-bar select {
  background: var(--bg-card); color: var(--text); border: 1px solid var(--border);
  border-radius: 8px; padding: 0.52rem 0.82rem; font-size: 0.9rem; font-family: var(--font-sans);
}
.explorer-bar input { flex: 1 1 260px; outline: none; }
.explorer-bar input:focus, .explorer-bar select:focus { border-color: var(--accent); }
.pill {
  display: inline-block; font-family: var(--font-mono); font-size: 0.74rem; font-weight: 600;
  padding: 0.15rem 0.5rem; border-radius: 999px; background: var(--teal-soft); color: var(--teal);
  border: 1px solid var(--border);
}
.pill-accent {
  background: var(--accent-soft); color: var(--accent);
}

@media (max-width: 1140px) {
  .layout { grid-template-columns: 250px minmax(0, 1fr); }
  .toc { display: none; }
  .mobile-toc { display: block; }
}
@media (max-width: 860px) {
  .topbar {
    height: 56px; padding: 0 0.85rem; gap: 0.45rem;
  }
  .top-nav { display: none; }
  .menu-btn { display: inline-flex; width: 38px; height: 38px; padding: 0; }
  .layout, .layout.wide { grid-template-columns: 1fr; min-height: calc(100vh - 56px); }
  .sidebar {
    position: fixed; left: 0; top: 0; bottom: 0; height: 100dvh;
    width: min(84vw, 310px); z-index: 60; box-shadow: var(--shadow);
    padding: 0 0.95rem calc(2rem + env(safe-area-inset-bottom, 0px));
    transform: translateX(-104%);
    transition: transform 0.22s cubic-bezier(0.2, 0.8, 0.2, 1);
    border-right: 1px solid var(--border-strong);
  }
  .sidebar.open { transform: translateX(0); }
  .drawer-header {
    display: flex; align-items: center; justify-content: space-between;
    height: 56px; margin: 0 -0.95rem 0.9rem; padding: 0 1rem;
    border-bottom: 1px solid var(--border);
    position: sticky; top: 0; background: var(--bg); z-index: 2;
  }
  .drawer-close {
    width: 36px; height: 36px; border-radius: 8px;
    background: var(--bg-card); color: var(--text); border: 1px solid var(--border);
    font-size: 1.25rem; line-height: 1; cursor: pointer;
    display: inline-flex; align-items: center; justify-content: center;
  }
  .sidebar a { padding: 0.56rem 0.72rem; font-size: 0.93rem; }
  .content { padding: 1.25rem 1rem 4rem; max-width: 100%; }
  .content h1 { font-size: 1.62rem; line-height: 1.26; }
  .content h2 { font-size: 1.22rem; margin: 1.9rem 0 0.7rem; }
  .content h3 { font-size: 1.02rem; }
  .hero { padding: 1.35rem 1.1rem; border-radius: 12px; margin-bottom: 1.35rem; }
  .hero-kicker { font-size: 0.68rem; line-height: 1.4; flex-wrap: wrap; padding: 0.22rem 0.6rem; }
  .hero-head { gap: 0.75rem; align-items: flex-start; }
  .hero-logo { width: 42px; height: 42px; border-radius: 10px; }
  .hero h1 { font-size: 1.55rem; }
  .hero p { font-size: 0.94rem; margin: 0.45rem 0 1.1rem; }
  .hero-actions { display: grid; grid-template-columns: 1fr 1fr; gap: 0.55rem; }
  .hero-actions .btn { justify-content: center; padding: 0.62rem 0.7rem; font-size: 0.84rem; text-align: center; }
  .stats-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0.65rem; margin: 1.15rem 0 1.6rem; }
  .stat-card { padding: 0.82rem 0.88rem; }
  .stat-val { font-size: 1.36rem; }
  .stat-lbl { font-size: 0.75rem; }
  .tabs-bar {
    flex-wrap: nowrap; overflow-x: auto; -webkit-overflow-scrolling: touch;
    padding-bottom: 0.35rem; scrollbar-width: none;
  }
  .tabs-bar::-webkit-scrollbar { display: none; }
  .lang-filter-bar {
    flex-wrap: nowrap; overflow-x: auto; -webkit-overflow-scrolling: touch;
    padding-bottom: 0.35rem; scrollbar-width: none;
  }
  .lang-filter-bar::-webkit-scrollbar { display: none; }
  .code-block pre { padding: 0.82rem 0.88rem; }
  pre code { font-size: 0.8rem; }
  th, td { padding: 0.52rem 0.65rem; font-size: 0.82rem; }
  .diagram-card { padding: 0.85rem 0.6rem; }
  .diagram-card .synop-diagram { max-width: none; }
  .compare-grid { grid-template-columns: 1fr; }
  .tldr-strip { padding: 0.75rem; gap: 0.6rem; }
  .step-item { grid-template-columns: 30px minmax(0, 1fr); gap: 0.72rem; }
  .step-badge { width: 30px; height: 30px; font-size: 0.72rem; }
  .step-item:not(:last-child)::before { left: 14px; top: 30px; }
  .pager { flex-direction: column; gap: 0.65rem; margin-top: 2.2rem; }
  .pager a { text-align: center; padding: 0.78rem 0.95rem; }
  .explorer-bar { flex-direction: column; align-items: stretch; }
  .explorer-bar select, .explorer-bar input { width: 100%; font-size: 16px; }
  .modal-backdrop { padding-top: 4vh; }
  .modal { width: 94vw; }
  .search-results { max-height: 68vh; }
}
@media (max-width: 560px) {
  .brand-badge, .kbd, .btn-label { display: none; }
  .search-trigger, .theme-btn { width: 38px; height: 38px; padding: 0; }
  .lang-select { padding: 0.32rem 0.45rem; font-size: 0.8rem; max-width: 96px; }
  .hero-actions { grid-template-columns: 1fr; }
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
  const backdrop = document.getElementById("sidebar-backdrop");
  const drawerClose = document.getElementById("drawer-close");

  function setDrawer(open) {
    if (!sidebar) return;
    sidebar.classList.toggle("open", open);
    backdrop?.classList.toggle("open", open);
    document.body.classList.toggle("drawer-open", open);
    menuBtn?.setAttribute("aria-expanded", open ? "true" : "false");
  }

  menuBtn?.addEventListener("click", () => setDrawer(!sidebar?.classList.contains("open")));
  backdrop?.addEventListener("click", () => setDrawer(false));
  drawerClose?.addEventListener("click", () => setDrawer(false));
  sidebar?.querySelectorAll("a").forEach((a) => {
    a.addEventListener("click", () => setDrawer(false));
  });

  // Auto-collapse mobile On-This-Page TOC when tapping a section link
  const mobileToc = document.querySelector(".mobile-toc");
  mobileToc?.querySelectorAll("a").forEach((a) => {
    a.addEventListener("click", () => {
      mobileToc.removeAttribute("open");
    });
  });

  // Back-to-top floating pill
  const btt = document.getElementById("back-to-top");
  if (btt) {
    const toggleBtt = () => btt.classList.toggle("visible", window.scrollY > 420);
    window.addEventListener("scroll", toggleBtt, { passive: true });
    toggleBtt();
    btt.addEventListener("click", () => window.scrollTo({ top: 0, behavior: "smooth" }));
  }

  // Seamless cross-page language switcher (preserves current guide/page path!)
  const langSel = document.getElementById("lang-switcher");
  if (langSel) {
    langSel.addEventListener("change", () => {
      const targetLang = langSel.value;
      const rootPrefix = document.body.getAttribute("data-root") || "";
      const pagePath = document.body.getAttribute("data-page") || "index.html";
      localStorage.setItem("synop-docs-lang", targetLang);
      const dest = targetLang === "en"
        ? rootPrefix + pagePath
        : rootPrefix + targetLang + "/" + pagePath;
      window.location.href = dest;
    });
  }

  // Copy buttons
  const copiedText = document.body.getAttribute("data-copied") || "Copied";
  document.querySelectorAll("[data-copy]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const code = btn.closest(".code-block")?.querySelector("code")?.textContent || "";
      navigator.clipboard?.writeText(code).then(() => {
        const old = btn.textContent;
        btn.textContent = copiedText;
        setTimeout(() => (btn.textContent = old), 1200);
      });
    });
  });

  // Copy inline command buttons (CLI & API Explorer)
  document.addEventListener("click", (e) => {
    const btn = e.target.closest?.("[data-copy-text]");
    if (!btn) return;
    const text = btn.getAttribute("data-copy-text") || "";
    navigator.clipboard?.writeText(text).then(() => {
      const old = btn.textContent;
      btn.textContent = copiedText;
      setTimeout(() => (btn.textContent = old), 1200);
    });
  });

  // Synchronized multi-language / multi-mode tabs (persists per tab-group) + Global Dev Language Selector
  function activateTab(box, key) {
    const btns = box.querySelectorAll(".tab-btn");
    const panels = box.querySelectorAll(".tab-panel");
    const hasKey = Array.from(btns).some((b) => b.getAttribute("data-tab") === key);
    if (!hasKey) return;
    btns.forEach((x) => x.classList.toggle("active", x.getAttribute("data-tab") === key));
    panels.forEach((p) => p.classList.toggle("active", p.getAttribute("data-panel") === key));
  }

  const devLangSel = document.getElementById("dev-lang-switcher");
  function applyGlobalDevLang(key, persist = true) {
    if (!key) return;
    if (persist) localStorage.setItem("synop-docs-tab-lang", key);
    if (devLangSel && Array.from(devLangSel.options).some((o) => o.value === key)) {
      devLangSel.value = key;
    }
    document.querySelectorAll(".dev-lang-btn").forEach((b) => {
      b.classList.toggle("active", b.getAttribute("data-dev-lang") === key);
    });
    document.querySelectorAll(".lang-only[data-dev-lang]").forEach((el) => {
      el.classList.toggle("active", el.getAttribute("data-dev-lang") === key);
    });
    document.querySelectorAll('.tabs-container[data-tab-group="lang"]').forEach((box) => {
      activateTab(box, key);
    });
  }

  const savedDevLang = localStorage.getItem("synop-docs-tab-lang") || "py";
  applyGlobalDevLang(savedDevLang, false);

  devLangSel?.addEventListener("change", () => applyGlobalDevLang(devLangSel.value, true));
  document.querySelectorAll(".dev-lang-btn").forEach((b) => {
    b.addEventListener("click", () => applyGlobalDevLang(b.getAttribute("data-dev-lang"), true));
  });

  document.querySelectorAll(".tabs-container").forEach((box) => {
    const grp = box.getAttribute("data-tab-group");
    if (grp && grp !== "lang") {
      const savedKey = localStorage.getItem("synop-docs-tab-" + grp);
      if (savedKey) activateTab(box, savedKey);
    }
    box.querySelectorAll(".tab-btn").forEach((b) => {
      b.addEventListener("click", () => {
        const key = b.getAttribute("data-tab");
        if (grp === "lang") {
          applyGlobalDevLang(key, true);
        } else if (grp) {
          localStorage.setItem("synop-docs-tab-" + grp, key);
          document.querySelectorAll(`.tabs-container[data-tab-group="${grp}"]`).forEach((other) => {
            activateTab(other, key);
          });
        } else {
          activateTab(box, key);
        }
      });
    });
  });

  // Instant Ctrl/Cmd+K Search (per-locale search-index.json)
  const modal = document.getElementById("search-modal");
  const input = document.getElementById("search-input");
  const resultsEl = document.getElementById("search-results");
  const localeBase = document.body.getAttribute("data-base") || "";
  const emptyMsg = document.body.getAttribute("data-search-empty") || "Type to search...";
  const noHitsMsg = document.body.getAttribute("data-search-no-hits") || "No matches found.";
  let searchIndex = null;

  async function ensureIndex() {
    if (searchIndex) return searchIndex;
    try {
      const resp = await fetch(localeBase + "search-index.json");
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
      resultsEl.innerHTML = `<div style="padding:0.9rem;color:var(--text-muted)">${emptyMsg}</div>`;
      return;
    }
    const hits = [];
    for (const item of searchIndex) {
      const hay = (item.title + " " + item.section + " " + item.excerpt).toLowerCase();
      if (terms.every((t) => hay.includes(t))) hits.push(item);
      if (hits.length >= 25) break;
    }
    if (!hits.length) {
      resultsEl.innerHTML = `<div style="padding:0.9rem;color:var(--text-muted)">${noHitsMsg}</div>`;
      return;
    }
    resultsEl.innerHTML = hits
      .map(
        (h) =>
          `<a class="search-item" href="${localeBase}${h.url}"><strong>${h.title}</strong> — ${h.section}<small>${h.excerpt.slice(0, 140)}...</small></a>`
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
  document.getElementById("search-close")?.addEventListener("click", closeSearch);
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
      setDrawer(false);
    }
  });
})();
"""


def render_shell(
    *,
    lang: str,
    ui: dict[str, Any],
    title: str,
    body_html: str,
    active_key: str,
    page_rel: str,
    locale_base: str,
    root_base: str,
    toc: list[dict[str, Any]] | None = None,
    wide: bool = False,
    extra_scripts: str = "",
) -> str:
    def _nav_link(href: str, label: str, key: str) -> str:
        cls = ' class="active"' if key == active_key else ""
        return f'<a href="{locale_base}{href}"{cls}>{html.escape(label)}</a>'

    guide_links = "\n".join(
        _nav_link(f"guides/{g['slug']}.html", g["title"], g["slug"]) for g in ui["guides"]
    )
    sl_ui = docs_specs._sl(lang)
    concept_links = "\n".join(
        _nav_link(f"concepts/{c['slug']}.html", c["titles"].get(lang, c["titles"]["en"]), f"concept-{c['slug']}")
        for c in _all_concepts_meta()
    )
    rui = docs_reference.REF_UI.get(lang, docs_reference.REF_UI["en"])
    ko_tutorials_group = ""
    if lang == "ko":
        t_links = "\n".join(
            _nav_link(f"tutorials/basics/{t['slug']}.html", t["title"], f"tut-{t['slug']}")
            for t in KO_TUTORIALS_BASICS
        )
        p_links = "\n".join(
            _nav_link(f"tutorials/platforms/{p['slug']}.html", p["title"], f"plat-{p['slug']}")
            for p in KO_TUTORIALS_PLATFORMS
        )
        r_links = "\n".join(
            _nav_link(f"tutorials/recipes/{r['slug']}.html", r["title"], f"rec-{r['slug']}")
            for r in KO_TUTORIALS_RECIPES
        )
        m_links = "\n".join(
            _nav_link(f"tutorials/math/{m['slug']}.html", m["title"], f"math-{m['slug']}")
            for m in KO_TUTORIALS_MATH
        )
        o_links = "\n".join(
            _nav_link(f"operations/{o['slug']}.html", o["title"], f"op-{o['slug']}")
            for o in KO_OPERATIONS_DOCS
        )
        ec_links = "\n".join(
            _nav_link(f"concepts/{ec['slug']}.html", ec["title"], f"ec-{ec['slug']}")
            for ec in KO_EXTRA_CONCEPTS
        )
        t_links += "\n" + _nav_link("roadmap.html", "문서 · 설명집 로드맵", "ko-roadmap")
        ko_tutorials_group = (
            '<div class="nav-group">\n'
            '        <div class="nav-group-title">설명집 · 입문 튜토리얼</div>\n'
            f'        {t_links}\n'
            '      </div>\n      '
            '<div class="nav-group">\n'
            '        <div class="nav-group-title">설명집 · 수학 엔진 튜토리얼</div>\n'
            f'        {m_links}\n'
            '      </div>\n      '
            '<div class="nav-group">\n'
            '        <div class="nav-group-title">설명집 · 언어 · 플랫폼</div>\n'
            f'        {p_links}\n'
            '      </div>\n      '
            '<div class="nav-group">\n'
            '        <div class="nav-group-title">설명집 · 도메인 쿡북</div>\n'
            f'        {r_links}\n'
            '      </div>\n      '
            '<div class="nav-group">\n'
            '        <div class="nav-group-title">Docs · 운영 · 문제 해결</div>\n'
            f'        {o_links}\n'
            '      </div>\n      '
            '<div class="nav-group">\n'
            '        <div class="nav-group-title">Docs · 심화 개념</div>\n'
            f'        {ec_links}\n'
            '      </div>\n      '
        )
    ref_links = "\n".join(
        [_nav_link("reference/index.html", rui["master_title"], "ref-index"),
         _nav_link("reference/ffi-pods.html", docs_pods.POD_UI.get(lang, docs_pods.POD_UI["en"])["nav"], "ref-ffi-pods")]
        + [
            _nav_link(f"reference/{c['slug']}.html", c["titles"].get(lang, c["titles"]["en"]), f"ref-{c['slug']}")
            for c in docs_reference.CATEGORIES
        ]
    )
    lang_options = "\n".join(
        f'<option value="{code}"{" selected" if code == lang else ""}>{short} · {html.escape(native)}</option>'
        for code, short, native in LOCALES
    )

    toc_html = ""
    mobile_toc_html = ""
    if not wide:
        toc_items = "".join(
            f'<a class="lvl-{item["level"]}" href="#{item["id"]}">{html.escape(item["text"])}</a>'
            for item in (toc or [])
        )
        toc_html = (
            f'<aside class="toc"><div class="toc-title">{html.escape(ui["toc_title"])}</div>'
            f'{toc_items or "<span style=color:var(--text-muted)>—</span>"}</aside>'
        )
        if toc_items:
            mobile_toc_html = (
                f'<details class="mobile-toc"><summary>{html.escape(ui["toc_title"])}</summary>'
                f'<div class="mobile-toc-list">{toc_items}</div></details>'
            )

    logo_img = (
        f'<img class="brand-logo" src="{root_base}assets/SynOP_logo.png" alt="SynOP" />'
        if (REPO_ROOT / "SynOP_logo.png").exists()
        else ""
    )

    icon_menu = '<svg class="icon-svg" viewBox="0 0 24 24" aria-hidden="true"><line x1="4" y1="7" x2="20" y2="7"/><line x1="4" y1="12" x2="20" y2="12"/><line x1="4" y1="17" x2="20" y2="17"/></svg>'
    icon_search = '<svg class="icon-svg" viewBox="0 0 24 24" aria-hidden="true"><circle cx="11" cy="11" r="7"/><line x1="16.65" y1="16.65" x2="21" y2="21"/></svg>'
    icon_theme = '<svg class="icon-svg" viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41"/></svg>'
    icon_up = '<svg class="icon-svg" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 19V5M5 12l7-7 7 7"/></svg>'

    return f"""<!DOCTYPE html>
<html lang="{html.escape(lang)}" data-theme="light">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover" />
  <title>{html.escape(title)} — SynOP Docs</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Noto+Sans+KR:wght@400;600;700&family=Noto+Sans+SC:wght@400;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet" />
  <link rel="stylesheet" href="{root_base}assets/style.css" />
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" crossorigin="anonymous" />
</head>
<body data-base="{locale_base}" data-root="{root_base}" data-page="{html.escape(page_rel)}" data-copied="{html.escape(ui['copied_btn'])}" data-search-empty="{html.escape(ui['search_empty'])}" data-search-no-hits="{html.escape(ui['search_no_hits'])}">
  <header class="topbar">
    <div style="display:flex;align-items:center;gap:0.6rem;min-width:0;">
      <button id="menu-toggle" class="menu-btn" type="button" aria-label="Menu" aria-expanded="false">{icon_menu}</button>
      <a class="brand" href="{locale_base}index.html">{logo_img}<span>SynOP</span><span class="brand-badge">v1.5</span></a>
    </div>
    <nav class="top-nav">
      {_nav_link("index.html", ui["nav_home"], "home")}
      {_nav_link("guides/01-getting-started.html", ui["nav_guides"], "01-getting-started")}
      {_nav_link("reference/index.html", rui["nav_ref"], "ref-index")}
      {_nav_link("api-explorer.html", ui["nav_api"], "api-explorer")}
      {_nav_link("architecture.html", ui["nav_arch"], "architecture")}
      {_nav_link("ai-docs.html", ui["nav_ai"], "ai-docs")}
      <a href="{root_base}rustdoc/synop/index.html">{html.escape(ui["nav_rustdoc"])}</a>
      <a href="{REPO_URL}" target="_blank" rel="noopener">GitHub</a>
    </nav>
    <div class="top-actions">
      <select id="dev-lang-switcher" class="lang-select" aria-label="Programming Language" title="코드 언어 선택">
        <option value="py">Python</option>
        <option value="rs">Rust</option>
        <option value="ts">TypeScript</option>
        <option value="cpp">C++20</option>
        <option value="cs">C# / Unity</option>
        <option value="java">Java 23</option>
      </select>
      <select id="lang-switcher" class="lang-select" aria-label="Language">{lang_options}</select>
      <button id="search-trigger" class="search-trigger" type="button" aria-label="{html.escape(ui['search_btn'])}">{icon_search}<span class="btn-label">{html.escape(ui["search_btn"])}</span> <span class="kbd">Ctrl K</span></button>
      <button id="theme-toggle" class="theme-btn" type="button" aria-label="{html.escape(ui['theme_btn'])}" title="Toggle light/dark theme">{icon_theme}<span class="btn-label">{html.escape(ui["theme_btn"])}</span></button>
    </div>
  </header>

  <div id="sidebar-backdrop" class="sidebar-backdrop" aria-hidden="true"></div>
  <div class="layout{' wide' if wide else ''}">
    <aside id="sidebar" class="sidebar" aria-label="Navigation">
      <div class="drawer-header">
        <a class="brand" href="{locale_base}index.html">{logo_img}<span>SynOP</span></a>
        <button id="drawer-close" class="drawer-close" type="button" aria-label="Close menu">&times;</button>
      </div>
      <div class="nav-group">
        <div class="nav-group-title">{html.escape(ui["sidebar_overview"])}</div>
        {_nav_link("index.html", ui["nav_home"], "home")}
        {_nav_link("api-explorer.html", ui["nav_api"], "api-explorer")}
        {_nav_link("ai-docs.html", ui["nav_ai"], "ai-docs")}
        {_nav_link("architecture.html", ui["nav_arch"], "architecture")}
        <a href="{REPO_URL}" target="_blank" rel="noopener">GitHub &nearr;</a>
      </div>
      {ko_tutorials_group}<div class="nav-group">
        <div class="nav-group-title">{html.escape(sl_ui["concepts_sidebar"])}</div>
        {concept_links}
      </div>
      <div class="nav-group">
        <div class="nav-group-title">{html.escape(rui["sidebar_ref"])}</div>
        {ref_links}
      </div>
      <div class="nav-group">
        <div class="nav-group-title">{html.escape(ui["sidebar_manual"])}</div>
        {guide_links}
      </div>
      <div class="nav-group">
        <div class="nav-group-title">{html.escape(ui["sidebar_downloads"])}</div>
        <a href="{root_base}llms.txt">llms.txt</a>
        <a href="{root_base}llms-full.txt">llms-full.txt</a>
        <a href="{root_base}synop-api-catalog.json">synop-api-catalog.json</a>
        <a href="{root_base}synop-rag-chunks.jsonl">synop-rag-chunks.jsonl</a>
        <a href="{locale_base}SynOP-Handbook.html">{html.escape(ui["cta_handbook"])}</a>
        <a href="{root_base}rustdoc/synop/index.html">{html.escape(ui["nav_rustdoc"])} (22 Crates)</a>
      </div>
    </aside>

    <main class="content">
      {mobile_toc_html}
      {body_html}
    </main>
    {toc_html}
  </div>

  <button id="back-to-top" class="back-to-top" type="button" aria-label="Back to top">{icon_up}</button>

  <div id="search-modal" class="modal-backdrop" role="dialog" aria-modal="true" aria-label="Search documentation">
    <div class="modal">
      <div class="modal-search-bar">
        <input id="search-input" type="search" placeholder="{html.escape(ui['search_placeholder'])}" autocomplete="off" />
        <button id="search-close" class="modal-close" type="button" aria-label="Close">&times;</button>
      </div>
      <div id="search-results" class="search-results"></div>
    </div>
  </div>

  <script src="{root_base}assets/app.js"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js" crossorigin="anonymous"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js" crossorigin="anonymous" onload="if(window.renderMathInElement){{renderMathInElement(document.querySelector('main.content'),{{delimiters:[{{left:'$$',right:'$$',display:true}},{{left:'$',right:'$',display:false}}],ignoredTags:['script','noscript','style','textarea','pre','code']}});}}"></script>
  {extra_scripts}
</body>
</html>
"""


READING_PATHS: dict[str, tuple[str, list[tuple[str, str, str, str]]]] = {
    "en": (
        "Recommended Reading Order",
        [
            ("STEP 01", "Setup & Build", "Install your host toolchain and pass the 4 core tests.", "guides/01-getting-started.html"),
            ("STEP 02", "Safety Contract", "Learn how NULL, NaN, and Inf are blocked at compile time.", "guides/02-safety-and-numeric-integrity.html"),
            ("STEP 03", "Core & Serving", "Build tensors, autograd, and low-latency paged KV serving.", "guides/03-core-stack-compute-nn-domains.html"),
            ("STEP 04", "RL & Diagnostics", "Train with 20 RL algorithms and inspect Jacobians/gradients.", "guides/05-universal-rl-and-post-training.html"),
            ("STEP 05", "Translate & FFI", "Transpile PyTorch/HF/JAX models and embed in 6 languages.", "guides/07-synop-central-hub-transpiler.html"),
        ],
    ),
    "ko": (
        "권장 학습 순서 (14개 핵심 페이지 기반)",
        [
            ("STEP 01", "실행 기반 · 안전", "OS 추상화(PAL)·동적 로드와 컴파일 타임 타입스테이트 안전성을 익힙니다.", "concepts/os-pal-and-dynamic-dlopen.html"),
            ("STEP 02", "텐서 · 정밀도", "DenseTensor·캐싱 할당자, 양자화 및 하드웨어 DType 호환성 가드를 이해합니다.", "concepts/dense-tensor-and-caching-allocator.html"),
            ("STEP 03", "모델 · 실행 엔진", "어텐션/선형/SSM, 멀티모달 확장, 즉시 실행 vs 정적 SSA 그래프를 파악합니다.", "concepts/sequence-mixing-and-attention.html"),
            ("STEP 04", "분산 · 서빙", "DeviceMesh·FSDP2·도메인 병렬화와 PagedKV·Safetensors 구조를 봅니다.", "concepts/distributed-parallelism-and-fsdp2.html"),
            ("STEP 05", "변환 · 진단 · ABI", "허브 트랜스파일러, 종합 진단·엔트로피 제어, 6개 언어 ABI 연결로 마무리합니다.", "concepts/multi-language-abi.html"),
        ],
    ),
    "fr": (
        "Ordre de lecture recommandé",
        [
            ("ÉTAPE 01", "Installation", "Configurez votre chaîne d'outils et validez les 4 tests clés.", "guides/01-getting-started.html"),
            ("ÉTAPE 02", "Sûreté numérique", "Bloquez NULL, NaN et Inf dès la compilation et le latch 4o.", "guides/02-safety-and-numeric-integrity.html"),
            ("ÉTAPE 03", "Cœur & Serving", "Tensors, autograd et inférence à cache KV paginé.", "guides/03-core-stack-compute-nn-domains.html"),
            ("ÉTAPE 04", "RL & Diagnostic", "20 entraîneurs RL et vérification Jacobien / gradients.", "guides/05-universal-rl-and-post-training.html"),
            ("ÉTAPE 05", "Transpilation & FFI", "Convertissez PyTorch/HF/JAX et intégrez dans 6 langages.", "guides/07-synop-central-hub-transpiler.html"),
        ],
    ),
    "de": (
        "Empfohlene Lesereihenfolge",
        [
            ("SCHRITT 01", "Setup & Build", "Toolchain einrichten und die 4 Kern-Gates prüfen.", "guides/01-getting-started.html"),
            ("SCHRITT 02", "Numerische Sicherheit", "NULL, NaN und Inf zur Compile-Zeit und per 4B-Latch blocken.", "guides/02-safety-and-numeric-integrity.html"),
            ("SCHRITT 03", "Kern & Serving", "Tensoren, Autograd und Paged-KV-Inferenz aufbauen.", "guides/03-core-stack-compute-nn-domains.html"),
            ("SCHRITT 04", "RL & Diagnose", "20 RL-Trainer nutzen und Jacobi-Matrix/Gradienten prüfen.", "guides/05-universal-rl-and-post-training.html"),
            ("SCHRITT 05", "Transpiler & FFI", "PyTorch/HF/JAX konvertieren und in 6 Sprachen einbetten.", "guides/07-synop-central-hub-transpiler.html"),
        ],
    ),
    "es": (
        "Orden de lectura recomendado",
        [
            ("PASO 01", "Instalación", "Configura tu toolchain y ejecuta las 4 puertas base.", "guides/01-getting-started.html"),
            ("PASO 02", "Integridad numérica", "Bloquea NULL, NaN e Inf en compilación y latch 4B.", "guides/02-safety-and-numeric-integrity.html"),
            ("PASO 03", "Núcleo y Serving", "Tensores, autograd e inferencia con KV paginado.", "guides/03-core-stack-compute-nn-domains.html"),
            ("PASO 04", "RL y Diagnóstico", "20 entrenadores RL y verificación de jacobianos y gradientes.", "guides/05-universal-rl-and-post-training.html"),
            ("PASO 05", "Transpilador y FFI", "Convierte PyTorch/HF/JAX e integra en 6 lenguajes.", "guides/07-synop-central-hub-transpiler.html"),
        ],
    ),
    "zh": (
        "推荐阅读与接入顺序",
        [
            ("步骤 01", "安装与构建", "配置宿主工具链并通过 4 项核心验证门禁。", "guides/01-getting-started.html"),
            ("步骤 02", "数值安全契约", "掌握编译期阻断 NULL/NaN/Inf 与 4B 锁存器机制。", "guides/02-safety-and-numeric-integrity.html"),
            ("步骤 03", "核心计算与推理", "构建张量、自动微分与分页 KV 低延迟推理服务。", "guides/03-core-stack-compute-nn-domains.html"),
            ("步骤 04", "强化学习与诊断", "运行 20 种 RL 训练器并执行雅可比/梯度检验。", "guides/05-universal-rl-and-post-training.html"),
            ("步骤 05", "中心枢纽转译与 FFI", "跨框架转译 PyTorch/HF/JAX 并嵌入 6 种语言。", "guides/07-synop-central-hub-transpiler.html"),
        ],
    ),
}


KO_CONCEPT_TRACKS: list[tuple[str, str, list[str]]] = [
    (
        "트랙 A · 실행 기반 · 안전 · 정밀도 (4페이지)",
        "하드웨어·OS에 독립적으로 올라가는 실행 기반과 수치 오류·DType 충돌 차단 계층",
        [
            "os-pal-and-dynamic-dlopen",
            "compile-time-typestates-and-numeric-safety",
            "quantization-and-philox-determinism",
            "hardware-dtype-compatibility-guard",
        ],
    ),
    (
        "트랙 B · 연산 · 아키텍처 · 실행 엔진 (4페이지)",
        "단일 텐서 메모리 모델 위의 시퀀스 믹싱, 멀티모달 확장, 동적·정적 실행 엔진",
        [
            "dense-tensor-and-caching-allocator",
            "sequence-mixing-and-attention",
            "multimodal-and-domain-architectures",
            "eager-tape-vs-static-ssa-graph",
        ],
    ),
    (
        "트랙 C · 분산 학습 · 서빙 · 체크포인트 (3페이지)",
        "다중 GPU·멀티노드 분산 병렬화, 페이징 KV 프리픽스 캐시, 안전한 체크포인트 I/O",
        [
            "distributed-parallelism-and-fsdp2",
            "paged-kv-and-radix-prefix-cache",
            "zero-pickle-safetensors-and-gguf",
        ],
    ),
    (
        "트랙 D · 변환 허브 · 종합 진단 · 다중 언어 (3페이지)",
        "PyTorch/HF/JAX 허브 변환, 기울기·엔트로피·기기/OS 종합 진단, 6개 언어 ABI 연결",
        [
            "hub-and-spoke-ir-vs-ast-rewriter",
            "diagnostics-and-safety",
            "multi-language-abi",
        ],
    ),
]


def _render_ko_concept_tracks_html() -> str:
    by_slug = {c["slug"]: c for c in docs_specs.CONCEPTS_META}
    sections: list[str] = [
        '<h2>시스템 핵심 개념 14페이지</h2>',
        '<p>SynOP 전체 구조를 4개 트랙 14개 핵심 페이지로 먼저 개설합니다. 각 페이지를 읽은 뒤 하단 연결 링크로 세부 스펙·POD·6개 언어 API 명세로 바로 들어갈 수 있습니다.</p>',
    ]
    for track_title, track_desc, slugs in KO_CONCEPT_TRACKS:
        card_items: list[str] = []
        for idx, slug in enumerate(slugs, 1):
            meta = by_slug.get(slug)
            if not meta:
                continue
            title = meta["titles"].get("ko", meta["titles"]["en"])
            desc = meta["descs"].get("ko", meta["descs"]["en"])
            cat = meta.get("category", "")
            badge = f'<div class="path-num">0{idx} &middot; {html.escape(cat)}</div>' if cat else f'<div class="path-num">0{idx}</div>'
            card_items.append(
                f'<a class="card" href="concepts/{slug}.html">{badge}<h3>{html.escape(title)}</h3><p>{html.escape(desc)}</p></a>'
            )
        sections.append(
            f'<h3>{html.escape(track_title)}</h3>'
            f'<p>{html.escape(track_desc)}</p>'
            f'<div class="card-grid">{"".join(card_items)}</div>'
        )
    return "\n".join(sections)


def _ko_code_block(lang_lbl: str, code: str, copy_lbl: str) -> str:
    return (
        f'<div class="code-block"><div class="code-bar">'
        f'<span class="code-lang">{html.escape(lang_lbl)}</span>'
        f'<button class="copy-btn" data-copy type="button">{copy_lbl}</button></div>'
        f'<pre><code>{html.escape(code)}</code></pre></div>'
    )


KO_TUTORIALS_BASICS: list[dict[str, str]] = [
    {
        "slug": "01-install-and-verify",
        "title": "01. 설치와 환경 점검",
        "desc": "uv · Cargo 환경 구성과 CPU/GPU 감지 확인",
    },
    {
        "slug": "02-tensor-fundamentals",
        "title": "02. 텐서 생성과 기본 연산",
        "desc": "텐서 생성, 형상 변경, 슬라이싱, U32 라벨 텐서",
    },
    {
        "slug": "03-mnist-from-scratch",
        "title": "03. MNIST 손글씨 분류",
        "desc": "Python(.py/.ipynb) · Rust 실행 예제로 2층 MLP 학습",
    },
    {
        "slug": "04-autograd-and-training-loop",
        "title": "04. 자동미분과 학습 루프",
        "desc": "Tape, AdamW, 스케줄러, Rust VerifiedGrads",
    },
    {
        "slug": "05-nan-inf-safety-lab",
        "title": "05. NaN · Inf 안전성 실습",
        "desc": "비유한 값 주입 차단, DiagnosticsCallback, DType 점검",
    },
    {
        "slug": "06-dataset-and-dataloader",
        "title": "06. 데이터셋과 미니배치",
        "desc": "결정론적 Philox 셔플, TensorDataset, DataLoader",
    },
    {
        "slug": "07-save-load-safetensors-gguf",
        "title": "07. Safetensors · GGUF 저장",
        "desc": "피클 없는 가중치 저장·복원과 시드 재현 관리",
    },
    {
        "slug": "08-first-inference-and-eval",
        "title": "08. 추론 실행과 평가 기초",
        "desc": "Tape 없는 순전파 지연시간 측정과 양자화 맛보기",
    },
]


KO_TUTORIALS_PLATFORMS: list[dict[str, str]] = [
    {"slug": "python", "title": "Python", "desc": "uv 설치, 자연스러운 import, Jupyter 및 PyTorch 병행"},
    {"slug": "rust", "title": "Rust", "desc": "크레이트 구성, cargo run 예제, VerifiedGrads 패턴"},
    {"slug": "typescript-node", "title": "TypeScript / Node.js", "desc": "Node-API v9 빌드, using 자동 해제, API 서버"},
    {"slug": "cpp-and-c99", "title": "C++20 / C99", "desc": "-fno-exceptions 래퍼와 C99 핸들 수명 관리"},
    {"slug": "unity", "title": "Unity", "desc": "UPM 패키지, 0B GC Texture2D 추론, IL2CPP 빌드"},
    {"slug": "unreal-engine", "title": "Unreal Engine 5", "desc": "UE 5.3+ 플러그인, 워커 스레드 분리 추론"},
    {"slug": "csharp-dotnet", "title": "C# / .NET", "desc": "netstandard2.1 래퍼와 무복사 Span<T> 호출"},
    {"slug": "java-and-kotlin", "title": "Java 23 / Kotlin", "desc": "Panama FFM 및 Kotlin Multiplatform 통합"},
    {"slug": "go", "title": "Go 1.22+ (cgo)", "desc": "무의존성 cgo 바인딩, io.Closer RAII, 101개 C99 FFI 심볼 및 퀵스타트"},
    {"slug": "android", "title": "Android", "desc": "AAR · JNI 브리지, ProGuard 유지 규칙, 양자화"},
    {"slug": "ios", "title": "iOS / macOS", "desc": "Swift Package · XCFramework · Metal 주의점"},
]


KO_TUTORIALS_RECIPES: list[dict[str, str]] = [
    {"slug": "llm-inference-paged-kv", "title": "LLM Paged KV · Prefix 캐시", "desc": "고정 블록 KV 풀링과 중복 prefill 제거"},
    {"slug": "llm-turboquant-kv-compression", "title": "TurboQuant KV 압축", "desc": "3·4비트 KV 캐시 압축과 지문 분리 검증"},
    {"slug": "llm-lora-and-multilora-serving", "title": "LoRA · 다중 테넌트 서빙", "desc": "어댑터 학습·병합 및 동시 서빙 구성"},
    {"slug": "llm-speculative-decoding", "title": "추측 디코딩", "desc": "DFlash / DSpark / MTP 구성과 비교"},
    {"slug": "rl-grpo-dpo-post-training", "title": "GRPO · DPO · PPO 사후 학습", "desc": "선호도 정렬과 RLVR 보상 함수 연결"},
    {"slug": "rl-distillation-opd-dmd", "title": "OPD · DMD · sCM 증류", "desc": "온폴리시·분포 매칭·일관성 증류 파이프라인"},
    {"slug": "vision-swin-and-deformable-detr", "title": "Swin · Deformable DETR", "desc": "윈도우 어텐션과 변형 가능 객체 탐지"},
    {"slug": "diffusion-and-video-generation", "title": "디퓨전 · 비디오 생성", "desc": "MMDiT, 3D 패치 임베딩, CFG 결합"},
    {"slug": "audio-conformer-and-codec-lm", "title": "오디오 · Conformer · 코덱 LM", "desc": "Log-Mel/MFCC 전처리와 음성·코덱 모델"},
    {"slug": "protein-3d-ipa-and-fape", "title": "단백질 3D: IPA · FAPE", "desc": "Rigid3D, Triangle Attention, 구조 손실"},
    {"slug": "gnn-and-snn-workflows", "title": "GNN · 스파이킹 신경망", "desc": "GraphBatch 분류와 LIF/Spikformer 학습"},
    {"slug": "migrate-from-pytorch", "title": "PyTorch 모델 변환", "desc": "가중치 재배열, 중앙 허브 변환, 오차 검증"},
    {"slug": "migrate-from-jax-flax", "title": "JAX / Flax 상호 변환", "desc": "Linen · NNX 모델 변환과 정합성 확인"},
    {"slug": "math-engines-algebra-geometry-analysis", "title": "대수 · 기하 · 해석 수학 엔진", "desc": "AlgebraEngine, MetricTensor, 적분 · ODE · 등변성 실습"},
    {"slug": "space-aware-mhc-and-tensor-controller", "title": "다양체 제약(mHC) · TensorController", "desc": "Birkhoff · Simplex · Box 동시 학습과 실시간 이탈 복구"},
]


KO_OPERATIONS_DOCS: list[dict[str, str]] = [
    {"slug": "error-codes-and-troubleshooting", "title": "오류 코드 · 문제 해결", "desc": "SynopStatus 코드별 원인과 해결 사전"},
    {"slug": "memory-management-and-oom", "title": "메모리 관리 · OOM 대응", "desc": "CachingAllocator, VMM, PagedKvPool 점검"},
    {"slug": "gpu-and-cuda-compatibility", "title": "GPU · CUDA 호환성", "desc": "Volta~Blackwell, 이종 백엔드, DType 가드"},
    {"slug": "multi-gpu-and-cluster-setup", "title": "다중 GPU · PD 분리 서빙", "desc": "DeviceMesh, Ulysses-Ring CP, 클러스터 DType 협상"},
    {"slug": "diagnostics-playbook", "title": "진단 플레이북", "desc": "기울기 노름, 엔트로피, 야코비안 해석"},
    {"slug": "profiling-and-benchmarking", "title": "프로파일링 · 벤치마킹", "desc": "HdrHistogram 측정과 4단계 Tiered JIT"},
    {"slug": "quantization-selection-guide", "title": "양자화 포맷 선택 기준", "desc": "FP8 / NVFP4 / MXFP4 / GGUF / NF4 / TurboQuant"},
    {"slug": "security-and-abi-checklist", "title": "보안 · C99 ABI 체크리스트", "desc": "무피클 입출력, 패닉 방화벽, 공개 전 점검"},
]


KO_EXTRA_CONCEPTS: list[dict[str, str]] = [
    {"slug": "optimizers-and-training-stability", "title": "옵티마이저와 학습 안정성", "desc": "AdamW·Muon 등 12종과 VerifiedGrads·GradScaler"},
    {"slug": "tokenizers-and-text-pipelines", "title": "토크나이저와 텍스트 파이프라인", "desc": "Byte-level BPE · Unigram · WordPiece · SpecialTokenIds"},
    {"slug": "lora-and-adapter-composition", "title": "LoRA와 다중 어댑터 합성", "desc": "SgmvBatchDescriptor 기반 멀티 테넌트 배치 서빙"},
    {"slug": "speculative-decoding-internals", "title": "추측 디코딩 내부 원리", "desc": "MTP · DFlash · DSpark와 검증 스케줄러 구조"},
    {"slug": "rl-algorithms-and-advantages", "title": "강화학습 알고리즘과 어드밴티지", "desc": "GRPO · Dr. GRPO · RLOO · GAE 및 20개 트레이너"},
    {"slug": "quantization-codecs-deep-dive", "title": "양자화 코덱 심층 구조", "desc": "GGUF · NF4 · MXFP4 · NVFP4 · TurboQuant 레이아웃"},
    {"slug": "mathematical-tensor-control-architecture", "title": "수학적 텐서 컨트롤 아키텍처", "desc": "대수 · 기하 · 해석 단방향 DAG와 SpaceSpec · TensorController"},
]


KO_TUTORIALS_MATH: list[dict[str, str]] = [
    {"slug": "01-math-dag-and-tensor-taxonomy", "title": "01. 수학 단방향 DAG와 Tensor 체계", "desc": "TensorType 분류, compute → functional → Module 3계층"},
    {"slug": "02-algebra-groups-rings-fields", "title": "02. 대수학 1 — 유한체·잉여환·SO3·SE3", "desc": "PrimeField, ModRing, 리 군 지수/로그 사상과 3D 강체변환"},
    {"slug": "03-algebra-engine-and-equivariance", "title": "03. 대수학 2 — AlgebraEngine", "desc": "MorphismSpec 합성 검증, SO3/SE3·Linear 접기, 등변성 검사"},
    {"slug": "04-tensor-geometry-and-curvature", "title": "04. 텐서 기하학 — 계량·곡률", "desc": "MetricTensor, 외적, 크리스토펠 기호, 구면 S² 리치·스칼라 곡률"},
    {"slug": "05-analysis-calculus-and-ode", "title": "05. 해석학 1 — 적분 · RK4 ODE", "desc": "Domain, Gauss-Legendre 구적법, 몬테카를로 적분, RK4 ODE"},
    {"slug": "06-analysis-higher-order-and-pde", "title": "06. 해석학 2 — 라플라시안·고정점·모델적분", "desc": "라플라시안·발산, Banach 고정점, Newton 구근, model.integrate_output"},
    {"slug": "07-space-aware-mhc-and-controller", "title": "07. SpaceSpec 다양체(mHC) · TensorController", "desc": "Birkhoff 이중확률·단위구면 제약과 실시간 감사·복원 학습 루프"},
]


def _render_ko_tutorials_section_html() -> str:
    cards = "\n".join(
        f'<a class="card" href="tutorials/basics/{t["slug"]}.html">'
        f'<h3>{html.escape(t["title"])}</h3><p>{html.escape(t["desc"])}</p></a>'
        for t in KO_TUTORIALS_BASICS
    )
    math_cards = "\n".join(
        f'<a class="card" href="tutorials/math/{m["slug"]}.html">'
        f'<h3>{html.escape(m["title"])}</h3><p>{html.escape(m["desc"])}</p></a>'
        for m in KO_TUTORIALS_MATH
    )
    platform_cards = "\n".join(
        f'<a class="card" href="tutorials/platforms/{p["slug"]}.html">'
        f'<h3>{html.escape(p["title"])}</h3><p>{html.escape(p["desc"])}</p></a>'
        for p in KO_TUTORIALS_PLATFORMS
    )
    recipe_cards = "\n".join(
        f'<a class="card" href="tutorials/recipes/{r["slug"]}.html">'
        f'<h3>{html.escape(r["title"])}</h3><p>{html.escape(r["desc"])}</p></a>'
        for r in KO_TUTORIALS_RECIPES
    )
    ops_cards = "\n".join(
        f'<a class="card" href="operations/{o["slug"]}.html">'
        f'<h3>{html.escape(o["title"])}</h3><p>{html.escape(o["desc"])}</p></a>'
        for o in KO_OPERATIONS_DOCS
    )
    extra_concept_cards = "\n".join(
        f'<a class="card" href="concepts/{ec["slug"]}.html">'
        f'<h3>{html.escape(ec["title"])}</h3><p>{html.escape(ec["desc"])}</p></a>'
        for ec in KO_EXTRA_CONCEPTS
    )
    roadmap_card = (
        '<a class="card" href="roadmap.html">'
        '<div class="path-num">전체 계획</div>'
        '<h3>문서 · 설명집 로드맵</h3>'
        '<p>도메인 쿡북, 운영 가이드, 추가 개념 문서 신설 목록을 확인합니다.</p></a>'
    )
    return (
        '\n<h2 id="tutorials">설명집 — 입문 튜토리얼</h2>\n'
        '<p>설치부터 MNIST 학습·저장·추론·오류 방지까지 순서대로 따라가는 실습 문서입니다. '
        '레퍼런스 사전(Docs)과 분리해 실제 실행 예제로 구성합니다.</p>\n'
        f'<div class="card-grid">{cards}</div>\n'
        '\n<h2 id="math-tutorials">설명집 — 수학 엔진 튜토리얼</h2>\n'
        '<p>대수(군·환·체·리 군) → 텐서 기하학(계량·곡률) → 해석학(적분·ODE·PDE) → '
        '다양체 제약(mHC)·TensorController까지 단방향 DAG 순서로 실습하는 시리즈입니다.</p>\n'
        f'<div class="card-grid">{math_cards}</div>\n'
        '\n<h2 id="platform-guides">설명집 — 언어별 · 플랫폼별 통합서</h2>\n'
        '<p>사용 중인 언어·게임 엔진·모바일 플랫폼에 SynOP을 실제로 통합하는 절차를 따로 모았습니다.</p>\n'
        f'<div class="card-grid">{platform_cards}</div>\n'
        '\n<h2 id="recipe-guides">설명집 — 도메인별 실전 쿡북</h2>\n'
        '<p>LLM 서빙·압축, 강화학습·증류, 비전·비디오·오디오, 단백질 3D, GNN·SNN, 모델 변환 레시피입니다.</p>\n'
        f'<div class="card-grid">{recipe_cards}</div>\n'
        '\n<h2 id="operations-guides">Docs — 운영 · 성능 · 디버깅</h2>\n'
        '<p>오류 코드, 메모리/OOM, GPU 호환성, 다중 GPU, 진단, 벤치마킹, 양자화 선택, 보안 점검 기준입니다.</p>\n'
        f'<div class="card-grid">{ops_cards}</div>\n'
        '\n<h2 id="extra-concepts">Docs — 심화 핵심 개념</h2>\n'
        '<p>옵티마이저, 토크나이저, 다중 LoRA, 추측 디코딩, 강화학습 어드밴티지, 양자화 코덱 심화 문서입니다.</p>\n'
        f'<div class="card-grid">{extra_concept_cards}\n{roadmap_card}</div>\n'
    )


def _render_ko_index_body(ui: dict[str, Any], root_base: str, cards: str, hero_logo: str) -> str:
    copy_lbl = html.escape(ui["copy_btn"])
    concepts_section_html = _render_ko_concept_tracks_html()

    lang_specs: list[tuple[str, str, list[tuple[str, str, str, str]]]] = [
        (
            "py",
            "Python",
            [
                ("1. 설치", "uv 격리 환경에 네이티브 모듈을 빌드해 설치합니다.", "bash",
                 "uv venv --python 3.11 .venv\n"
                 "uv pip install --python .venv/bin/python maturin\n"
                 ".venv/bin/maturin develop --uv --features python"),
                ("2. 텐서 · 신경망 실행", "RMSNorm, SiLU, Linear를 네이티브 엔진에서 실행합니다.", "python",
                 "import synop\n"
                 "from synop import compute, nn\n\n"
                 "x = synop.Tensor.from_list([1.0, -0.5, 0.25, 2.0, 0.1, -1.2, 0.8, 0.3], [2, 4])\n"
                 "norm = nn.RmsNorm(4, eps=1e-5)\n"
                 "proj = nn.Linear(4, 2, bias=True, seed=42)\n"
                 "out = proj.forward(compute.activation(norm.forward(x), \"silu\"))\n"
                 "print(out.shape, out.tolist())"),
                ("3. KV 캐시 · TurboQuant 압축", "페이징 KV 풀과 3·4비트 TurboQuant 온라인 압축을 실행합니다.", "python",
                 "import math\n"
                 "from synop import dtype, serve\n\n"
                 "qdesc = serve.KvBlockQuantDesc.dense_f32(page_size_tokens=4, num_kv_heads=2, head_dim=16, num_layers=2)\n"
                 "pool = serve.PagedKvPool(qdesc, total_blocks=64)\n"
                 "x = [math.sin(i * 0.13) + (12.0 if i == 7 else 0.0) for i in range(128)]\n"
                 "rec, norm, packed_bytes = dtype.turboquant_mse_roundtrip(x, bits=3, seed=42)\n"
                 "print(f\"pool_blocks={pool.total_blocks}, packed={packed_bytes}B\")"),
                ("4. PyTorch/JAX 변환 및 진단", "기존 모델 코드를 다른 프레임워크로 변환하고 수치 이상을 점검합니다.", "python",
                 "from synop import translate\n"
                 "from synop._core import dtype as dtype_core\n\n"
                 "dtype_core.validate_slice_f32([1.0, 2.0, 0.5, 1.5])  # NaN/Inf 즉시 차단\n"
                 "receipt = translate.transpile_code(source_code, target=\"jax_flax_nnx\", mode=\"auto\")\n"
                 "print(receipt.code)"),
            ],
        ),
        (
            "rs",
            "Rust",
            [
                ("1. 빌드 및 테스트", "외부 C 라이브러리 없이 Cargo로 바로 빌드하고 검증합니다.", "bash",
                 "cargo test -p synop-dtype -p synop-compute -p synop-math\n"
                 "cargo test -p synop-serve -p synop-inspect -p synop-translate"),
                ("2. 컴파일 타임 수치 안전성 (Finite · MaskSafe)", "인과 마스크의 -Inf가 유한 연산으로 새어 나가는 실수를 컴파일 타임에 막습니다.", "rust",
                 "use synop_compute::{\n"
                 "    apply_additive_mask, softmax_mask_safe, ComputeContext, Finite, MaskSafe, TypedTensor,\n"
                 "};\n\n"
                 "let ctx = ComputeContext::cpu(2)?;\n"
                 "let scores = TypedTensor::<Finite>::from_f32_slice(&ctx, &[2, 2], &[1.0, 2.0, 0.5, 1.5])?;\n"
                 "let mask = TypedTensor::<MaskSafe>::causal_mask_f32(&ctx, 2)?;\n"
                 "let masked = apply_additive_mask(&ctx, &scores, &mask)?;\n"
                 "let probs: TypedTensor<Finite> = softmax_mask_safe(&ctx, &masked)?;"),
                ("3. PagedKvPool · TurboQuant 3비트 KV", "블록별 min/max 메타데이터 없이 3비트 TurboQuant KV 풀을 구성합니다.", "rust",
                 "use synop_hal::{DeviceHandle, DeviceId, DeviceKind};\n"
                 "use synop_serve::{KvBlockQuantDesc, PagedKvPool, PrefixRadixCache};\n\n"
                 "let dev = DeviceHandle::new(DeviceKind::CPU, DeviceId(0));\n"
                 "let qdesc = KvBlockQuantDesc::turboquant_3bit(16, 8, 128, 32)?;\n"
                 "let pool = PagedKvPool::new(dev, qdesc, 2048)?;\n"
                 "let _radix = PrefixRadixCache::new(pool, qdesc, 1024);"),
                ("4. 모델 변환 허브", "HuggingFace 설정에서 타깃 프레임워크 코드를 생성하고 수치 등가성을 검증합니다.", "rust",
                 "use synop_translate::{FrameworkDialect, SynopTranslationHub, ingest_hf_config_json};\n\n"
                 "let model = ingest_hf_config_json(llama_cfg_json, Some(\"TinyLlama\"))?;\n"
                 "let (_verified, report, all) = SynopTranslationHub::weave_all(model)?;\n"
                 "assert!(report.passed);\n"
                 "let flax_code = &all[&FrameworkDialect::JaxFlaxLinen].0.code;"),
            ],
        ),
        (
            "ts",
            "TypeScript",
            [
                ("1. 설치 및 네이티브 애드온 준비", "Node.js 20+ 환경에서 네이티브 모듈을 빌드하고 스테이징합니다.", "bash",
                 "(cd ts && npm install)\n"
                 "cargo build -p synop-node\n"
                 "node ts/scripts/stage-native.mjs"),
                ("2. 텐서 연산 · 자동 해제 (using) · 진단", "TC39 using으로 네이티브 메모리를 결정론적으로 해제하고 노름을 검사합니다.", "typescript",
                 "import { NormChecker, Tensor, validateSliceF32 } from \"@synop-rs/synop\";\n\n"
                 "using a = Tensor.fromFloat32Array(new Float32Array([1, 2, 3, 4]), [2, 2]);\n"
                 "using b = Tensor.fromFloat32Array([5, 6, 7, 8], [2, 2]);\n"
                 "using prod = a.matmul(b);\n"
                 "const vals = prod.toFloat32Array();\n"
                 "validateSliceF32(vals);\n"
                 "const stats = NormChecker.computeTensorNorms(vals, { rows: 2, cols: 2, powerIters: 40 });\n"
                 "console.log(stats.l2Norm, stats.hasNonFinite);"),
                ("3. 신경망 레이어 · 페이징 KV 풀", "Linear 순전파와 PagedKvPool을 TypeScript에서 직접 제어합니다.", "typescript",
                 "import { KvBlockQuantDesc, Linear, PagedKvPool, Tensor } from \"@synop-rs/synop\";\n\n"
                 "using x = Tensor.fromFloat32Array([1.0, 2.0, -1.0, 0.5, 0.25, -0.5], [2, 3]);\n"
                 "using layer = Linear.create(3, 2, { bias: true, seed: 123 });\n"
                 "using y = layer.forward(x);\n"
                 "const qdesc = KvBlockQuantDesc.denseF32(4, 2, 16, 2);\n"
                 "const pool = new PagedKvPool(qdesc, 64);\n"
                 "console.log(y.shape, pool.freeBlocks);"),
                ("4. 모델 변환 허브", "HuggingFace 설정을 읽어 대상 프레임워크 코드를 생성합니다.", "typescript",
                 "import { SynopTranslateHub } from \"@synop-rs/synop\";\n\n"
                 "const ir = SynopTranslateHub.ingestHfConfig(llamaConfigJson, \"TinyLlama\");\n"
                 "const woven = SynopTranslateHub.weaveAll(ir);\n"
                 "console.log(Object.keys(woven.targets));"),
            ],
        ),
        (
            "cpp",
            "C++20",
            [
                ("1. 빌드 및 CMake 연동", "표준 C++20과 -fno-exceptions -fno-rtti 환경 모두에서 빌드됩니다.", "bash",
                 "cargo build -p synop-ffi\n"
                 "cmake -S cpp -B cpp/build && cmake --build cpp/build -j\n"
                 "ctest --test-dir cpp/build --output-on-failure"),
                ("2. 컴파일 타임 TypedTensor & 안전 마스킹", "Expected<T> 반환과 RAII로 예외 없이 안전한 텐서 연산을 수행합니다.", "cpp",
                 "#include \"synop/synop.hpp\"\n\n"
                 "const int64_t dims[2] = {2, 2};\n"
                 "const float scores[4] = {1.0f, 2.0f, 0.5f, 1.5f};\n"
                 "auto fin    = synop::TypedTensor<synop::FiniteState>::from_f32_finite(scores, dims);\n"
                 "auto mask   = synop::TypedTensor<synop::MaskSafeState>::causal_mask_f32(2);\n"
                 "auto masked = fin.value().apply_additive_mask(mask.value());\n"
                 "auto probs  = masked.value().softmax_mask_safe();"),
                ("3. 신경망 레이어 · TurboQuant · KV 풀", "Linear, TurboQuant 압축, PagedKvPool을 RAII 핸들로 호출합니다.", "cpp",
                 "#include \"synop/dtype.hpp\"\n"
                 "#include \"synop/nn.hpp\"\n"
                 "#include \"synop/serve.hpp\"\n\n"
                 "auto layer = synop::nn::Linear::create(3, 2, true, 123);\n"
                 "auto qdesc = synop::serve::KvBlockQuantDesc::dense_f32(4, 2, 16, 2);\n"
                 "auto pool  = synop::serve::PagedKvPool::create(qdesc.value(), 64);\n"
                 "auto tq    = synop::dtype::turboquant_mse_roundtrip(vec128, 3, 42);"),
                ("4. 모델 변환 허브", "정규 IR JSON에서 대상 프레임워크 코드를 생성합니다.", "cpp",
                 "#include \"synop/translate.hpp\"\n\n"
                 "auto woven = synop::translate::weave_all(canonical_ir_json);"),
            ],
        ),
        (
            "cs",
            "C# / Unity",
            [
                ("1. 빌드 및 Unity UPM 패키징", ".NET 8 및 Unity(netstandard2.1 / IL2CPP)용 라이브러리를 빌드합니다.", "bash",
                 "cargo build -p synop-ffi\n"
                 "dotnet test csharp/SynOP.sln\n"
                 "./scripts/pack_unity_upm.sh"),
                ("2. 제로 GC stackalloc 안전 텐서 연산", "GC 할당 없이 스팬 버퍼로 인과 마스크 정화 소프트맥스를 실행합니다.", "csharp",
                 "using System;\n"
                 "using SynOP.Core;\n"
                 "using SynOP.Safety;\n\n"
                 "ReadOnlySpan<long> dims = stackalloc long[] { 2, 2 };\n"
                 "ReadOnlySpan<float> scores = stackalloc float[] { 1.0f, 2.0f, 0.5f, 1.5f };\n"
                 "SynopSafety.ValidateF32Slice(scores, out _).Unwrap();\n"
                 "using var tFin    = TypedTensorOps.FromF32Finite(scores, dims).Unwrap();\n"
                 "using var tMask   = TypedTensorOps.CausalMaskF32(2).Unwrap();\n"
                 "using var tProbs  = tFin.ApplyAdditiveMask(tMask).Unwrap().SoftmaxMaskSafe().Unwrap();"),
                ("3. 신경망 레이어 · 페이징 KV 풀", "Linear 순전파와 PagedKvPool을 IDisposable로 결정론적 해제합니다.", "csharp",
                 "using SynOP.Core;\n"
                 "using SynOP.Nn;\n"
                 "using SynOP.Serve;\n\n"
                 "using var layer = Linear.Create(3, 2, bias: true, seed: 123UL).Unwrap();\n"
                 "using var qdesc = KvBlockQuantDesc.DenseF32(4, 2, 16, 2).Unwrap();\n"
                 "using var pool  = PagedKvPool.Create(qdesc, totalBlocks: 64).Unwrap();"),
                ("4. 모델 변환 허브", "HuggingFace 설정에서 타깃 코드를 생성합니다.", "csharp",
                 "using SynOP.Translate;\n\n"
                 "string ir = SynopTranslationHub.IngestHfConfig(llamaConfigJson, \"TinyLlama\");\n"
                 "string wovenJson = SynopTranslationHub.WeaveAll(ir);"),
            ],
        ),
        (
            "java",
            "Java 23",
            [
                ("1. 빌드 및 테스트", "JDK 23 Panama FFM 기반으로 JNI 보일러플레이트 없이 빌드합니다.", "bash",
                 "cargo build -p synop-ffi\n"
                 "GRADLE_OPTS=\"-Xmx2g -Dorg.gradle.daemon=false\" gradle -p jvm check"),
                ("2. try-with-resources 안전 텐서 연산", "AutoCloseable로 네이티브 메모리를 안전하게 해제하며 마스킹 소프트맥스를 실행합니다.", "java",
                 "import rs.synop.core.TypedTensor;\n"
                 "import rs.synop.core.TypedTensor.FiniteState;\n"
                 "import rs.synop.core.TypedTensor.MaskSafeState;\n\n"
                 "try (TypedTensor<FiniteState> tFin = TypedTensor.fromF32Finite(new float[]{1f, 2f, 0.5f, 1.5f}, new long[]{2L, 2L}).unwrap();\n"
                 "     TypedTensor<MaskSafeState> tMask = TypedTensor.causalMaskF32(2L).unwrap();\n"
                 "     TypedTensor<MaskSafeState> masked = TypedTensor.applyAdditiveMask(tFin, tMask).unwrap();\n"
                 "     TypedTensor<FiniteState> probs = TypedTensor.softmaxMaskSafe(masked).unwrap()) {\n"
                 "    float[] out = probs.asTensor().toF32Array().unwrap();\n"
                 "}"),
                ("3. 신경망 레이어 · 페이징 KV 풀", "CoreLayers.Linear와 PagedKvPool을 Panama FFM으로 호출합니다.", "java",
                 "import rs.synop.nn.CoreLayers.Linear;\n"
                 "import rs.synop.serve.KvQuantDesc;\n"
                 "import rs.synop.serve.PagedKvPool;\n\n"
                 "try (Linear layer = Linear.create(3L, 2L, true, 123L).unwrap();\n"
                 "     KvQuantDesc qdesc = KvQuantDesc.denseF32(4, 2, 16, 2).unwrap();\n"
                 "     PagedKvPool pool = PagedKvPool.create(qdesc, 64).unwrap()) {\n"
                 "    System.out.println(pool.stats().unwrap());\n"
                 "}"),
                ("4. 모델 변환 허브", "HuggingFace 설정에서 타깃 코드를 생성합니다.", "java",
                 "import rs.synop.translate.SynopTranslate;\n\n"
                 "String ir = SynopTranslate.ingestHfConfig(llamaConfigJson, \"TinyLlama\").unwrap();\n"
                 "String wovenJson = SynopTranslate.weaveAll(ir).unwrap();"),
            ],
        ),
    ]

    lang_buttons = "".join(
        f'<button class="dev-lang-btn{" active" if key == "py" else ""}" data-dev-lang="{key}" type="button">{html.escape(label)}</button>'
        for key, label, _ in lang_specs
    )
    lang_panels_parts: list[str] = []
    for key, _label, steps in lang_specs:
        blocks = []
        for st_title, st_desc, code_lang, code_body in steps:
            blocks.append(
                f'<div class="code-step-title">{html.escape(st_title)}</div>'
                f'<p class="code-step-desc">{html.escape(st_desc)}</p>'
                + _ko_code_block(code_lang, code_body, copy_lbl)
            )
        lang_panels_parts.append(
            f'<div class="lang-only{" active" if key == "py" else ""}" data-dev-lang="{key}">{"".join(blocks)}</div>'
        )
    lang_panels_html = "\n".join(lang_panels_parts)

    return f"""
<section class="hero">
  <div class="hero-head">
    {hero_logo}
    <h1>{html.escape(ui["hero_title"])}</h1>
  </div>
  <p>{html.escape(ui["hero_desc"])}</p>
  <div class="hero-actions">
    <a class="btn primary" href="#code-start">{html.escape(ui["cta_start"])}</a>
    <a class="btn" href="#core-concepts">핵심 개념 14페이지</a>
    <a class="btn" href="reference/index.html">{html.escape(docs_reference.REF_UI["ko"]["nav_ref"])}</a>
    <a class="btn" href="api-explorer.html">{html.escape(ui["cta_api"])}</a>
  </div>
</section>

<h2>SynOP을 쓰는 이유</h2>
<div class="card-grid">
  <a class="card" href="concepts/compile-time-typestates-and-numeric-safety.html">
    <div class="path-num">안전성</div>
    <h3>NaN · Inf 오염 원천 차단</h3>
    <p>미검증 입력, 어텐션 마스크, 유한 텐서를 타입으로 구분하고 스텝 경계에서 비유한 기울기의 가중치 전이를 끊습니다.</p>
  </a>
  <a class="card" href="concepts/os-pal-and-dynamic-dlopen.html">
    <div class="path-num">하드웨어 이식</div>
    <h3>벤더 SDK 없는 단일 바이너리</h3>
    <p>CUDA·ROCm·Metal·Vulkan·TPU 드라이버를 실행 시점에 동적 탐색하고, GPU 세대별 DType 충돌을 사전에 방어합니다.</p>
  </a>
  <a class="card" href="concepts/paged-kv-and-radix-prefix-cache.html">
    <div class="path-num">서빙 · 압축</div>
    <h3>페이징 KV 캐시와 TurboQuant</h3>
    <p>고정 블록 페이징과 4튜플 프리픽스 공유로 VRAM 단편화를 없애고, 3~4비트 직교 회전 TurboQuant로 KV 메모리를 줄입니다.</p>
  </a>
  <a class="card" href="concepts/hub-and-spoke-ir-vs-ast-rewriter.html">
    <div class="path-num">변환 · 진단</div>
    <h3>기존 모델 변환과 통합 진단</h3>
    <p>PyTorch·HuggingFace·JAX 모델을 양방향 변환하고, 기울기 폭발·로짓 엔트로피·야코비안 스펙트럼을 한 곳에서 점검합니다.</p>
  </a>
</div>

<h2 id="code-start">{html.escape(ui["sec_quickstart"])}</h2>
<p>개발 중인 언어를 한 번 고르면 이 페이지의 코드와 아래 모든 가이드의 예제가 선택한 언어에 맞춰 자동으로 전환됩니다.</p>
<div class="dev-lang-strip" role="group" aria-label="개발 언어 선택">
  <span class="dev-lang-label">개발 언어</span>
  {lang_buttons}
</div>
{lang_panels_html}

{_render_ko_tutorials_section_html()}
<div id="core-concepts"></div>
{concepts_section_html}

<h2>{html.escape(ui["sec_manual"])}</h2>
<p>개념을 익힌 뒤 실제 구현과 운영 세부 사항을 주제별로 찾아보는 실무 가이드입니다.</p>
<div class="card-grid">{cards}</div>

<h2>{html.escape(ui["sec_ai"])}</h2>
<div class="card-grid">
  <a class="card" href="{root_base}llms.txt"><h3>llms.txt</h3><p>코딩 에이전트가 SynOP 문서 구조를 빠르게 파악할 수 있는 표준 인덱스입니다.</p></a>
  <a class="card" href="{root_base}llms-full.txt"><h3>llms-full.txt</h3><p>가이드와 핵심 명세를 단일 텍스트 파일로 묶은 컨텍스트 번들입니다.</p></a>
  <a class="card" href="{root_base}synop-api-catalog.json"><h3>synop-api-catalog.json</h3><p>소스에서 직접 추출한 구조화 API·심볼 카탈로그 JSON입니다.</p></a>
  <a class="card" href="ai-docs.html"><h3>AI 문서 안내</h3><p>로컬 RAG 청크(JSONL)와 자동화 연동 방법을 안내합니다.</p></a>
</div>
"""


def build_index_page(lang: str, ui: dict[str, Any], catalog: dict[str, Any], root_base: str) -> str:
    s = catalog["summary"]
    copy_lbl = html.escape(ui["copy_btn"])
    rp_title, rp_steps = READING_PATHS.get(lang, READING_PATHS["en"])
    path_html = "\n".join(
        f'<a class="path-step" href="{href}"><div class="path-num">{html.escape(num)}</div>'
        f'<div class="path-title">{html.escape(title)}</div>'
        f'<div class="path-desc">{html.escape(desc)}</div></a>'
        for num, title, desc, href in rp_steps
    )
    cards = "\n".join(
        f'<a class="card" href="guides/{g["slug"]}.html"><h3>{html.escape(g["title"])}</h3><p>{html.escape(g["desc"])}</p></a>'
        for g in ui["guides"]
    )
    hero_logo = (
        f'<img class="hero-logo" src="{root_base}assets/SynOP_logo.png" alt="SynOP Logo" />'
        if (REPO_ROOT / "SynOP_logo.png").exists()
        else ""
    )
    if lang == "ko":
        return render_shell(
            lang=lang,
            ui=ui,
            title=ui["nav_home"],
            body_html=_render_ko_index_body(ui, root_base, cards, hero_logo),
            active_key="home",
            page_rel="index.html",
            locale_base="",
            root_base=root_base,
            wide=True,
        )
    concepts_section_html = ""
    primary_cta_href = "guides/01-getting-started.html"
    primary_cta_label = ui["cta_start"]
    manual_heading = ui["sec_manual"]
    body = f"""
<section class="hero">
  <div class="hero-kicker">PURE RUST &middot; 0-UNSAFE CORE &middot; 7 HOST LANGUAGES &middot; 6 DOCS LOCALES</div>
  <div class="hero-head">
    {hero_logo}
    <h1>{html.escape(ui["hero_title"])}</h1>
  </div>
  <p>{html.escape(ui["hero_desc"])}</p>
  <div class="hero-actions">
    <a class="btn primary" href="{primary_cta_href}">{html.escape(primary_cta_label)}</a>
    <a class="btn" href="reference/index.html">{html.escape(docs_reference.REF_UI.get(lang, docs_reference.REF_UI["en"])["nav_ref"])}</a>
    <a class="btn" href="api-explorer.html">{html.escape(ui["cta_api"])}</a>
    <a class="btn" href="ai-docs.html">{html.escape(ui["cta_ai"])}</a>
  </div>
</section>

<div class="stats-grid">
  <div class="stat-card"><div class="stat-val">{s['workspace_crates']}</div><div class="stat-lbl">{html.escape(ui["stat_crates"])}</div></div>
  <div class="stat-card"><div class="stat-val">{s['ffi_c99_symbols']:,}</div><div class="stat-lbl">{html.escape(ui["stat_ffi"])}</div></div>
  <div class="stat-card"><div class="stat-val">{s['ffi_fixed_pods']}</div><div class="stat-lbl">{html.escape(ui["stat_pods"])}</div></div>
  <div class="stat-card"><div class="stat-val">{s['live_rl_trainers']}</div><div class="stat-lbl">{html.escape(ui["stat_rl"])}</div></div>
  <div class="stat-card"><div class="stat-val">{s['translate_dialects']}</div><div class="stat-lbl">{html.escape(ui["stat_dialects"])}</div></div>
  <div class="stat-card"><div class="stat-val">{s['core_ops']}</div><div class="stat-lbl">{html.escape(ui["stat_ops"])}</div></div>
</div>

<h2>{html.escape(rp_title)}</h2>
<div class="reading-path">{path_html}</div>

{concepts_section_html}

<h2>{html.escape(ui["sec_quickstart"])}</h2>
<div class="tabs-container" data-tab-group="lang">
  <div class="tabs-bar">
    <button class="tab-btn active" data-tab="py" type="button">Python (Central Hub)</button>
    <button class="tab-btn" data-tab="rs" type="button">Rust</button>
    <button class="tab-btn" data-tab="ts" type="button">TypeScript (N-API v9)</button>
    <button class="tab-btn" data-tab="cpp" type="button">C++20 (-fno-exceptions)</button>
    <button class="tab-btn" data-tab="cs" type="button">C# / Unity IL2CPP</button>
    <button class="tab-btn" data-tab="java" type="button">Java 23 Panama FFM</button>
    <button class="tab-btn" data-tab="go" type="button">Go (cgo)</button>
  </div>
  <div class="tab-panel active" data-panel="py">
    <div class="code-block"><div class="code-bar"><span class="code-lang">python</span><button class="copy-btn" data-copy type="button">{copy_lbl}</button></div><pre><code>from synop import translate

# Static models -> Canonical IR + HubOracle; Dynamic if/for/KV-cache -> Surgical AST Rewriter
receipt = translate.transpile_code(source_code, target="jax_flax_nnx", mode="auto")
print(receipt.code)
print(receipt.weight_remap_script)</code></pre></div>
  </div>
  <div class="tab-panel" data-panel="rs">
    <div class="code-block"><div class="code-bar"><span class="code-lang">rust</span><button class="copy-btn" data-copy type="button">{copy_lbl}</button></div><pre><code>use synop_translate::{{FrameworkDialect, SynopTranslationHub, ingest_hf_config_json}};

let model = ingest_hf_config_json(llama_cfg_json, Some("TinyLlama"))?;
let (_verified, report, all_seven) = SynopTranslationHub::weave_all(model)?;
assert!(report.passed);
let flax_code = &amp;all_seven[&amp;FrameworkDialect::JaxFlaxLinen].0.code;</code></pre></div>
  </div>
  <div class="tab-panel" data-panel="ts">
    <div class="code-block"><div class="code-bar"><span class="code-lang">typescript</span><button class="copy-btn" data-copy type="button">{copy_lbl}</button></div><pre><code>import {{ SynopTranslateHub }} from "@synop-rs/synop";

const ir = SynopTranslateHub.ingestHfConfig(llamaConfigJson, "TinyLlama");
const woven = SynopTranslateHub.weaveAll(ir);
console.log(Object.keys(woven.targets)); // all 7 target dialects</code></pre></div>
  </div>
  <div class="tab-panel" data-panel="cpp">
    <div class="code-block"><div class="code-bar"><span class="code-lang">cpp</span><button class="copy-btn" data-copy type="button">{copy_lbl}</button></div><pre><code>#include "synop/synop.hpp"

auto woven = synop::translate::weave_all(canonical_ir_json);
auto probs = fin.value().apply_additive_mask(mask.value()).value().softmax_mask_safe();</code></pre></div>
  </div>
  <div class="tab-panel" data-panel="cs">
    <div class="code-block"><div class="code-bar"><span class="code-lang">csharp</span><button class="copy-btn" data-copy type="button">{copy_lbl}</button></div><pre><code>using SynOP.Translate;

string ir = SynopTranslationHub.IngestHfConfig(llamaConfigJson, "TinyLlama");
string wovenJson = SynopTranslationHub.WeaveAll(ir);</code></pre></div>
  </div>
  <div class="tab-panel" data-panel="java">
    <div class="code-block"><div class="code-bar"><span class="code-lang">java</span><button class="copy-btn" data-copy type="button">{copy_lbl}</button></div><pre><code>import rs.synop.translate.SynopTranslate;

String ir = SynopTranslate.ingestHfConfig(llamaConfigJson, "TinyLlama").unwrap();
String wovenJson = SynopTranslate.weaveAll(ir).unwrap();</code></pre></div>
  </div>
  <div class="tab-panel" data-panel="go">
    <div class="code-block"><div class="code-bar"><span class="code-lang">go</span><button class="copy-btn" data-copy type="button">{copy_lbl}</button></div><pre><code>import "github.com/synop-rs/SynOP/go/synop"

fin, _ := synop.NewFiniteTensorFromFloat32([]float32{{1, 2, 0.5, 1.5}}, []int64{{2, 2}})
defer fin.Close()
probs, summary, _ := synop.ScoreDecisionCandidates([]float64{{2.2, -0.3}}, 1.0, nil)
gate, _ := synop.EvaluateEscalationGate(probs, 0.70, 0.15, 0.65)</code></pre></div>
  </div>
</div>

<h2>{html.escape(manual_heading)}</h2>
<div class="card-grid">{cards}</div>

<h2>{html.escape(ui["sec_ai"])}</h2>
<div class="card-grid">
  <a class="card" href="{root_base}llms.txt"><h3>llms.txt</h3><p>llmstxt.org standard entry index for AI coding assistants (Claude Code, Cursor, Gemini, Copilot).</p></a>
  <a class="card" href="{root_base}llms-full.txt"><h3>llms-full.txt</h3><p>Full single-file LLM context bundle combining all {len(EN_UI["guides"])} guides, {s['workspace_crates']} crates, {s['live_rl_trainers']} RL &amp; post-training trainers, and Hub rules.</p></a>
  <a class="card" href="{root_base}synop-api-catalog.json"><h3>synop-api-catalog.json</h3><p>Zero-drift JSON catalog: {s['ffi_c99_symbols']:,} FFI symbols, {s['ffi_fixed_pods']} PODs, {s['core_ops']} core ops, {s['translate_rewrite_ops']} rewrite rules.</p></a>
  <a class="card" href="{root_base}synop-rag-chunks.jsonl"><h3>synop-rag-chunks.jsonl</h3><p>Pre-chunked section JSONL dataset ready for vector databases and local RAG retrieval.</p></a>
</div>
"""
    return render_shell(
        lang=lang,
        ui=ui,
        title=ui["nav_home"],
        body_html=body,
        active_key="home",
        page_rel="index.html",
        locale_base="",
        root_base=root_base,
        wide=True,
    )


def build_api_explorer_page(
    lang: str,
    ui: dict[str, Any],
    catalog: dict[str, Any],
    sym_data: dict[str, Any],
    root_base: str,
) -> str:
    s = catalog["summary"]
    rui = docs_reference.REF_UI.get(lang, docs_reference.REF_UI["en"])
    counts = sym_data["counts_by_lang"]

    lang_pills = [
        f'<button class="lang-pill active" data-lang-filter="all" type="button">'
        f'{html.escape(rui["all_langs"])} ({sym_data["total_symbols"]:,})</button>'
    ]
    for k, lbl, _ in docs_reference.LANG_SPECS:
        lang_pills.append(
            f'<button class="lang-pill" data-lang-filter="{k}" type="button">'
            f'{html.escape(lbl)} ({counts.get(k, 0):,})</button>'
        )

    cat_opts = [f'<option value="all">{html.escape(rui["all_cats"])}</option>']
    for c in docs_reference.CATEGORIES:
        ctitle = c["titles"].get(lang, c["titles"]["en"])
        cat_opts.append(f'<option value="{c["slug"]}">{html.escape(ctitle)} ({sym_data["categories"].get(c["slug"], 0):,})</option>')

    body = f"""
<h1>{html.escape(rui["explorer_title"])}</h1>
<p>{html.escape(rui["explorer_desc"])}</p>

<div class="lang-filter-bar" id="exp-lang-pills">{"".join(lang_pills)}</div>

<div class="explorer-bar">
  <select id="exp-view">
    <option value="commands">{html.escape(rui["sidebar_ref"])} ({sym_data["total_symbols"]:,})</option>
    <option value="ffi_pods">Fixed-Layout PODs ({s['ffi_fixed_pods']})</option>
    <option value="crates">Workspace Crates ({s['workspace_crates']})</option>
    <option value="core_ops">SSOT Core Ops ({s['core_ops']})</option>
    <option value="rl_trainers">Live RL Trainers ({s['live_rl_trainers']})</option>
    <option value="rewrite_ops">Hub Rewrite Ops ({s['translate_rewrite_ops']})</option>
  </select>
  <select id="exp-cat">{"".join(cat_opts)}</select>
  <select id="exp-kind">
    <option value="all">{html.escape(rui["all_kinds"])}</option>
    <option value="command">command</option>
    <option value="function">function</option>
    <option value="type">type</option>
    <option value="const">const</option>
    <option value="module">module</option>
  </select>
  <input id="exp-query" type="search" placeholder="{html.escape(ui['api_filter_placeholder'])}" />
  <span id="exp-count" class="pill pill-accent">Loading...</span>
</div>

<div class="table-wrap">
  <table id="exp-table">
    <thead id="exp-head"></thead>
    <tbody id="exp-body"></tbody>
  </table>
</div>
"""
    cat_labels_json = json.dumps(
        {c["slug"]: c["titles"].get(lang, c["titles"]["en"]) for c in docs_reference.CATEGORIES},
        ensure_ascii=False,
    )
    script = f"""<script>
(async function () {{
  const viewEl = document.getElementById("exp-view");
  const catEl = document.getElementById("exp-cat");
  const kindEl = document.getElementById("exp-kind");
  const queryEl = document.getElementById("exp-query");
  const pillsWrap = document.getElementById("exp-lang-pills");
  const headEl = document.getElementById("exp-head");
  const bodyEl = document.getElementById("exp-body");
  const countEl = document.getElementById("exp-count");
  const catLabels = {cat_labels_json};
  const badgeMap = {{
    cli: ["CLI", "badge-cli"], rust: ["Rust", "badge-rust"], python: ["Python", "badge-python"],
    ts: ["TypeScript", "badge-ts"], cpp: ["C++20", "badge-cpp"], c99: ["C99 FFI", "badge-c99"],
    csharp: ["C# / Unity", "badge-csharp"], java: ["Java 23 / KMP", "badge-java"],
    go: ["Go (cgo)", "badge-go"]
  }};
  let activeLang = "all";

  const [cmdResp, catResp] = await Promise.all([
    fetch("{root_base}synop-commands-index.json"),
    fetch("{root_base}synop-api-catalog.json")
  ]);
  const cmds = await cmdResp.json();
  const cat = await catResp.json();

  function esc(s) {{
    return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
  }}

  function render() {{
    const view = viewEl.value;
    const isCmdView = view === "commands";
    catEl.style.display = isCmdView ? "" : "none";
    kindEl.style.display = isCmdView ? "" : "none";
    pillsWrap.style.display = isCmdView ? "" : "none";

    const q = queryEl.value.trim().toLowerCase();
    let cols = [], rows = [];
    if (isCmdView) {{
      const cFilter = catEl.value;
      const kFilter = kindEl.value;
      cols = ["{html.escape(rui['col_lang'])}", "{html.escape(rui['col_symbol'])}", "{html.escape(rui['col_kind'])}", "Category", "{html.escape(rui['col_module'])}"];
      const filtered = cmds.filter((x) => {{
        if (activeLang !== "all" && x.lang !== activeLang) return false;
        if (cFilter !== "all" && x.category !== cFilter) return false;
        if (kFilter !== "all" && x.kind !== kFilter) return false;
        if (!q) return true;
        return (x.name + " " + (x.sig || "") + " " + (x.desc || "") + " " + x.module + " " + x.category + " " + x.lang).toLowerCase().includes(q);
      }});
      rows = filtered.map((x) => {{
        const [lbl, cls] = badgeMap[x.lang] || [x.lang, ""];
        const copyVal = x.lang === "cli" ? x.name : (x.usage || x.name);
        return [
          `<span class="lang-badge ${{cls}}">${{esc(lbl)}}</span>`,
          `<div class="cmd-cell"><code>${{esc(x.sig || x.name)}}</code><button class="copy-mini" data-copy-text="${{esc(copyVal)}}" type="button">{html.escape(rui['copy'])}</button></div><div class="cell-sub">${{esc(x.desc || x.usage)}}</div>`,
          `<span class="pill">${{esc(x.kind)}}</span>`,
          `<a href="reference/${{esc(x.category)}}.html">${{esc(catLabels[x.category] || x.category)}}</a>`,
          `<code>${{esc(x.module)}}</code>`
        ];
      }});
    }} else if (view === "ffi_pods") {{
      cols = ["POD Struct", "Exact Size (Bytes)", "Module", "Header"];
      rows = cat.ffi_pods
        .filter((x) => !q || (x.name + " " + x.module + " " + x.header).toLowerCase().includes(q))
        .map((x) => [`<code>${{esc(x.name)}}</code>`, `${{x.size_bytes}} B`, `<span class="pill">${{esc(x.module)}}</span>`, `<code>${{esc(x.header)}}</code>`]);
    }} else if (view === "crates") {{
      cols = ["Crate", "Path", "Safety", "Internal Dependencies", "Description"];
      rows = cat.crates
        .filter((x) => !q || (x.name + " " + x.description + " " + x.path).toLowerCase().includes(q))
        .map((x) => [
          `<code>${{esc(x.name)}}</code>`,
          `<code>${{esc(x.path)}}</code>`,
          x.forbids_unsafe ? '<span class="pill">forbid(unsafe)</span>' : '<span class="pill pill-accent">audited</span>',
          x.internal_deps.map((d) => `<code>${{esc(d)}}</code>`).join(" ") || "—",
          esc(x.description || "—")
        ]);
    }} else if (view === "core_ops") {{
      cols = ["Canonical Core Op", "Hex", "Inputs", "Outputs", "Flags"];
      rows = cat.core_ops
        .filter((x) => !q || x.name.toLowerCase().includes(q))
        .map((x) => [`<code>${{esc(x.name)}}</code>`, `<code>${{esc(x.hex)}}</code>`, String(x.num_inputs), String(x.num_outputs), `<code>${{esc(x.flags_hex)}}</code>`]);
    }} else if (view === "rl_trainers") {{
      cols = ["Trainer", "Family"];
      rows = cat.rl_trainers
        .filter((x) => !q || (x.name + " " + x.family).toLowerCase().includes(q))
        .map((x) => [`<code>${{esc(x.name)}}</code>`, `<span class="pill">${{esc(x.family)}}</span>`]);
    }} else if (view === "rewrite_ops") {{
      cols = ["Canonical Hub Key", "Rust Variant", "Category"];
      rows = cat.translate.rewrite_ops
        .filter((x) => !q || (x.canonical_key + " " + x.variant + " " + x.category).toLowerCase().includes(q))
        .map((x) => [`<code>${{esc(x.canonical_key)}}</code>`, `<code>${{esc(x.variant)}}</code>`, `<span class="pill">${{esc(x.category)}}</span>`]);
    }}

    const limit = 300;
    countEl.textContent = rows.length > limit
      ? `{rui["showing"]} ${{limit}} / ${{rows.length}} {rui["items"]}`
      : `${{rows.length}} {rui["items"]}`;
    headEl.innerHTML = "<tr>" + cols.map((c) => `<th>${{c}}</th>`).join("") + "</tr>";
    bodyEl.innerHTML = rows.slice(0, limit).map((r) => "<tr>" + r.map((c) => `<td>${{c}}</td>`).join("") + "</tr>").join("");
  }}

  pillsWrap.querySelectorAll(".lang-pill").forEach((btn) => {{
    btn.addEventListener("click", () => {{
      activeLang = btn.getAttribute("data-lang-filter") || "all";
      pillsWrap.querySelectorAll(".lang-pill").forEach((b) => b.classList.toggle("active", b === btn));
      render();
    }});
  }});
  viewEl.addEventListener("change", render);
  catEl.addEventListener("change", render);
  kindEl.addEventListener("change", render);
  queryEl.addEventListener("input", render);
  render();
}})();
</script>"""
    return render_shell(
        lang=lang,
        ui=ui,
        title=ui["nav_api"],
        body_html=body,
        active_key="api-explorer",
        page_rel="api-explorer.html",
        locale_base="",
        root_base=root_base,
        wide=True,
        extra_scripts=script,
    )


def build_ai_docs_page(lang: str, ui: dict[str, Any], catalog: dict[str, Any], chunk_count: int, root_base: str) -> str:
    s = catalog["summary"]
    copy_lbl = html.escape(ui["copy_btn"])
    body = f"""
<h1>{html.escape(ui["ai_title"])}</h1>
<p>{html.escape(ui["ai_desc"])}</p>

<div class="table-wrap">
<table>
  <thead><tr><th>Artifact</th><th>Format</th><th>Contents</th><th>Link</th></tr></thead>
  <tbody>
    <tr><td><code>llms.txt</code></td><td><a href="https://llmstxt.org" target="_blank" rel="noopener">llmstxt.org</a></td><td>Concise top-level index of SynOP architecture, metrics, and 6-locale guide URLs</td><td><a href="{root_base}llms.txt">llms.txt</a></td></tr>
    <tr><td><code>llms-full.txt</code></td><td>Markdown Context</td><td>Complete single-file context combining all {len(EN_UI["guides"])} guides, {s['workspace_crates']} crates, {s['live_rl_trainers']} trainers &amp; {s['translate_rewrite_ops']} Hub rewrite rules</td><td><a href="{root_base}llms-full.txt">llms-full.txt</a></td></tr>
    <tr><td><code>synop-api-catalog.json</code></td><td>RFC 8259 JSON</td><td>Live source-extracted inventory: {s['ffi_c99_symbols']:,} C99 FFI symbols, {s['ffi_fixed_pods']} PODs, {s['core_ops']} core ops, {s['workspace_crates']} crates</td><td><a href="{root_base}synop-api-catalog.json">synop-api-catalog.json</a></td></tr>
    <tr><td><code>synop-rag-chunks.jsonl</code></td><td>JSON Lines (RAG)</td><td>{chunk_count} pre-chunked documentation sections with stable anchor URLs &amp; token counts</td><td><a href="{root_base}synop-rag-chunks.jsonl">synop-rag-chunks.jsonl</a></td></tr>
    <tr><td><code>SynOP-Handbook.html</code></td><td>Offline HTML / PDF</td><td>Self-contained printable reference handbook (localized)</td><td><a href="SynOP-Handbook.html">SynOP-Handbook.html</a></td></tr>
  </tbody>
</table>
</div>

<h2>CLI / Agent Integration</h2>
<div class="code-block"><div class="code-bar"><span class="code-lang">bash</span><button class="copy-btn" data-copy type="button">{copy_lbl}</button></div><pre><code># 1. Fetch llmstxt.org entrypoint:
curl -s {SITE_BASE_URL}/llms.txt

# 2. Inspect exact live-extracted FFI/POD/Op counts programmatically:
python3 -c 'import json; cat = json.load(open("docs/dist/synop-api-catalog.json")); print(cat["summary"])'

# 3. Rebuild all 6 language sites &amp; AI artifacts directly from source:
python3 scripts/build_docs.py --verify</code></pre></div>
"""
    return render_shell(
        lang=lang,
        ui=ui,
        title=ui["nav_ai"],
        body_html=body,
        active_key="ai-docs",
        page_rel="ai-docs.html",
        locale_base="",
        root_base=root_base,
        wide=True,
    )


def build_architecture_page(lang: str, ui: dict[str, Any], catalog: dict[str, Any], root_base: str) -> str:
    s = catalog["summary"]
    overview_pngs = [
        ("01-full-layer-dag.png", "01. Full Layer Dependency DAG (Foundation → L0–L6 → Interop)"),
        ("02-compute-and-quantization.png", "02. Compute Core, Attention & Block Quantization Architecture"),
        ("03-introspection-and-control.png", "03. Deep Introspection, Telemetry & Safety Control Plane"),
        ("04-dual-axis-translator.png", "04. Dual-Axis Interop: Central Hub Translator & C99 FFI"),
        ("05-six-domain-multimodal-looped-physical-ai.png", "05. 6-Domain Multimodal, Looped Diffusion, Intern-S2-Mobius & Physical AI Stack"),
        ("06-external-synop-serve-and-inv5-boundary.png", "06. External SynOP-Serve (237 Models / 129 LLMs) & Strict INV-5 One-Way Firewall"),
    ]
    gallery_items = []
    for fname, cap in overview_pngs:
        if (ARCH_DIR / "diagrams" / "01-architecture" / "rendered" / fname).exists():
            gallery_items.append(
                f'<figure class="arch-fig">'
                f'<a href="{root_base}assets/diagrams/{fname}" target="_blank" rel="noopener">'
                f'<img src="{root_base}assets/diagrams/{fname}" alt="{html.escape(cap)}" loading="lazy" />'
                f'</a><figcaption>{html.escape(cap)}</figcaption></figure>'
            )
    gallery_html = f'<div class="arch-gallery">{"".join(gallery_items)}</div>' if gallery_items else ""

    rows = "\n".join(
        f'<tr><td><code>{html.escape(d["file"])}</code></td><td>{html.escape(d["title"])}</td>'
        f'<td><a href="{REPO_URL}/blob/main/{html.escape(d["path"])}" target="_blank" rel="noopener">GitHub Spec</a></td></tr>'
        for d in catalog["architecture_specs"]
    )
    body = f"""
<h1>{html.escape(ui["arch_title"])}</h1>
<p>{html.escape(ui["arch_desc"])} (<strong>{s['architecture_specs']}</strong> specs &middot; <strong>{s['rendered_uml_diagrams']}</strong> rendered PlantUML diagrams)</p>

{gallery_html}

<h2>UML Specifications</h2>
<div class="table-wrap">
<table>
  <thead><tr><th>Specification</th><th>Title</th><th>Source</th></tr></thead>
  <tbody>{rows}</tbody>
</table>
</div>
"""
    return render_shell(
        lang=lang,
        ui=ui,
        title=ui["nav_arch"],
        body_html=body,
        active_key="architecture",
        page_rel="architecture.html",
        locale_base="",
        root_base=root_base,
        wide=True,
    )


def build_offline_handbook(
    lang: str,
    ui: dict[str, Any],
    catalog: dict[str, Any],
    guide_html_sections: list[tuple[str, str]],
) -> str:
    s = catalog["summary"]
    toc_links = "\n".join(
        f'<li><a href="#guide-{g["slug"]}">{html.escape(g["title"])}</a></li>'
        for g in ui["guides"]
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
<html lang="{html.escape(lang)}" data-theme="light">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>SynOP Complete Reference Handbook ({html.escape(ui['native_name'])})</title>
  <style>
    {SITE_CSS}
    body {{ max-width: 980px; margin: 0 auto; padding: 2rem 2.2rem 4rem; }}
    .chapter {{ margin-top: 3rem; padding-top: 1.5rem; border-top: 2px solid var(--border); }}
    @media print {{
      body {{ padding: 0; font-size: 10.5pt; }}
      .chapter {{ page-break-before: always; border-top: none; }}
      .copy-btn {{ display: none; }}
    }}
  </style>
</head>
<body>
  <header class="hero">
    <div class="hero-kicker">SYNOP COMPLETE REFERENCE HANDBOOK &middot; {html.escape(ui['native_name'].upper())}</div>
    <h1>{html.escape(ui["hero_title"])}</h1>
    <p>{html.escape(ui["hero_desc"])}</p>
    <p><strong>{s['workspace_crates']} Crates</strong> &middot; <strong>{s['ffi_c99_symbols']:,} C99 FFI Symbols</strong> &middot; <strong>{s['ffi_fixed_pods']} PODs</strong> &middot; <strong>{s['live_rl_trainers']} Live RL Trainers</strong> &middot; <strong>{s['translate_dialects']} Dialects</strong> &middot; <strong>{s['core_ops']} Core Ops</strong> &middot; UTC {catalog['generated_utc']}</p>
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
# 5. Multi-Locale Site Builder
# ============================================================================

def build_locale(
    lang: str,
    catalog: dict[str, Any],
    sym_data: dict[str, Any],
    specs_by_cat: dict[str, list[dict[str, Any]]],
    pod_schemas: list[dict[str, Any]],
    rag_chunk_count_global: int,
) -> tuple[list[dict[str, Any]], int, str]:
    """Builds all pages for a single locale (`en` at site root, others at `docs/site/<lang>/`)."""
    ui = load_locale_ui(lang)
    rui = docs_reference.REF_UI.get(lang, docs_reference.REF_UI["en"])
    sl_ui = docs_specs._sl(lang)
    out_dir = SITE_DIR if lang == "en" else SITE_DIR / lang
    root_base_top = "" if lang == "en" else "../"
    root_base_guide = "../" if lang == "en" else "../../"
    root_base_spec = "../../" if lang == "en" else "../../../"
    url_prefix = SITE_BASE_URL if lang == "en" else f"{SITE_BASE_URL}/{lang}"

    (out_dir / "guides").mkdir(parents=True, exist_ok=True)
    (out_dir / "concepts").mkdir(parents=True, exist_ok=True)
    (out_dir / "reference").mkdir(parents=True, exist_ok=True)

    slug_to_cat: dict[str, tuple[str, str]] = {}
    for _cs, _items in specs_by_cat.items():
        for _sp in _items:
            slug_to_cat[_sp["slug"]] = (_cs, _sp["name"])

    search_index: list[dict[str, str]] = []
    locale_rag_chunks: list[dict[str, Any]] = []
    handbook_sections: list[tuple[str, str]] = []
    guides_list = ui["guides"]

    for idx, g in enumerate(guides_list):
        slug = g["slug"]
        title = g["title"]
        md_path = resolve_guide_md_path(lang, slug)
        md_text = md_path.read_text(encoding="utf-8")
        body_html, toc = render_markdown(md_text, page_is_guide=True, copy_label=ui["copy_btn"])
        handbook_sections.append((slug, body_html))

        prev_link = (
            f'<a href="{guides_list[idx - 1]["slug"]}.html">&larr; {html.escape(guides_list[idx - 1]["title"])}</a>'
            if idx > 0
            else "<span></span>"
        )
        next_link = (
            f'<a href="{guides_list[idx + 1]["slug"]}.html">{html.escape(guides_list[idx + 1]["title"])} &rarr;</a>'
            if idx + 1 < len(guides_list)
            else f'<a href="../api-explorer.html">{html.escape(ui["nav_api"])} &rarr;</a>'
        )
        full_body = body_html + f'<nav class="pager">{prev_link}{next_link}</nav>'
        page_html = render_shell(
            lang=lang,
            ui=ui,
            title=title,
            body_html=full_body,
            active_key=slug,
            page_rel=f"guides/{slug}.html",
            locale_base="../",
            root_base=root_base_guide,
            toc=toc,
            wide=False,
        )
        (out_dir / "guides" / f"{slug}.html").write_text(page_html, encoding="utf-8")

        chunks = chunk_markdown_for_rag(
            f"{lang}/{slug}" if lang != "en" else slug,
            f"{url_prefix}/guides/{slug}.html",
            md_text,
            ["guide", lang, slug],
        )
        locale_rag_chunks.extend(chunks)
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

    for t in catalog["rl_trainers"]:
        search_index.append(
            {
                "title": f"RL Trainer: {t['name']}",
                "section": f"family={t['family']}",
                "url": "api-explorer.html",
                "excerpt": f"Live universal RL trainer {t['name']} ({t['family']}).",
            }
        )
    for c in catalog["crates"]:
        search_index.append(
            {
                "title": f"Crate: {c['name']}",
                "section": c["path"],
                "url": "api-explorer.html",
                "excerpt": c["description"] or f"SynOP crate {c['name']}.",
            }
        )

    # Build Korean Basics Tutorials (/tutorials/basics/<slug>.html) & Roadmap (/roadmap.html)
    if lang == "ko":
        tut_out = out_dir / "tutorials" / "basics"
        tut_out.mkdir(parents=True, exist_ok=True)
        for t_idx, tmeta in enumerate(KO_TUTORIALS_BASICS):
            t_slug = tmeta["slug"]
            t_md_path = I18N_DIR / "ko" / "tutorials" / "basics" / f"{t_slug}.md"
            if not t_md_path.exists():
                continue
            t_body, t_toc = render_markdown(
                t_md_path.read_text(encoding="utf-8"),
                page_is_guide=True,
                copy_label=ui["copy_btn"],
            )
            t_prev = (
                f'<a href="{KO_TUTORIALS_BASICS[t_idx - 1]["slug"]}.html">&larr; {html.escape(KO_TUTORIALS_BASICS[t_idx - 1]["title"])}</a>'
                if t_idx > 0
                else f'<a href="../../index.html">&larr; {html.escape(ui["nav_home"])}</a>'
            )
            t_next = (
                f'<a href="{KO_TUTORIALS_BASICS[t_idx + 1]["slug"]}.html">{html.escape(KO_TUTORIALS_BASICS[t_idx + 1]["title"])} &rarr;</a>'
                if t_idx + 1 < len(KO_TUTORIALS_BASICS)
                else '<a href="../../roadmap.html">문서 · 설명집 로드맵 &rarr;</a>'
            )
            t_html = render_shell(
                lang=lang,
                ui=ui,
                title=tmeta["title"],
                body_html=t_body + f'<nav class="pager">{t_prev}{t_next}</nav>',
                active_key=f"tut-{t_slug}",
                page_rel=f"tutorials/basics/{t_slug}.html",
                locale_base="../../",
                root_base="../../../",
                toc=t_toc,
                wide=False,
            )
            (tut_out / f"{t_slug}.html").write_text(t_html, encoding="utf-8")
            search_index.append(
                {
                    "title": tmeta["title"],
                    "section": "설명집 · 입문 튜토리얼",
                    "url": f"tutorials/basics/{t_slug}.html",
                    "excerpt": tmeta["desc"],
                }
            )
        plat_out = out_dir / "tutorials" / "platforms"
        plat_out.mkdir(parents=True, exist_ok=True)
        for p_idx, pmeta in enumerate(KO_TUTORIALS_PLATFORMS):
            p_slug = pmeta["slug"]
            p_md_path = I18N_DIR / "ko" / "tutorials" / "platforms" / f"{p_slug}.md"
            if not p_md_path.exists():
                continue
            p_body, p_toc = render_markdown(
                p_md_path.read_text(encoding="utf-8"),
                page_is_guide=True,
                copy_label=ui["copy_btn"],
            )
            p_prev = (
                f'<a href="{KO_TUTORIALS_PLATFORMS[p_idx - 1]["slug"]}.html">&larr; {html.escape(KO_TUTORIALS_PLATFORMS[p_idx - 1]["title"])}</a>'
                if p_idx > 0
                else '<a href="../basics/08-first-inference-and-eval.html">&larr; 입문 튜토리얼</a>'
            )
            p_next = (
                f'<a href="{KO_TUTORIALS_PLATFORMS[p_idx + 1]["slug"]}.html">{html.escape(KO_TUTORIALS_PLATFORMS[p_idx + 1]["title"])} &rarr;</a>'
                if p_idx + 1 < len(KO_TUTORIALS_PLATFORMS)
                else f'<a href="../recipes/{KO_TUTORIALS_RECIPES[0]["slug"]}.html">도메인 쿡북 &rarr;</a>'
            )
            p_html = render_shell(
                lang=lang,
                ui=ui,
                title=f"{pmeta['title']} 통합 가이드",
                body_html=p_body + f'<nav class="pager">{p_prev}{p_next}</nav>',
                active_key=f"plat-{p_slug}",
                page_rel=f"tutorials/platforms/{p_slug}.html",
                locale_base="../../",
                root_base="../../../",
                toc=p_toc,
                wide=False,
            )
            (plat_out / f"{p_slug}.html").write_text(p_html, encoding="utf-8")
            search_index.append(
                {
                    "title": f"{pmeta['title']} 통합 가이드",
                    "section": "설명집 · 언어 · 플랫폼",
                    "url": f"tutorials/platforms/{p_slug}.html",
                    "excerpt": pmeta["desc"],
                }
            )
        rec_out = out_dir / "tutorials" / "recipes"
        rec_out.mkdir(parents=True, exist_ok=True)
        for r_idx, rmeta in enumerate(KO_TUTORIALS_RECIPES):
            r_slug = rmeta["slug"]
            r_md_path = I18N_DIR / "ko" / "tutorials" / "recipes" / f"{r_slug}.md"
            if not r_md_path.exists():
                continue
            r_body, r_toc = render_markdown(
                r_md_path.read_text(encoding="utf-8"),
                page_is_guide=True,
                copy_label=ui["copy_btn"],
            )
            r_prev = (
                f'<a href="{KO_TUTORIALS_RECIPES[r_idx - 1]["slug"]}.html">&larr; {html.escape(KO_TUTORIALS_RECIPES[r_idx - 1]["title"])}</a>'
                if r_idx > 0
                else f'<a href="../platforms/{KO_TUTORIALS_PLATFORMS[-1]["slug"]}.html">&larr; 플랫폼 통합서</a>'
            )
            r_next = (
                f'<a href="{KO_TUTORIALS_RECIPES[r_idx + 1]["slug"]}.html">{html.escape(KO_TUTORIALS_RECIPES[r_idx + 1]["title"])} &rarr;</a>'
                if r_idx + 1 < len(KO_TUTORIALS_RECIPES)
                else f'<a href="../../operations/{KO_OPERATIONS_DOCS[0]["slug"]}.html">운영 · 문제 해결 &rarr;</a>'
            )
            r_html = render_shell(
                lang=lang,
                ui=ui,
                title=rmeta["title"],
                body_html=r_body + f'<nav class="pager">{r_prev}{r_next}</nav>',
                active_key=f"rec-{r_slug}",
                page_rel=f"tutorials/recipes/{r_slug}.html",
                locale_base="../../",
                root_base="../../../",
                toc=r_toc,
                wide=False,
            )
            (rec_out / f"{r_slug}.html").write_text(r_html, encoding="utf-8")
            search_index.append(
                {
                    "title": rmeta["title"],
                    "section": "설명집 · 도메인 쿡북",
                    "url": f"tutorials/recipes/{r_slug}.html",
                    "excerpt": rmeta["desc"],
                }
            )
        math_out = out_dir / "tutorials" / "math"
        math_out.mkdir(parents=True, exist_ok=True)
        for m_idx, mmeta in enumerate(KO_TUTORIALS_MATH):
            m_slug = mmeta["slug"]
            m_md_path = I18N_DIR / "ko" / "tutorials" / "math" / f"{m_slug}.md"
            if not m_md_path.exists():
                continue
            m_body, m_toc = render_markdown(
                m_md_path.read_text(encoding="utf-8"),
                page_is_guide=True,
                copy_label=ui["copy_btn"],
            )
            m_prev = (
                f'<a href="{KO_TUTORIALS_MATH[m_idx - 1]["slug"]}.html">&larr; {html.escape(KO_TUTORIALS_MATH[m_idx - 1]["title"])}</a>'
                if m_idx > 0
                else f'<a href="../recipes/{KO_TUTORIALS_RECIPES[-1]["slug"]}.html">&larr; 도메인 쿡북</a>'
            )
            m_next = (
                f'<a href="{KO_TUTORIALS_MATH[m_idx + 1]["slug"]}.html">{html.escape(KO_TUTORIALS_MATH[m_idx + 1]["title"])} &rarr;</a>'
                if m_idx + 1 < len(KO_TUTORIALS_MATH)
                else f'<a href="../../operations/{KO_OPERATIONS_DOCS[0]["slug"]}.html">운영 · 문제 해결 &rarr;</a>'
            )
            m_html = render_shell(
                lang=lang,
                ui=ui,
                title=mmeta["title"],
                body_html=m_body + f'<nav class="pager">{m_prev}{m_next}</nav>',
                active_key=f"math-{m_slug}",
                page_rel=f"tutorials/math/{m_slug}.html",
                locale_base="../../",
                root_base="../../../",
                toc=m_toc,
                wide=False,
            )
            (math_out / f"{m_slug}.html").write_text(m_html, encoding="utf-8")
            search_index.append(
                {
                    "title": mmeta["title"],
                    "section": "설명집 · 수학 엔진 튜토리얼",
                    "url": f"tutorials/math/{m_slug}.html",
                    "excerpt": mmeta["desc"],
                }
            )
        ops_out = out_dir / "operations"
        ops_out.mkdir(parents=True, exist_ok=True)
        for o_idx, ometa in enumerate(KO_OPERATIONS_DOCS):
            o_slug = ometa["slug"]
            o_md_path = I18N_DIR / "ko" / "operations" / f"{o_slug}.md"
            if not o_md_path.exists():
                continue
            o_body, o_toc = render_markdown(
                o_md_path.read_text(encoding="utf-8"),
                page_is_guide=True,
                copy_label=ui["copy_btn"],
            )
            o_prev = (
                f'<a href="{KO_OPERATIONS_DOCS[o_idx - 1]["slug"]}.html">&larr; {html.escape(KO_OPERATIONS_DOCS[o_idx - 1]["title"])}</a>'
                if o_idx > 0
                else f'<a href="../tutorials/recipes/{KO_TUTORIALS_RECIPES[-1]["slug"]}.html">&larr; 도메인 쿡북</a>'
            )
            o_next = (
                f'<a href="{KO_OPERATIONS_DOCS[o_idx + 1]["slug"]}.html">{html.escape(KO_OPERATIONS_DOCS[o_idx + 1]["title"])} &rarr;</a>'
                if o_idx + 1 < len(KO_OPERATIONS_DOCS)
                else f'<a href="../concepts/{KO_EXTRA_CONCEPTS[0]["slug"]}.html">심화 핵심 개념 &rarr;</a>'
            )
            o_html = render_shell(
                lang=lang,
                ui=ui,
                title=ometa["title"],
                body_html=o_body + f'<nav class="pager">{o_prev}{o_next}</nav>',
                active_key=f"op-{o_slug}",
                page_rel=f"operations/{o_slug}.html",
                locale_base="../",
                root_base="../../",
                toc=o_toc,
                wide=False,
            )
            (ops_out / f"{o_slug}.html").write_text(o_html, encoding="utf-8")
            search_index.append(
                {
                    "title": ometa["title"],
                    "section": "Docs · 운영 · 문제 해결",
                    "url": f"operations/{o_slug}.html",
                    "excerpt": ometa["desc"],
                }
            )
        extra_c_out = out_dir / "concepts"
        extra_c_out.mkdir(parents=True, exist_ok=True)
        for ec_idx, ecmeta in enumerate(KO_EXTRA_CONCEPTS):
            ec_slug = ecmeta["slug"]
            ec_md_path = I18N_DIR / "ko" / "concepts" / f"{ec_slug}.md"
            if not ec_md_path.exists():
                continue
            ec_body, ec_toc = render_markdown(
                ec_md_path.read_text(encoding="utf-8"),
                page_is_guide=True,
                copy_label=ui["copy_btn"],
            )
            ec_prev = (
                f'<a href="{KO_EXTRA_CONCEPTS[ec_idx - 1]["slug"]}.html">&larr; {html.escape(KO_EXTRA_CONCEPTS[ec_idx - 1]["title"])}</a>'
                if ec_idx > 0
                else f'<a href="../operations/{KO_OPERATIONS_DOCS[-1]["slug"]}.html">&larr; 운영 · 문제 해결</a>'
            )
            ec_next = (
                f'<a href="{KO_EXTRA_CONCEPTS[ec_idx + 1]["slug"]}.html">{html.escape(KO_EXTRA_CONCEPTS[ec_idx + 1]["title"])} &rarr;</a>'
                if ec_idx + 1 < len(KO_EXTRA_CONCEPTS)
                else '<a href="../roadmap.html">문서 · 설명집 로드맵 &rarr;</a>'
            )
            ec_html = render_shell(
                lang=lang,
                ui=ui,
                title=ecmeta["title"],
                body_html=ec_body + f'<nav class="pager">{ec_prev}{ec_next}</nav>',
                active_key=f"ec-{ec_slug}",
                page_rel=f"concepts/{ec_slug}.html",
                locale_base="../",
                root_base="../../",
                toc=ec_toc,
                wide=False,
            )
            (extra_c_out / f"{ec_slug}.html").write_text(ec_html, encoding="utf-8")
            search_index.append(
                {
                    "title": ecmeta["title"],
                    "section": "Docs · 심화 개념",
                    "url": f"concepts/{ec_slug}.html",
                    "excerpt": ecmeta["desc"],
                }
            )
        roadmap_md_path = I18N_DIR / "ko" / "ROADMAP.md"
        if roadmap_md_path.exists():
            rm_body, rm_toc = render_markdown(
                roadmap_md_path.read_text(encoding="utf-8"),
                page_is_guide=True,
                copy_label=ui["copy_btn"],
            )
            rm_html = render_shell(
                lang=lang,
                ui=ui,
                title="문서 · 설명집 전체 로드맵",
                body_html=rm_body,
                active_key="ko-roadmap",
                page_rel="roadmap.html",
                locale_base="",
                root_base="../",
                toc=rm_toc,
                wide=False,
            )
            (out_dir / "roadmap.html").write_text(rm_html, encoding="utf-8")
            search_index.append(
                {
                    "title": "문서 · 설명집 전체 로드맵",
                    "section": "설명집 · 계획",
                    "url": "roadmap.html",
                    "excerpt": "Docs 및 설명집 신설 문서 45편 전체 목록",
                }
            )

    # Build dedicated Concept Primers (/concepts/<slug>.html — "What Is X?")
    all_concepts = _all_concepts_meta()
    for c_idx, cmeta in enumerate(all_concepts):
        c_slug = cmeta["slug"]
        c_title = cmeta["titles"].get(lang, cmeta["titles"]["en"])
        c_loc_path = I18N_DIR / lang / "concepts" / f"{c_slug}.md"
        c_en_path = DOCS_DIR / "concepts" / f"{c_slug}.md"
        c_md_path = c_loc_path if (lang != "en" and c_loc_path.exists()) else c_en_path
        if not c_md_path.exists():
            continue
        c_md = c_md_path.read_text(encoding="utf-8")
        c_body, c_toc = render_markdown(c_md, page_is_guide=True, copy_label=ui["copy_btn"])
        locale_notice = (
            f'<blockquote class="callout"><p>{html.escape(sl_ui["locale_note"])}</p></blockquote>'
            if (lang not in ("en", "ko") and not c_loc_path.exists() and sl_ui.get("locale_note"))
            else ""
        )
        ref_cta = (
            f'<a href="../reference/{cmeta["category"]}.html">{html.escape(rui["nav_ref"])}: {html.escape(cmeta["category"])} &rarr;</a>'
            if cmeta.get("category")
            else "<span></span>"
        )
        c_prev = (
            f'<a href="{all_concepts[c_idx - 1]["slug"]}.html">&larr; {html.escape(all_concepts[c_idx - 1]["titles"].get(lang, all_concepts[c_idx - 1]["titles"]["en"]))}</a>'
            if c_idx > 0
            else f'<a href="../index.html">&larr; {html.escape(ui["nav_home"])}</a>'
        )
        c_html = render_shell(
            lang=lang,
            ui=ui,
            title=c_title,
            body_html=locale_notice + c_body + f'<nav class="pager">{c_prev}{ref_cta}</nav>',
            active_key=f"concept-{c_slug}",
            page_rel=f"concepts/{c_slug}.html",
            locale_base="../",
            root_base=root_base_guide,
            toc=c_toc,
            wide=False,
        )
        (out_dir / "concepts" / f"{c_slug}.html").write_text(c_html, encoding="utf-8")
        if c_slug in {ec["slug"] for ec in EXTRA_CONCEPTS_META}:
            locale_rag_chunks.extend(
                chunk_markdown_for_rag(
                    f"{lang}/concepts/{c_slug}" if lang != "en" else f"concepts/{c_slug}",
                    f"{url_prefix}/concepts/{c_slug}.html",
                    c_md,
                    ["concept", lang, c_slug],
                )
            )
        search_index.append(
            {
                "title": c_title,
                "section": sl_ui["concepts_sidebar"],
                "url": f"concepts/{c_slug}.html",
                "excerpt": cmeta["descs"].get(lang, cmeta["descs"]["en"])[:240],
            }
        )

    # Build PyTorch-Style Categorized API & Command Reference pages + Dedicated 1-Item Pages
    ref_master_body = docs_reference.build_reference_master_body(lang, sym_data)
    ref_master_html = render_shell(
        lang=lang,
        ui=ui,
        title=rui["master_title"],
        body_html=ref_master_body,
        active_key="ref-index",
        page_rel="reference/index.html",
        locale_base="../",
        root_base=root_base_guide,
        wide=True,
    )
    (out_dir / "reference" / "index.html").write_text(ref_master_html, encoding="utf-8")
    p_ui = docs_pods.POD_UI.get(lang, docs_pods.POD_UI["en"])
    pods_body, pods_script = docs_pods.build_pods_page(lang, pod_schemas, root_base_guide)
    pods_html = render_shell(
        lang=lang,
        ui=ui,
        title=p_ui["title"],
        body_html=pods_body,
        active_key="ref-ffi-pods",
        page_rel="reference/ffi-pods.html",
        locale_base="../",
        root_base=root_base_guide,
        wide=True,
        extra_scripts=pods_script,
    )
    (out_dir / "reference" / "ffi-pods.html").write_text(pods_html, encoding="utf-8")
    search_index.append(
        {
            "title": p_ui["title"],
            "section": rui["sidebar_ref"],
            "url": "reference/ffi-pods.html",
            "excerpt": p_ui["desc"][:240],
        }
    )
    search_index.append(
        {
            "title": rui["master_title"],
            "section": rui["sidebar_ref"],
            "url": "reference/index.html",
            "excerpt": rui["master_desc"][:240],
        }
    )

    for c_idx, cat in enumerate(docs_reference.CATEGORIES):
        c_slug = cat["slug"]
        c_title = cat["titles"].get(lang, cat["titles"]["en"])
        c_desc = cat["descs"].get(lang, cat["descs"]["en"])
        c_body, c_script = docs_reference.build_reference_category_body(
            lang=lang,
            cat=cat,
            sym_data=sym_data,
            root_base=root_base_guide,
            copy_label=ui["copy_btn"],
        )
        cat_specs = specs_by_cat.get(c_slug, [])
        if cat_specs:
            spec_index_html = docs_specs.build_category_spec_index_html(c_slug, cat_specs, lang)
            c_body = c_body.replace(
                f'<h2>{html.escape(rui["sec_commands"])}</h2>',
                spec_index_html + f'\n<h2>{html.escape(rui["sec_commands"])}</h2>',
                1,
            )
            spec_dir = out_dir / "reference" / c_slug
            spec_dir.mkdir(parents=True, exist_ok=True)
            for s_idx, sp in enumerate(cat_specs):
                prev_sp = cat_specs[s_idx - 1] if s_idx > 0 else None
                next_sp = cat_specs[s_idx + 1] if s_idx + 1 < len(cat_specs) else None
                sp_body = docs_specs.render_spec_detail_body(
                    spec=sp,
                    cat_meta=cat,
                    slug_to_cat=slug_to_cat,
                    lang=lang,
                    copy_label=ui["copy_btn"],
                    render_md_inline=lambda txt: render_inline(txt, page_is_guide=True),
                    render_mermaid=render_mermaid_to_svg,
                    prev_spec=prev_sp,
                    next_spec=next_sp,
                )
                sp_html = render_shell(
                    lang=lang,
                    ui=ui,
                    title=f"{sp['name']} — {c_title}",
                    body_html=sp_body,
                    active_key=f"ref-{c_slug}",
                    page_rel=f"reference/{c_slug}/{sp['slug']}.html",
                    locale_base="../../",
                    root_base=root_base_spec,
                    wide=True,
                )
                (spec_dir / f"{sp['slug']}.html").write_text(sp_html, encoding="utf-8")
                sp_desc = docs_specs._loc_text(sp.get("summary"), lang)
                search_index.append(
                    {
                        "title": f"{sp['name']} ({sp['kind']})",
                        "section": c_title,
                        "url": f"reference/{c_slug}/{sp['slug']}.html",
                        "excerpt": sp_desc[:240],
                    }
                )
        c_prev = (
            f'<a href="{docs_reference.CATEGORIES[c_idx - 1]["slug"]}.html">&larr; {html.escape(docs_reference.CATEGORIES[c_idx - 1]["titles"].get(lang, docs_reference.CATEGORIES[c_idx - 1]["titles"]["en"]))}</a>'
            if c_idx > 0
            else f'<a href="index.html">&larr; {html.escape(rui["master_title"])}</a>'
        )
        c_next = (
            f'<a href="{docs_reference.CATEGORIES[c_idx + 1]["slug"]}.html">{html.escape(docs_reference.CATEGORIES[c_idx + 1]["titles"].get(lang, docs_reference.CATEGORIES[c_idx + 1]["titles"]["en"]))} &rarr;</a>'
            if c_idx + 1 < len(docs_reference.CATEGORIES)
            else f'<a href="../api-explorer.html">{html.escape(ui["nav_api"])} &rarr;</a>'
        )
        c_html = render_shell(
            lang=lang,
            ui=ui,
            title=c_title,
            body_html=c_body + f'<nav class="pager">{c_prev}{c_next}</nav>',
            active_key=f"ref-{c_slug}",
            page_rel=f"reference/{c_slug}.html",
            locale_base="../",
            root_base=root_base_guide,
            wide=True,
            extra_scripts=c_script,
        )
        (out_dir / "reference" / f"{c_slug}.html").write_text(c_html, encoding="utf-8")
        search_index.append(
            {
                "title": f"{rui['nav_ref']}: {c_title}",
                "section": c_slug,
                "url": f"reference/{c_slug}.html",
                "excerpt": c_desc[:240],
            }
        )
        for block in docs_reference.API_CARDS.get(c_slug, []):
            for entry in block["entries"]:
                edesc = entry["ko"] if lang == "ko" else entry["en"]
                search_index.append(
                    {
                        "title": f"{entry['name']} ({c_title})",
                        "section": f"PyTorch: {entry['pytorch']}",
                        "url": f"reference/{c_slug}.html",
                        "excerpt": f"{entry['sig']} — {edesc}"[:240],
                    }
                )

    handbook_html = build_offline_handbook(lang, ui, catalog, handbook_sections)
    (out_dir / "SynOP-Handbook.html").write_text(handbook_html, encoding="utf-8")
    (out_dir / "search-index.json").write_text(json.dumps(search_index, ensure_ascii=False), encoding="utf-8")
    (out_dir / "index.html").write_text(build_index_page(lang, ui, catalog, root_base_top), encoding="utf-8")
    (out_dir / "api-explorer.html").write_text(build_api_explorer_page(lang, ui, catalog, sym_data, root_base_top), encoding="utf-8")
    (out_dir / "ai-docs.html").write_text(
        build_ai_docs_page(lang, ui, catalog, rag_chunk_count_global or len(locale_rag_chunks), root_base_top),
        encoding="utf-8",
    )
    (out_dir / "architecture.html").write_text(build_architecture_page(lang, ui, catalog, root_base_top), encoding="utf-8")

    return locale_rag_chunks, len(search_index), handbook_html


def build_all() -> dict[str, Any]:
    catalog = build_api_catalog()
    sym_data = docs_reference.extract_all_language_symbols(REPO_ROOT)
    specs_by_cat = docs_specs.load_all_specs(REPO_ROOT)
    pod_schemas = docs_pods.extract_pod_schemas(REPO_ROOT, catalog)
    valid_cats = {c["slug"] for c in docs_reference.CATEGORIES}
    spec_total = docs_specs.validate_specs(specs_by_cat, valid_cats)
    catalog["summary"]["multi_lang_commands_and_symbols"] = sym_data["total_symbols"]
    catalog["summary"]["symbols_by_language"] = sym_data["counts_by_lang"]
    catalog["summary"]["dedicated_spec_pages"] = spec_total
    catalog["summary"]["concept_primers"] = len(_all_concepts_meta())
    catalog["summary"]["pod_schemas_extracted"] = len(pod_schemas)

    if SITE_DIR.exists():
        shutil.rmtree(SITE_DIR)
    (SITE_DIR / "assets").mkdir(parents=True, exist_ok=True)
    DIST_DIR.mkdir(parents=True, exist_ok=True)

    (SITE_DIR / "assets" / "style.css").write_text(SITE_CSS, encoding="utf-8")
    (SITE_DIR / "assets" / "app.js").write_text(SITE_JS, encoding="utf-8")
    (SITE_DIR / ".nojekyll").write_text("", encoding="utf-8")
    logo_src = REPO_ROOT / "SynOP_logo.png"
    if logo_src.exists():
        shutil.copy2(logo_src, SITE_DIR / "assets" / "SynOP_logo.png")
    arch_png_dir = ARCH_DIR / "diagrams" / "01-architecture" / "rendered"
    if arch_png_dir.exists():
        dst_diag = SITE_DIR / "assets" / "diagrams"
        dst_diag.mkdir(parents=True, exist_ok=True)
        for png in sorted(arch_png_dir.glob("*.png")):
            shutil.copy2(png, dst_diag / png.name)

    # Build English first to obtain canonical RAG chunks & root handbook
    en_chunks, en_search_n, en_handbook = build_locale("en", catalog, sym_data, specs_by_cat, pod_schemas, 0)
    locale_stats: dict[str, dict[str, int]] = {"en": {"chunks": len(en_chunks), "search_entries": en_search_n}}

    for code, _, _ in LOCALES:
        if code == "en":
            continue
        loc_chunks, loc_search_n, _ = build_locale(code, catalog, sym_data, specs_by_cat, pod_schemas, len(en_chunks))
        locale_stats[code] = {"chunks": len(loc_chunks), "search_entries": loc_search_n}

    # Write AI-readable standard artifacts
    llms_txt = generate_llms_txt(catalog)
    llms_full_txt = generate_llms_full_txt(catalog)
    catalog_json = json.dumps(catalog, indent=2) + "\n"
    commands_json = json.dumps(sym_data["items"], ensure_ascii=False)
    pods_json = json.dumps(pod_schemas, ensure_ascii=False)
    rag_jsonl = "\n".join(json.dumps(ch, ensure_ascii=False) for ch in en_chunks) + "\n"

    (REPO_ROOT / "llms.txt").write_text(llms_txt, encoding="utf-8")
    (REPO_ROOT / "llms-full.txt").write_text(llms_full_txt, encoding="utf-8")
    (DIST_DIR / "synop-api-catalog.json").write_text(catalog_json, encoding="utf-8")
    (DIST_DIR / "synop-commands-index.json").write_text(commands_json, encoding="utf-8")
    (DIST_DIR / "synop-pods-schema.json").write_text(pods_json, encoding="utf-8")
    (DIST_DIR / "synop-rag-chunks.jsonl").write_text(rag_jsonl, encoding="utf-8")
    (DIST_DIR / "SynOP-Handbook.html").write_text(en_handbook, encoding="utf-8")

    (SITE_DIR / "llms.txt").write_text(llms_txt, encoding="utf-8")
    (SITE_DIR / "llms-full.txt").write_text(llms_full_txt, encoding="utf-8")
    (SITE_DIR / "synop-api-catalog.json").write_text(catalog_json, encoding="utf-8")
    (SITE_DIR / "synop-commands-index.json").write_text(commands_json, encoding="utf-8")
    (SITE_DIR / "synop-pods-schema.json").write_text(pods_json, encoding="utf-8")
    (SITE_DIR / "synop-rag-chunks.jsonl").write_text(rag_jsonl, encoding="utf-8")

    return {
        "summary": catalog["summary"],
        "locales": locale_stats,
        "site_files": len(list(SITE_DIR.rglob("*"))),
    }


def verify_built_site() -> None:
    json.loads((DIST_DIR / "synop-api-catalog.json").read_text(encoding="utf-8"))
    cmds = json.loads((DIST_DIR / "synop-commands-index.json").read_text(encoding="utf-8"))
    assert len(cmds) > 5000, f"Expected >5000 extracted multi-language symbols, got {len(cmds)}"
    for code, _, _ in LOCALES:
        idx_path = SITE_DIR / ("search-index.json" if code == "en" else f"{code}/search-index.json")
        json.loads(idx_path.read_text(encoding="utf-8"))
    for line in (DIST_DIR / "synop-rag-chunks.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            json.loads(line)

    broken: list[tuple[str, str]] = []
    svg_count = 0
    for html_file in sorted(SITE_DIR.rglob("*.html")):
        text = html_file.read_text(encoding="utf-8")
        # Validate every build-time compiled inline SVG is strict well-formed XML
        for sm in re.finditer(r"<svg\b.*?</svg>", text, re.S):
            ET.fromstring(sm.group(0))
            svg_count += 1
        assert '<pre class="mermaid">' not in text, f"unrendered raw mermaid block in {html_file}"
        assert '<pre class="mermaid-fallback">' not in text, f"mermaid fallback block in {html_file}"
        assert "<p>:::" not in text, f"unparsed directive marker in {html_file}"
        if html_file.name == "SynOP-Handbook.html":
            continue
        for m in re.finditer(r'(?:href|src)="([^"]+)"', text):
            href = m.group(1)
            if href.startswith(("http://", "https://", "mailto:", "#")) or "rustdoc/" in href or "${" in href:
                continue
            rel = href.split("#", 1)[0]
            if not rel:
                continue
            target = (html_file.parent / rel).resolve()
            if not target.exists():
                broken.append((str(html_file.relative_to(SITE_DIR)), href))
    if svg_count < 24:
        raise RuntimeError(f"Expected >= 24 compiled SVG diagrams across 6 locales, got {svg_count}")
    if broken:
        raise RuntimeError(f"Broken internal links in docs/site: {broken[:10]}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build SynOP 6-Language Developer Docs Site & AI Document Suite")
    parser.add_argument("--verify", action="store_true", help="Verify generated artifacts and links after build")
    args = parser.parse_args()

    stats = build_all()
    if args.verify:
        verify_built_site()
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
