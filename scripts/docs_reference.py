#!/usr/bin/env python3
"""PyTorch-style Multi-Language Command & API Reference extractor and page renderer for SynOP Docs.

Zero external dependencies (Python 3 stdlib only). Extracts real public symbols directly from:
  - CLI & Build / Packaging scripts
  - Rust workspace crates (`crates/synop-*/src/lib.rs`)
  - Python packages (`python/synop/**/*.py`)
  - TypeScript bindings (`ts/src/*.ts`)
  - C++20 headers (`cpp/include/synop/*.hpp`)
  - C99 FFI headers (`cpp/include/synop/synop_c*.h`)
  - C# / .NET / Unity (`csharp/src/SynOP/**/*.cs`)
  - Java 23 / KMP (`jvm/synop-java/src/main/java/rs/synop/**/*.java`)

Organizes everything into 9 PyTorch-style functional categories + 1 Master Directory so developers
can see exact commands, categories, PyTorch equivalents, and per-language symbol availability at a glance.
"""

from __future__ import annotations

import ast
import html
import re
from pathlib import Path
from typing import Any


# ============================================================================
# 1. Language Badges & 9 PyTorch-Style Functional Categories (6 UI Locales)
# ============================================================================

LANG_SPECS: list[tuple[str, str, str]] = [
    ("cli", "CLI", "badge-cli"),
    ("rust", "Rust", "badge-rust"),
    ("python", "Python", "badge-python"),
    ("ts", "TypeScript", "badge-ts"),
    ("cpp", "C++20", "badge-cpp"),
    ("c99", "C99 FFI", "badge-c99"),
    ("csharp", "C# / Unity", "badge-csharp"),
    ("java", "Java 23 / KMP", "badge-java"),
]

REF_UI: dict[str, dict[str, str]] = {
    "en": {
        "nav_ref": "API Reference",
        "sidebar_ref": "API & Command Reference",
        "master_title": "Command & API Reference Directory",
        "master_desc": "PyTorch-style categorized directory of every SynOP command, module, and public API across CLI, Rust, Python, TypeScript, C++20, C99, C# / Unity, and Java 23 / KMP.",
        "sec_imports": "Import / Include by Language",
        "sec_matrix": "Categorized Commands & Cross-Language Mapping",
        "sec_directory": "Live-Extracted Public Symbols by Language",
        "sec_cli_desc": "Exact build, test, codegen, and packaging commands grouped by workflow and target language.",
        "filter_placeholder": "Filter symbols, commands, or modules in this category...",
        "all_langs": "All Languages",
        "all_cats": "All Categories",
        "all_kinds": "All Kinds",
        "col_op": "Operation / Command",
        "col_pt": "PyTorch Equiv.",
        "col_what": "Purpose",
        "col_lang": "Language",
        "col_module": "Module / Header",
        "col_symbol": "Command / Symbol",
        "col_kind": "Kind",
        "col_cmd": "Command",
        "col_target": "Target",
        "showing": "Showing",
        "items": "items",
        "copy": "Copy",
        "master_mod_map": "Module & Namespace Map Across All 6 Languages",
        "master_cat_cards": "Browse by Functional Category (PyTorch-Style)",
        "explorer_title": "Interactive Command & API Matrix Explorer",
        "explorer_desc": "Filter every live-extracted SynOP command, class, function, C99 FFI symbol, POD, and rewrite rule by target language, functional category, and kind.",
    },
    "ko": {
        "nav_ref": "API 레퍼런스",
        "sidebar_ref": "API · 명령어 레퍼런스",
        "master_title": "명령어 및 API 레퍼런스 디렉터리",
        "master_desc": "PyTorch Docs처럼 기능별 카테고리와 언어(CLI · Rust · Python · TypeScript · C++20 · C99 · C#/Unity · Java 23/KMP)별로 SynOP의 모든 명령어와 공개 API를 한눈에 찾아볼 수 있습니다.",
        "sec_imports": "언어별 임포트 / 헤더 선언",
        "sec_matrix": "기능별 핵심 명령어 및 언어별 대응표",
        "sec_directory": "언어별 실제 공개 심볼 전체 목록 (소스 자동 추출)",
        "sec_cli_desc": "빌드, 테스트, 코드 생성, 게임/모바일 패키징에 실제로 입력하는 모든 터미널 명령어를 작업·언어별로 분류했습니다.",
        "filter_placeholder": "이 카테고리의 명령어·함수·클래스·모듈 검색...",
        "all_langs": "전체 언어",
        "all_cats": "전체 카테고리",
        "all_kinds": "전체 종류",
        "col_op": "명령 / 연산",
        "col_pt": "PyTorch 대응",
        "col_what": "역할",
        "col_lang": "사용 언어",
        "col_module": "모듈 / 헤더",
        "col_symbol": "명령어 / 심볼",
        "col_kind": "종류",
        "col_cmd": "실행 명령어",
        "col_target": "대상 언어/엔진",
        "showing": "표시 중",
        "items": "개",
        "copy": "복사",
        "master_mod_map": "6개 언어 모듈 · 네임스페이스 1:1 대응표",
        "master_cat_cards": "기능별 카테고리 탐색 (PyTorch Docs 스타일)",
        "explorer_title": "인터랙티브 명령어 · API 매트릭스 탐색기",
        "explorer_desc": "CLI 명령어부터 Rust·Python·TypeScript·C++20·C99·C#·Java 23의 모든 실제 공개 심볼을 언어·카테고리·종류별로 즉시 필터링합니다.",
    },
    "fr": {
        "nav_ref": "Référence API",
        "sidebar_ref": "Référence API & Commandes",
        "master_title": "Annuaire des Commandes & API",
        "master_desc": "Référence structurée façon PyTorch Docs classant chaque commande, module et symbole public par catégorie et par langage (CLI, Rust, Python, TypeScript, C++20, C99, C#, Java 23).",
        "sec_imports": "Import / Inclusion par langage",
        "sec_matrix": "Commandes clés et correspondance multi-langages",
        "sec_directory": "Symboles publics extraits par langage",
        "sec_cli_desc": "Toutes les commandes shell de build, test, génération ABI et packaging par cible.",
        "filter_placeholder": "Filtrer commandes, fonctions, classes ou modules...",
        "all_langs": "Tous les langages",
        "all_cats": "Toutes catégories",
        "all_kinds": "Tous types",
        "col_op": "Opération / Commande",
        "col_pt": "Équiv. PyTorch",
        "col_what": "Rôle",
        "col_lang": "Langage",
        "col_module": "Module / En-tête",
        "col_symbol": "Commande / Symbole",
        "col_kind": "Type",
        "col_cmd": "Commande",
        "col_target": "Cible",
        "showing": "Affichage",
        "items": "éléments",
        "copy": "Copier",
        "master_mod_map": "Correspondance des modules sur les 6 langages",
        "master_cat_cards": "Explorer par catégorie fonctionnelle",
        "explorer_title": "Explorateur interactif Commandes & API",
        "explorer_desc": "Filtrez chaque commande CLI, fonction, classe et symbole FFI par langage cible, catégorie et type.",
    },
    "de": {
        "nav_ref": "API-Referenz",
        "sidebar_ref": "API- & Befehlsreferenz",
        "master_title": "Befehls- & API-Verzeichnis",
        "master_desc": "Kategorisierte Referenz im PyTorch-Docs-Stil für alle SynOP-Befehle, Module und öffentlichen APIs nach Sprache (CLI, Rust, Python, TypeScript, C++20, C99, C#, Java 23).",
        "sec_imports": "Import / Header nach Sprache",
        "sec_matrix": "Kategorisierte Befehle & Sprach-Zuordnung",
        "sec_directory": "Live-extrahierte öffentliche Symbole nach Sprache",
        "sec_cli_desc": "Alle Build-, Test-, Codegen- und Packaging-Befehle nach Workflow und Zielsprache.",
        "filter_placeholder": "Befehle, Funktionen, Klassen oder Module filtern...",
        "all_langs": "Alle Sprachen",
        "all_cats": "Alle Kategorien",
        "all_kinds": "Alle Arten",
        "col_op": "Operation / Befehl",
        "col_pt": "PyTorch-Äquiv.",
        "col_what": "Zweck",
        "col_lang": "Sprache",
        "col_module": "Modul / Header",
        "col_symbol": "Befehl / Symbol",
        "col_kind": "Art",
        "col_cmd": "Befehl",
        "col_target": "Ziel",
        "showing": "Angezeigt",
        "items": "Einträge",
        "copy": "Kopieren",
        "master_mod_map": "Modul- & Namespace-Übersicht über alle 6 Sprachen",
        "master_cat_cards": "Nach Funktionskategorie durchsuchen",
        "explorer_title": "Interaktiver Befehls- & API-Explorer",
        "explorer_desc": "Filtern Sie alle CLI-Befehle, Klassen, Funktionen und FFI-Symbole direkt nach Sprache, Kategorie und Art.",
    },
    "es": {
        "nav_ref": "Referencia API",
        "sidebar_ref": "Referencia API y Comandos",
        "master_title": "Directorio de Comandos y API",
        "master_desc": "Referencia categorizada al estilo PyTorch Docs con cada comando, módulo y símbolo público clasificado por categoría y lenguaje (CLI, Rust, Python, TypeScript, C++20, C99, C#, Java 23).",
        "sec_imports": "Importación / Inclusión por lenguaje",
        "sec_matrix": "Comandos clave y mapa multi-lenguaje",
        "sec_directory": "Símbolos públicos extraídos por lenguaje",
        "sec_cli_desc": "Todos los comandos de compilación, pruebas, generación ABI y empaquetado por objetivo.",
        "filter_placeholder": "Filtrar comandos, funciones, clases o módulos...",
        "all_langs": "Todos los lenguajes",
        "all_cats": "Todas las categorías",
        "all_kinds": "Todos los tipos",
        "col_op": "Operación / Comando",
        "col_pt": "Equiv. PyTorch",
        "col_what": "Propósito",
        "col_lang": "Lenguaje",
        "col_module": "Módulo / Cabecera",
        "col_symbol": "Comando / Símbolo",
        "col_kind": "Tipo",
        "col_cmd": "Comando",
        "col_target": "Objetivo",
        "showing": "Mostrando",
        "items": "elementos",
        "copy": "Copiar",
        "master_mod_map": "Mapa de módulos y namespaces en los 6 lenguajes",
        "master_cat_cards": "Explorar por categoría funcional",
        "explorer_title": "Explorador interactivo de Comandos y API",
        "explorer_desc": "Filtra cada comando CLI, clase, función y símbolo FFI por lenguaje, categoría funcional y tipo.",
    },
    "zh": {
        "nav_ref": "API 参考",
        "sidebar_ref": "API 与命令参考",
        "master_title": "命令与 API 参考总览",
        "master_desc": "按 PyTorch Docs 风格对所有 SynOP 命令、模块与公开 API 按功能分类和宿主语言（CLI、Rust、Python、TypeScript、C++20、C99、C#/Unity、Java 23/KMP）清晰分组。",
        "sec_imports": "各语言导入 / 头文件声明",
        "sec_matrix": "分类核心命令与跨语言对照表",
        "sec_directory": "按语言自动提取的全部公开符号",
        "sec_cli_desc": "按工作流与目标语言整理的构建、测试、ABI 代码生成及打包命令。",
        "filter_placeholder": "筛选本分类中的命令、函数、类或模块...",
        "all_langs": "全部语言",
        "all_cats": "全部分类",
        "all_kinds": "全部类型",
        "col_op": "操作 / 命令",
        "col_pt": "PyTorch 对应",
        "col_what": "用途",
        "col_lang": "适用语言",
        "col_module": "模块 / 头文件",
        "col_symbol": "命令 / 符号",
        "col_kind": "类型",
        "col_cmd": "执行命令",
        "col_target": "目标语言/引擎",
        "showing": "显示",
        "items": "项",
        "copy": "复制",
        "master_mod_map": "6 种语言模块与命名空间 1:1 对照表",
        "master_cat_cards": "按功能模块分类浏览（PyTorch Docs 风格）",
        "explorer_title": "交互式命令与 API 矩阵浏览器",
        "explorer_desc": "按目标语言、功能分类与类型实时筛选所有 CLI 命令、类、函数与 C99 FFI 符号。",
    },
}


# Category definitions: slug, localized titles & short descriptions, source module mappings
CATEGORIES: list[dict[str, Any]] = [
    {
        "slug": "cli-commands",
        "titles": {
            "en": "CLI, Build & Packaging Commands",
            "ko": "CLI · 빌드 · 패키징 명령어",
            "fr": "Commandes CLI, Build & Packaging",
            "de": "CLI-, Build- & Packaging-Befehle",
            "es": "Comandos CLI, Build y Empaquetado",
            "zh": "CLI、构建与打包命令",
        },
        "descs": {
            "en": "Shell commands for cargo, synop-xtask, maturin/pytest, npm, CMake, dotnet, Gradle, UE5, Unity, Android & iOS.",
            "ko": "cargo, synop-xtask, maturin/pytest, npm, CMake, dotnet, Gradle, UE5·Unity·Android·iOS 패키징 전체 명령어.",
            "fr": "Commandes shell pour cargo, synop-xtask, maturin/pytest, npm, CMake, dotnet, Gradle et moteurs.",
            "de": "Shell-Befehle für cargo, synop-xtask, maturin/pytest, npm, CMake, dotnet, Gradle und Engines.",
            "es": "Comandos shell para cargo, synop-xtask, maturin/pytest, npm, CMake, dotnet, Gradle y motores.",
            "zh": "cargo、synop-xtask、maturin/pytest、npm、CMake、dotnet、Gradle 与引擎打包命令。",
        },
        "rust_crates": ["synop-xtask"],
        "py_mods": [],
        "ts_mods": [],
        "cpp_headers": [],
        "c99_headers": [],
        "cs_dirs": [],
        "java_pkgs": [],
        "imports": {
            "rs": "CUDA_VISIBLE_DEVICES= cargo test --workspace --exclude synop-node",
            "py": "CUDA_VISIBLE_DEVICES= .venv/bin/maturin develop --uv && .venv/bin/pytest -q tests/python/",
            "ts": "(cd ts && CUDA_VISIBLE_DEVICES= npm run build && npm test)",
            "cpp": "CUDA_VISIBLE_DEVICES= cmake -S cpp -B cpp/build && cmake --build cpp/build -j && ctest --test-dir cpp/build",
            "cs": "CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi && dotnet test csharp/SynOP.sln",
            "java": "CUDA_VISIBLE_DEVICES= gradle -p jvm :synop-java:test :synop-kmp:jvmTest",
        },
    },
    {
        "slug": "tensor-compute",
        "titles": {
            "en": "Tensors, Compute & Linalg (torch)",
            "ko": "텐서 · 연산 · 선형대수 (torch 대응)",
            "fr": "Tenseurs, Calcul & Algèbre (torch)",
            "de": "Tensoren, Compute & Linalg (torch)",
            "es": "Tensores, Cómputo y Álgebra (torch)",
            "zh": "张量、计算与线性代数 (对应 torch)",
        },
        "descs": {
            "en": "DenseTensor creation, elementwise math, reductions, FlashAttention/SDPA, RoPE, losses, linear algebra & sparse matrices.",
            "ko": "DenseTensor 생성, 요소별 연산, 축소/Softmax, FlashAttention/SDPA, RoPE, 손실 함수, 선형대수·희소 행렬.",
            "fr": "Création DenseTensor, maths, réductions, FlashAttention/SDPA, RoPE, pertes, algèbre linéaire et sparse.",
            "de": "DenseTensor-Erzeugung, Mathematik, Reduktionen, FlashAttention/SDPA, RoPE, Losses, Linalg & Sparse.",
            "es": "Creación DenseTensor, matemáticas, reducciones, FlashAttention/SDPA, RoPE, pérdidas, linalg y dispersas.",
            "zh": "DenseTensor 创建、逐元素运算、归约/Softmax、FlashAttention/SDPA、RoPE、损失函数、线性代数与稀疏矩阵。",
        },
        "rust_crates": ["synop-compute", "synop-tensor"],
        "py_mods": ["compute", "tensor"],
        "ts_mods": ["compute", "tensor", "tensor_core"],
        "cpp_headers": ["compute.hpp", "tensor.hpp", "linalg.hpp"],
        "c99_headers": ["synop_c_compute.h", "synop_c_tensor.h"],
        "cs_dirs": ["Compute", "Linalg"],
        "java_pkgs": ["compute", "tensor"],
        "imports": {
            "rs": "use synop_compute::{ComputeContext, DenseTensor, ops};\nuse synop_tensor::{CsrMatrix, einsum};",
            "py": "from synop import compute as sc, tensor as st",
            "ts": 'import { compute, tensor } from "@synop-rs/synop";',
            "cpp": '#include "synop/compute.hpp"\n#include "synop/tensor.hpp"\n#include "synop/linalg.hpp"',
            "cs": "using SynOP.Compute;\nusing SynOP.Linalg;",
            "java": "import rs.synop.compute.*;\nimport rs.synop.tensor.*;",
        },
    },
    {
        "slug": "safety-dtype-hal",
        "titles": {
            "en": "Safety, DType, HAL & OpSchema",
            "ko": "안전성 · DType · HAL · OpSchema",
            "fr": "Sûreté, DType, HAL & OpSchema",
            "de": "Sicherheit, DType, HAL & OpSchema",
            "es": "Seguridad, DType, HAL y OpSchema",
            "zh": "数值安全、DType、HAL 与 OpSchema",
        },
        "descs": {
            "en": "TypedTensor<S>, FiniteF32..LogProbF32, DeviceAddr/DeviceBacking, PanicFirewall, 33 DTypes, 26 QuantSchemes, PhiloxRng & hardware probes.",
            "ko": "TypedTensor<S>, FiniteF32~LogProbF32, DeviceAddr/DeviceBacking, PanicFirewall, 33 DType, 26 양자화, PhiloxRng, 하드웨어 프로브.",
            "fr": "TypedTensor<S>, scalaires de domaine, DeviceAddr, PanicFirewall, 33 DTypes, 26 schémas quant, PhiloxRng & HAL.",
            "de": "TypedTensor<S>, Domänen-Skalare, DeviceAddr, PanicFirewall, 33 DTypes, 26 QuantSchemes, PhiloxRng & HAL.",
            "es": "TypedTensor<S>, escalares de dominio, DeviceAddr, PanicFirewall, 33 DTypes, 26 QuantSchemes, PhiloxRng y HAL.",
            "zh": "TypedTensor<S>、域标量、DeviceAddr、PanicFirewall、33 种 DType、26 种量化、PhiloxRng 与硬件探测。",
        },
        "rust_crates": ["synop-dtype", "synop-hal", "synop-opschema"],
        "py_mods": ["dtype", "hal", "opschema"],
        "ts_mods": ["dtype", "hal", "opschema"],
        "cpp_headers": ["safety.hpp", "expected.hpp", "dtype.hpp", "hal.hpp", "opschema.hpp"],
        "c99_headers": ["synop_c.h", "synop_c_foundation.h", "synop_c_hal.h"],
        "cs_dirs": ["Safety", "Foundation", "Hal", "Core"],
        "java_pkgs": ["safety", "foundation", "hal"],
        "imports": {
            "rs": "use synop_dtype::{FiniteF32, PositiveF32, PhiloxRng, QuantScheme};\nuse synop_hal::{DeviceAddr, DeviceBacking};\nuse synop_compute::typed_tensor::TypedTensor;",
            "py": "from synop import dtype as sd, hal as sh, opschema as so",
            "ts": 'import { dtype, hal, opschema } from "@synop-rs/synop";',
            "cpp": '#include "synop/safety.hpp"\n#include "synop/dtype.hpp"\n#include "synop/hal.hpp"',
            "cs": "using SynOP.Safety;\nusing SynOP.Foundation;\nusing SynOP.Hal;",
            "java": "import rs.synop.safety.*;\nimport rs.synop.foundation.*;\nimport rs.synop.hal.*;",
        },
    },
    {
        "slug": "nn-domains",
        "titles": {
            "en": "NN Layers, Vision, Audio & 3D (torch.nn)",
            "ko": "신경망 레이어 · 비전 · 오디오 · 3D (torch.nn 대응)",
            "fr": "Couches NN, Vision, Audio & 3D (torch.nn)",
            "de": "NN-Layer, Vision, Audio & 3D (torch.nn)",
            "es": "Capas NN, Visión, Audio y 3D (torch.nn)",
            "zh": "神经网络层、视觉、音频与 3D (对应 torch.nn)",
        },
        "descs": {
            "en": "Linear, Embedding, RmsNorm, Transformer/MoE/SSM/DiT blocks, RoIAlign/NMS/ViT, STFT/Mel/Conformer, 3DGS & Instant-NGP.",
            "ko": "Linear, Embedding, RmsNorm, Transformer/MoE/SSM/DiT 블록, 비전(RoIAlign/NMS/ViT), 오디오(STFT/Mel/Conformer), 3DGS·NeRF.",
            "fr": "Linear, Embedding, RmsNorm, blocs LLM/MoE/SSM/DiT, Vision (RoIAlign/NMS), Audio (STFT/Mel), 3DGS & NeRF.",
            "de": "Linear, Embedding, RmsNorm, LLM/MoE/SSM/DiT-Blöcke, Vision (RoIAlign/NMS), Audio (STFT/Mel), 3DGS & NeRF.",
            "es": "Linear, Embedding, RmsNorm, bloques LLM/MoE/SSM/DiT, Visión (RoIAlign/NMS), Audio (STFT/Mel), 3DGS y NeRF.",
            "zh": "Linear、Embedding、RmsNorm、LLM/MoE/SSM/DiT 模块、视觉（RoIAlign/NMS）、音频（STFT/Mel）、3DGS 与 NeRF。",
        },
        "rust_crates": ["synop-nn", "synop-vision", "synop-audio", "synop-3d"],
        "py_mods": ["nn", "vision", "audio", "three_d"],
        "ts_mods": ["nn", "vision", "audio", "three_d"],
        "cpp_headers": ["nn.hpp", "vision.hpp", "audio.hpp", "three_d.hpp"],
        "c99_headers": ["synop_c_nn.h", "synop_c_vision.h", "synop_c_audio.h", "synop_c_three_d.h"],
        "cs_dirs": ["Nn", "Domains"],
        "java_pkgs": ["nn", "vision", "audio", "threed"],
        "imports": {
            "rs": "use synop_nn::{Linear, RmsNorm, Embedding, LlamaForCausalLM};\nuse synop_vision::nms_2d;\nuse synop_audio::stft_ex;\nuse synop_3d::GaussianSplat3dScene;",
            "py": "from synop import nn as snn, vision as sv, audio as sa, three_d as s3d",
            "ts": 'import { nn, vision, audio, threeD } from "@synop-rs/synop";',
            "cpp": '#include "synop/nn.hpp"\n#include "synop/vision.hpp"\n#include "synop/audio.hpp"\n#include "synop/three_d.hpp"',
            "cs": "using SynOP.Nn;\nusing SynOP.Domains;",
            "java": "import rs.synop.nn.*;\nimport rs.synop.vision.*;\nimport rs.synop.audio.*;\nimport rs.synop.threed.*;",
        },
    },
    {
        "slug": "autograd-graph-dist-io",
        "titles": {
            "en": "Autograd, Optimizers, Graph, Dist & I/O",
            "ko": "오토그래드 · 옵티마이저 · 그래프 · 분산 · I/O",
            "fr": "Autograd, Optimiseurs, Graphe, Dist & I/O",
            "de": "Autograd, Optimizer, Graph, Dist & I/O",
            "es": "Autograd, Optimizadores, Grafo, Dist e I/O",
            "zh": "自动微分、优化器、静态图、分布式与 I/O",
        },
        "descs": {
            "en": "Tape/VJP, VerifiedGrads<'a>, 12 fused optimizers, GradScaler, SSA IrGraph, DeviceMesh/DTensor/FSDP, Safetensors & GGUF.",
            "ko": "Tape/VJP, VerifiedGrads<'a>, 12종 융합 옵티마이저, GradScaler, 정적 SSA IrGraph, DeviceMesh/DTensor/FSDP, Safetensors·GGUF.",
            "fr": "Tape/VJP, VerifiedGrads<'a>, 12 optimiseurs, GradScaler, IrGraph SSA, DeviceMesh/FSDP, Safetensors & GGUF.",
            "de": "Tape/VJP, VerifiedGrads<'a>, 12 Optimizer, GradScaler, SSA IrGraph, DeviceMesh/FSDP, Safetensors & GGUF.",
            "es": "Tape/VJP, VerifiedGrads<'a>, 12 optimizadores, GradScaler, IrGraph SSA, DeviceMesh/FSDP, Safetensors y GGUF.",
            "zh": "Tape/VJP、VerifiedGrads<'a>、12 种融合优化器、GradScaler、SSA IrGraph、DeviceMesh/FSDP、Safetensors 与 GGUF。",
        },
        "rust_crates": ["synop-autograd", "synop-graph", "synop-dist", "synop-io"],
        "py_mods": ["autograd", "graph", "dist", "io"],
        "ts_mods": ["autograd", "graph", "dist", "io"],
        "cpp_headers": ["autograd.hpp", "graph.hpp", "dist.hpp", "io.hpp"],
        "c99_headers": ["synop_c_autograd.h", "synop_c_graph.h", "synop_c_dist.h", "synop_c_io.h"],
        "cs_dirs": ["Autograd", "Graph", "Dist", "Io"],
        "java_pkgs": ["autograd", "graph", "dist", "io"],
        "imports": {
            "rs": "use synop_autograd::{Tape, AdamW, VerifiedGrads, GradScaler};\nuse synop_graph::IrGraph;\nuse synop_dist::DeviceMesh;\nuse synop_io::safetensors;",
            "py": "from synop import autograd as sag, graph as sg, dist as sdist, io as sio",
            "ts": 'import { autograd, graph, dist, io } from "@synop-rs/synop";',
            "cpp": '#include "synop/autograd.hpp"\n#include "synop/graph.hpp"\n#include "synop/dist.hpp"\n#include "synop/io.hpp"',
            "cs": "using SynOP.Autograd;\nusing SynOP.Graph;\nusing SynOP.Dist;\nusing SynOP.Io;",
            "java": "import rs.synop.autograd.*;\nimport rs.synop.graph.*;\nimport rs.synop.dist.*;\nimport rs.synop.io.*;",
        },
    },
    {
        "slug": "model-serve",
        "titles": {
            "en": "Models & High-Throughput Serving",
            "ko": "모델 관리 및 저지연 추론 서빙",
            "fr": "Modèles & Serving Haute Performance",
            "de": "Modelle & Hochdurchsatz-Serving",
            "es": "Modelos y Serving de Alto Rendimiento",
            "zh": "模型拓扑与高吞吐推理服务",
        },
        "descs": {
            "en": "WeightBank, CoW StateBank, PrecisionMap, AdapterBank, ServingEngine, PagedKvPool, RadixPrefixCache & Speculative Decoding.",
            "ko": "WeightBank, CoW StateBank, PrecisionMap, AdapterBank, ServingEngine, PagedKvPool, RadixPrefixCache, 투기적 디코딩.",
            "fr": "WeightBank, StateBank CoW, PrecisionMap, AdapterBank, ServingEngine, PagedKvPool, RadixPrefixCache & décodage spéculatif.",
            "de": "WeightBank, CoW StateBank, PrecisionMap, AdapterBank, ServingEngine, PagedKvPool, RadixPrefixCache & Speculative Decoding.",
            "es": "WeightBank, StateBank CoW, PrecisionMap, AdapterBank, ServingEngine, PagedKvPool, RadixPrefixCache y decodificación especulativa.",
            "zh": "WeightBank、CoW StateBank、PrecisionMap、AdapterBank、ServingEngine、PagedKvPool、RadixPrefixCache 与投机解码。",
        },
        "rust_crates": ["synop-model", "synop-serve"],
        "py_mods": ["model", "serve"],
        "ts_mods": ["model", "serve"],
        "cpp_headers": ["model.hpp", "serve.hpp"],
        "c99_headers": ["synop_c_model.h", "synop_c_serve.h"],
        "cs_dirs": ["Model", "Serve"],
        "java_pkgs": ["model", "serve"],
        "imports": {
            "rs": "use synop_model::{WeightBank, StateBank, AdapterBank, PrecisionMap};\nuse synop_serve::{ServingEngine, PagedKvPool, SamplingParams};",
            "py": "from synop import model as sm, serve as ss",
            "ts": 'import { model, serve } from "@synop-rs/synop";',
            "cpp": '#include "synop/model.hpp"\n#include "synop/serve.hpp"',
            "cs": "using SynOP.Model;\nusing SynOP.Serve;",
            "java": "import rs.synop.model.*;\nimport rs.synop.serve.*;",
        },
    },
    {
        "slug": "rl-framework",
        "titles": {
            "en": "Universal RL Trainers (20) & Framework",
            "ko": "범용 강화학습(20종) · 학습 프레임워크",
            "fr": "Entraîneurs RL Universels (20) & Framework",
            "de": "Universelle RL-Trainer (20) & Framework",
            "es": "Entrenadores RL Universales (20) y Framework",
            "zh": "通用强化学习训练器 (20 种) 与训练框架",
        },
        "descs": {
            "en": "GRPO, Dr.GRPO, RLOO, PPO, DPO, SimPO, OPD, Diffusion/Video/Audio/VLA RL, SAC/TD3/DreamerV3, replay buffers & callbacks.",
            "ko": "GRPO, Dr.GRPO, RLOO, PPO, DPO, SimPO, OPD, 디퓨전·비디오·오디오·VLA RL, SAC/TD3/DreamerV3, 리플레이 버퍼·콜백.",
            "fr": "GRPO, Dr.GRPO, RLOO, PPO, DPO, SimPO, OPD, RL diffusion/contrôle, tampons de relecture & callbacks.",
            "de": "GRPO, Dr.GRPO, RLOO, PPO, DPO, SimPO, OPD, Diffusion/Control-RL, Replay-Buffer & Callbacks.",
            "es": "GRPO, Dr.GRPO, RLOO, PPO, DPO, SimPO, OPD, RL difusión/control, buffers de repetición y callbacks.",
            "zh": "GRPO、Dr.GRPO、RLOO、PPO、DPO、SimPO、OPD、扩散/控制 RL、经验回放与回调。",
        },
        "rust_crates": ["synop-framework"],
        "py_mods": ["framework", "rl"],
        "ts_mods": ["framework", "rl", "rl_trainers"],
        "cpp_headers": ["framework.hpp", "rl.hpp", "rl_trainers.hpp"],
        "c99_headers": ["synop_c_framework.h", "synop_c_rl.h", "synop_c_rl_trainers.h"],
        "cs_dirs": ["Framework", "Rl"],
        "java_pkgs": ["framework", "rl", "rltrainers"],
        "imports": {
            "rs": "use synop_framework::rl::{GrpoTrainer, DpoTrainer, OpdTrainer, PpoTrainer};\nuse synop_framework::TrainConfig;",
            "py": "from synop import rl as srl, framework as sfw",
            "ts": 'import { rl, rlTrainers, framework } from "@synop-rs/synop";',
            "cpp": '#include "synop/rl.hpp"\n#include "synop/rl_trainers.hpp"\n#include "synop/framework.hpp"',
            "cs": "using SynOP.Rl;\nusing SynOP.Framework;",
            "java": "import rs.synop.rl.*;\nimport rs.synop.rltrainers.*;\nimport rs.synop.framework.*;",
        },
    },
    {
        "slug": "diagnostics-inspect",
        "titles": {
            "en": "Deep Diagnostics & JacobianLens",
            "ko": "딥 진단 · JacobianLens · 그래디언트 검사",
            "fr": "Diagnostics Profonds & JacobianLens",
            "de": "Tiefe Diagnose & JacobianLens",
            "es": "Diagnóstico Profundo y JacobianLens",
            "zh": "深度诊断与 JacobianLens",
        },
        "descs": {
            "en": "ActiveSessionRegistry, NormChecker, GradientChecker (Central + Richardson 4th), JacobianLens, Linear CKA & Quant SQNR.",
            "ko": "ActiveSessionRegistry, NormChecker, GradientChecker(중심 + Richardson 4차), JacobianLens, Linear CKA, 양자화 SQNR.",
            "fr": "ActiveSessionRegistry, NormChecker, GradientChecker (Central + Richardson 4e), JacobianLens, CKA & SQNR.",
            "de": "ActiveSessionRegistry, NormChecker, GradientChecker (Zentral + Richardson 4.), JacobianLens, CKA & SQNR.",
            "es": "ActiveSessionRegistry, NormChecker, GradientChecker (Central + Richardson 4.º), JacobianLens, CKA y SQNR.",
            "zh": "ActiveSessionRegistry、NormChecker、GradientChecker（中心+Richardson 4 阶）、JacobianLens、CKA 与量化 SQNR。",
        },
        "rust_crates": ["synop-inspect"],
        "py_mods": ["inspect"],
        "ts_mods": ["inspect", "diagnostics"],
        "cpp_headers": ["inspect.hpp", "diagnostics.hpp"],
        "c99_headers": ["synop_c_inspect.h", "synop_c_diagnostics.h"],
        "cs_dirs": ["Inspect"],
        "java_pkgs": ["inspect"],
        "imports": {
            "rs": "use synop_inspect::{ActiveSessionRegistry, DiagnosticsSuite, GradientChecker, JacobianLens, NormChecker};",
            "py": "from synop import inspect as si",
            "ts": 'import { inspect, diagnostics } from "@synop-rs/synop";',
            "cpp": '#include "synop/inspect.hpp"\n#include "synop/diagnostics.hpp"',
            "cs": "using SynOP.Inspect;",
            "java": "import rs.synop.inspect.*;",
        },
    },
    {
        "slug": "translate-hub",
        "titles": {
            "en": "Central Hub Transpiler (synop-translate)",
            "ko": "중앙 허브 트랜스파일러 (synop-translate)",
            "fr": "Transpileur Hub Central (synop-translate)",
            "de": "Central-Hub-Transpiler (synop-translate)",
            "es": "Transpilador Hub Central (synop-translate)",
            "zh": "中心枢纽转译器 (synop-translate)",
        },
        "descs": {
            "en": "PyTorch / HuggingFace / JAX / SynOP bidirectional transpilation, DialectVerifier, WeightTranslator, HubOracle & 58-Op AST Rewriter.",
            "ko": "PyTorch·HuggingFace·JAX·SynOP 양방향 코드 변환, DialectVerifier, WeightTranslator, HubOracle, 58종 AST 정밀 재작성기.",
            "fr": "Transpilation bidirectionnelle PyTorch/HF/JAX/SynOP, DialectVerifier, WeightTranslator, HubOracle & 58 ops AST.",
            "de": "Bidirektionale Transpilation PyTorch/HF/JAX/SynOP, DialectVerifier, WeightTranslator, HubOracle & 58 AST-Ops.",
            "es": "Transpilación bidireccional PyTorch/HF/JAX/SynOP, DialectVerifier, WeightTranslator, HubOracle y 58 ops AST.",
            "zh": "PyTorch/HF/JAX/SynOP 双向转译、DialectVerifier、WeightTranslator、HubOracle 与 58 种 AST 重写算子。",
        },
        "rust_crates": ["synop-translate"],
        "py_mods": ["translate"],
        "ts_mods": ["translate"],
        "cpp_headers": ["translate.hpp"],
        "c99_headers": ["synop_c_translate.h"],
        "cs_dirs": ["Translate"],
        "java_pkgs": ["translate"],
        "imports": {
            "rs": "use synop_translate::{SynopTranslationHub, FrameworkDialect, ingest_hf_config_json, RewriteRegistry};",
            "py": "from synop import translate as st",
            "ts": 'import { SynopTranslateHub, translate } from "@synop-rs/synop";',
            "cpp": '#include "synop/translate.hpp"',
            "cs": "using SynOP.Translate;",
            "java": "import rs.synop.translate.SynopTranslate;",
        },
    },
]


# ============================================================================
# 2. Curated PyTorch-Style Command & Cross-Language Mapping Tables
# ============================================================================

CLI_COMMAND_GROUPS: list[dict[str, Any]] = [
    {
        "group": "Core Rust Workspace & Safety Gates",
        "rows": [
            ("Rust", "CUDA_VISIBLE_DEVICES= cargo test -p synop-compute --lib typed_tensor", "Verify zero-byte TypedTensor<S> compile-time state machine"),
            ("Rust", "CUDA_VISIBLE_DEVICES= cargo test -p synop-inspect", "Run JacobianLens, GradientChecker (Richardson 4th), and NormChecker tests"),
            ("Rust", 'CUDA_VISIBLE_DEVICES= RUSTFLAGS="-D warnings" cargo test -p synop-translate', "Run Central Hub IR, DialectVerifier, WeightTranslator & RewriteRegistry tests"),
            ("Rust", "CUDA_VISIBLE_DEVICES= cargo test -p synop-ffi", "Verify C99 ABI Firewall, 1032B dlclose-safe ErrorSlot & 179 POD sizes"),
            ("Rust", "CUDA_VISIBLE_DEVICES= cargo clippy --workspace --exclude synop-node -- -D warnings", "Enforce clippy.toml ban on partial_cmp & zero warnings"),
        ],
    },
    {
        "group": "SSOT 6-Language ABI Codegen (synop-xtask)",
        "rows": [
            ("All 6 Langs", "CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen", "Regenerate generated/{include,python,ts,csharp,java,kotlin} from synop-opschema"),
            ("All 6 Langs", "CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check", "CI drift gate: fails if any generated header/binding diverges from SSOT"),
        ],
    },
    {
        "group": "Python (PyO3 + uv + maturin)",
        "rows": [
            ("Python", "uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python maturin pytest", "Create zero-dependency Python 3.11 virtual environment"),
            ("Python", "CUDA_VISIBLE_DEVICES= .venv/bin/maturin develop --uv", "Compile Rust PyO3 extension synop._core into .venv"),
            ("Python", "CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/", "Run full zero-dependency Python test suite"),
            ("Python + Torch", "CUDA_VISIBLE_DEVICES= PYTHONPATH=python /path/to/torch-env/bin/python -m pytest -v tests/python/test_translate.py", "Run live PyTorch + HuggingFace numerical equivalence tests"),
        ],
    },
    {
        "group": "TypeScript / Node.js (Node-API v9)",
        "rows": [
            ("TypeScript", "(cd ts && npm install)", "Install TypeScript toolchain (Node.js >= 20.0)"),
            ("TypeScript", "CUDA_VISIBLE_DEVICES= cargo build -p synop-node && node ts/scripts/stage-native.mjs", "Build synop_node.node and sync _opschema_generated.ts"),
            ("TypeScript", "(cd ts && CUDA_VISIBLE_DEVICES= npm run build && npm test)", "Compile strict tsc + run native node:test suite"),
        ],
    },
    {
        "group": "C99 & C++20 (-fno-exceptions -fno-rtti)",
        "rows": [
            ("C99 / C++20", "CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi", "Build libsynop_ffi.{so,dylib,dll} C99 shared library"),
            ("C99 / C++20", "CUDA_VISIBLE_DEVICES= cmake -S cpp -B cpp/build && cmake --build cpp/build -j", "Configure & compile C99 -pedantic + C++20 -fno-exceptions -fno-rtti tests"),
            ("C99 / C++20", "CUDA_VISIBLE_DEVICES= ctest --test-dir cpp/build --output-on-failure -V", "Run C99, C++20, and UE5 macro-pollution verification suite"),
        ],
    },
    {
        "group": "C# / .NET / Unity UPM & Unreal Engine 5",
        "rows": [
            ("C# / .NET", "CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln", "Run netstandard2.1 + net8.0 + Unsafe.SizeOf POD verification tests"),
            ("Unity UPM", "CUDA_VISIBLE_DEVICES= ./scripts/pack_unity_upm.sh", "Validate .asmdef & package unity/Packages/com.synop.runtime/"),
            ("Unreal Engine 5", "CUDA_VISIBLE_DEVICES= ./scripts/pack_unreal_plugin.sh", "Build release libsynop_ffi & package unreal/Plugins/SynOP/ (UE 5.3+)"),
        ],
    },
    {
        "group": "Java 23 (Panama FFM), Kotlin Multiplatform, Android & iOS",
        "rows": [
            ("Java 23 / KMP", "CUDA_VISIBLE_DEVICES= gradle -p jvm :synop-java:test :synop-kmp:jvmTest", "Run JDK 23 Panama FFM & KMP JVM parity tests"),
            ("Android AAR", "CUDA_VISIBLE_DEVICES= ./scripts/pack_android_aar.sh", "Cross-compile Android jniLibs (.so) via cargo-ndk & assemble AAR"),
            ("iOS XCFramework", "./scripts/pack_ios_xcframework.sh", "Build arm64 device + simulator static libs & bundle SynOPFFI.xcframework"),
        ],
    },
    {
        "group": "Developer & AI Documentation Build",
        "rows": [
            ("Docs", "CUDA_VISIBLE_DEVICES= python3 scripts/build_docs.py --verify", "Rebuild 6-language site, 96+ SVGs, API catalogs, llms.txt & verify links"),
        ],
    },
]


# Curated PyTorch-style mapping per category:
# Each subsection: {"sub": str, "rows": [(op_name, pytorch_equiv, rust, python, ts, cpp, csharp, java, purpose)]}
CURATED_MATRICES: dict[str, list[dict[str, Any]]] = {
    "tensor-compute": [
        {
            "sub": "1. Tensor Creation, Shape & Selection",
            "rows": [
                ("Allocate / From Slice", "torch.tensor(data)", "DenseTensor::from_slice_f32", "sc.DenseTensor / st.Tensor", "compute.DenseTensor", "synop::DenseTensor::from_f32", "DenseTensor.FromF32", "DenseTensor.fromF32", "Create native Rust-backed tensor"),
                ("Concatenate / Stack", "torch.cat / torch.stack", "ops::cat_dim / stack_dim", "sc.cat_dim / sc.stack_dim", "compute.catDim / stackDim", "synop::compute::cat_dim", "ComputeOps.CatDim", "ComputeOps.catDim", "Join tensors along normalized dim (supports dim=-1)"),
                ("Slice / Permute", "x[..., a:b] / x.permute", "ops::slice_dim / permute_nd", "sc.slice_dim / sc.permute_nd", "compute.sliceDim / permuteNd", "synop::compute::permute_nd", "ComputeOps.PermuteNd", "ComputeOps.permuteNd", "Strided view slicing & N-D transpose"),
                ("Conditional Select / Mask", "torch.where / torch.tril", "ops::where_select / tril_triu", "sc.where_select / sc.tril_triu", "compute.whereSelect / trilTriu", "synop::compute::where_select", "ComputeOps.WhereSelect", "ComputeOps.whereSelect", "Elementwise select and triangular masks"),
            ],
        },
        {
            "sub": "2. Elementwise Math, Activations & Normalization",
            "rows": [
                ("Binary Arithmetic", "torch.add / sub / mul", "ops::add / sub / mul", "sc.add / sc.sub / sc.mul", "compute.add / sub / mul", "synop::compute::add", "ComputeOps.Add", "ComputeOps.add", "Broadcasted fused elementwise arithmetic"),
                ("Activations", "F.silu / F.gelu / F.relu", "ops::activation / swiglu / geglu", "sc.activation / sc.swiglu / sc.geglu", "compute.activation / swiglu", "synop::compute::swiglu", "ComputeOps.Swiglu", "ComputeOps.swiglu", "Fused SiLU, GELU (tanh), ReLU, SwiGLU, GeGLU"),
                ("Normalization", "F.rms_norm / F.layer_norm", "ops::rmsnorm / layernorm / groupnorm", "sc.rmsnorm / sc.layernorm / sc.groupnorm", "compute.rmsnorm / layernorm", "synop::compute::rmsnorm", "ComputeOps.RmsNorm", "ComputeOps.rmsNorm", "Fused RMSNorm, LayerNorm, GroupNorm, BatchNorm2d"),
                ("Softmax / LogSoftmax", "F.softmax / F.log_softmax", "ops::softmax / log_softmax", "sc.softmax / sc.log_softmax", "compute.softmax / logSoftmax", "synop::compute::softmax", "ComputeOps.Softmax", "ComputeOps.softmax", "Numerically stable max-shifted softmax"),
            ],
        },
        {
            "sub": "3. MatMul, Attention, Reductions & Linear Algebra",
            "rows": [
                ("Matrix Multiplication", "torch.matmul / @", "ops::matmul / quant_matmul", "sc.matmul / sc.quant_matmul", "compute.matmul / quantMatmul", "synop::compute::matmul", "ComputeOps.Matmul", "ComputeOps.matmul", "AVX2+FMA BLIS / cuBLASLt / quantized GEMM"),
                ("Attention & RoPE", "F.scaled_dot_product_attention", "ops::sdpa / rope", "sc.sdpa / sc.rope", "compute.sdpa / rope", "synop::compute::sdpa", "ComputeOps.Sdpa", "ComputeOps.sdpa", "FlashAttention-style SDPA & rotary embeddings"),
                ("Reductions & Top-K", "torch.sum / mean / topk", "ops::sum_dim / mean_dim / topk_dim", "sc.sum_dim / sc.mean_dim / sc.topk_dim", "compute.sumDim / topkDim", "synop::compute::topk_dim", "ComputeOps.TopkDim", "ComputeOps.topkDim", "NaN-safe total-ordered reductions & top-k"),
                ("Linalg & Sparse", "torch.linalg.svd / einsum", "synop_tensor::{einsum, CsrMatrix}", "st.einsum / st.CsrMatrix", "tensor.einsum / CsrMatrix", "synop::linalg::svd", "LinalgOps.Svd", "LinalgOps.svd", "LU/QR/SVD/Eigh, Einsum, CSR/COO/CSC/BSR sparse"),
            ],
        },
    ],
    "safety-dtype-hal": [
        {
            "sub": "1. Compile-Time Safety & Domain Scalars",
            "rows": [
                ("Finite / Domain Scalars", "Raw float (unchecked)", "FiniteF32 / PositiveF32 / LogProbF32", "sd.FiniteF32 / PositiveF32", "dtype.finiteF32", "synop::FiniteF32 / PositiveF32", "FiniteF32 / PositiveF32", "FiniteF32 / PositiveF32", "Reject NaN, Inf, <=0, or log_p>0 at construction"),
                ("Non-Null Device Backing", "void* / data_ptr()", "DeviceAddr / DeviceBacking::from_raw", "sh.DeviceInfo", "hal.DeviceInfo", "synop::DeviceAddr", "DeviceAddr", "DeviceAddr", "Physically eliminates 0x0 non-empty buffers"),
                ("Typestate Tensor Gates", "torch.isfinite(x).all()", "TypedTensor<Unverified|MaskSafe|Finite>", "sc.TypedTensor", "compute.TypedTensor", "synop::TypedTensor<Tag>", "TypedTensor", "TypedTensor", "Zero-byte compile-time NaN/-Inf propagation guard"),
                ("Keyed Philox PRNG", "torch.Generator", "PhiloxRng::from_seed / split", "sd.PhiloxRng / sc.Generator", "dtype.PhiloxRng", "synop::PhiloxRng", "PhiloxRng", "PhiloxRng", "Stateless counter-based cross-device determinism"),
            ],
        },
        {
            "sub": "2. DTypes, Quantization & Hardware Probes",
            "rows": [
                ("DType & 26 Quant Schemes", "torch.float8_e4m3fn", "ScalarDType / QuantScheme", "sd.DType / sd.QuantScheme", "dtype.allDTypeNames", "synop::DType / QuantScheme", "ScalarDType / QuantScheme", "ScalarDType / QuantScheme", "33 dtypes, 9 FP8 formats, 26 GGUF/NF4/MXFP4 codecs"),
                ("Hardware ISA & GPU Probes", "torch.cuda.get_device_capability", "probe_cpu_isa / GpuArchProfile", "sh.probe_cpu_isa / GpuArchProfile", "hal.probeCpuIsa / gpuProfileFromSm", "synop::hal::probe_cpu_isa", "HalRuntime.ProbeCpuIsa", "HalRuntime.probeCpuIsa", "Runtime AVX2/AMX/NEON & SM/ROCm/Metal/TPU detection"),
                ("FFI Last Error Query", "N/A (Python exception)", "synop_ffi::last_error_code", "Automatic Python Exception", "Automatic JS Error", "synop::last_error_code()", "SynopSafety.LastErrorCode()", "SynopRuntime.lastErrorCode()", "Query 1032B dlclose-safe thread-local ErrorSlot"),
            ],
        },
    ],
    "nn-domains": [
        {
            "sub": "1. Core Neural Network & LLM Modules",
            "rows": [
                ("Linear & Embedding", "nn.Linear / nn.Embedding", "synop_nn::{Linear, Embedding}", "snn.Linear / snn.Embedding", "nn.Linear / nn.Embedding", "synop::nn::Linear / Embedding", "Linear / Embedding", "Linear / Embedding", "Deterministic Philox-initialized projections"),
                ("Normalization Layers", "nn.RMSNorm / nn.LayerNorm", "synop_nn::{RmsNorm, LayerNorm, GroupNorm}", "snn.RmsNorm / snn.LayerNorm", "nn.RmsNorm / nn.LayerNorm", "synop::nn::RmsNorm", "RmsNorm / LayerNorm", "RmsNorm / LayerNorm", "Fused normalization layers with PositiveF32 eps"),
                ("LLM / MoE / SSM / DiT", "transformers.LlamaForCausalLM", "LlamaForCausalLM / MoeBlock / MambaBlock", "snn.LlamaForCausalLM / MoeBlock", "nn.LlamaForCausalLM / MoeBlock", "synop::nn::LlamaForCausalLM", "LlamaForCausalLM", "LlamaForCausalLM", "Full decoder, MoE routing, Mamba SSM & DiT blocks"),
            ],
        },
        {
            "sub": "2. Vision, Audio DSP & 3D Neural Rendering",
            "rows": [
                ("Vision Detection & Ops", "torchvision.ops.roi_align / nms", "synop_vision::{roi_align_2d, nms_2d}", "sv.roi_align_2d / sv.nms_2d", "vision.roiAlign2d / nms2d", "synop::vision::nms_2d", "VisionOps.Nms2d", "VisionOps.nms2d", "RoIAlign, GridSample, NMS, GIoU, Swin windows"),
                ("Audio DSP & Speech", "torchaudio.transforms.MelSpectrogram", "synop_audio::{stft_ex, mfcc, Conformer}", "sa.stft / sa.log_mel_spectrogram", "audio.stft / logMelSpectrogram", "synop::audio::stft", "AudioOps.Stft", "AudioOps.stft", "STFT/iSTFT, Mel, MFCC, Griffin-Lim, Conformer, RVQ"),
                ("3DGS / NeRF / PointNet++", "gsplat / tiny-cuda-nn", "synop_3d::{GaussianSplat3dScene, HashGrid}", "s3d.GaussianSplat3dScene / InstantNgpNerfModel", "threeD.gaussian3dProjectSplats", "synop::three_d::project_splats", "ThreeDOps.ProjectSplats", "ThreeDOps.projectSplats", "EWA 3D Gaussian Splatting, HashGrid NeRF, PointNet++"),
            ],
        },
    ],
    "autograd-graph-dist-io": [
        {
            "sub": "1. Reverse-Mode Autograd & 12 Fused Optimizers",
            "rows": [
                ("Tape & TrackedTensor", "loss.backward()", "Tape::new / TrackedTensor::backward", "sag.Tape / sag.TrackedTensor", "autograd.Tape / TrackedTensor", "synop::autograd::Tape", "AutogradTape", "AutogradTape", "Reverse-mode VJP recording & gradient accumulation"),
                ("VerifiedGrads Affine Step", "optimizer.step()", "VerifiedGrads::verify(&latch)?.step(&mut opt)", "sag.AdamW / sag.Lion / sag.Muon", "autograd.AdamW / Lion / Muon", "synop::autograd::AdamW", "AdamW / Lion / Muon", "AdamW / Lion / Muon", "12 fused optimizers guarded by 4B DeviceNumericStatus"),
                ("Mixed Precision Scaler", "torch.amp.GradScaler", "synop_autograd::GradScaler", "sag.GradScaler", "autograd.GradScaler", "synop::autograd::GradScaler", "GradScaler", "GradScaler", "Dynamic loss scaling with transactional NaN backoff"),
            ],
        },
        {
            "sub": "2. Static SSA Graph, Distributed & Zero-Pickle I/O",
            "rows": [
                ("Static SSA Graph Compiler", "torch.compile / torch.fx", "IrGraph / GraphBuilder / PassManager", "sg.IrGraph / sg.GraphTracer", "graph.IrGraph / GraphBuilder", "synop::graph::IrGraph", "IrGraph", "IrGraph", "DCE/CSE/fusion passes & static memory planner"),
                ("Distributed Mesh / FSDP", "torch.distributed.device_mesh", "DeviceMesh / DTensor / FsdpSharder", "sdist.DeviceMesh / sdist.DTensor", "dist.DeviceMesh / DTensor", "synop::dist::DeviceMesh", "DeviceMesh", "DeviceMesh", "Runtime libnccl.so.2, DDP, FSDP ZeRO-3, 1F1B pipeline"),
                ("Safetensors & GGUF I/O", "safetensors.torch.load_file", "synop_io::{load_safetensors, GgufReader}", "sio.load_safetensors / save_safetensors", "io.loadSafetensors / saveSafetensors", "synop::io::load_safetensors", "IoStore.LoadSafetensors", "IoStore.loadSafetensors", "Zero-dependency, zero-pickle checkpoint reader/writer"),
            ],
        },
    ],
    "model-serve": [
        {
            "sub": "1. Frozen Model Topology (Layer 4)",
            "rows": [
                ("HF Config & Recipe Registry", "AutoConfig.from_pretrained", "HfConfig / ArchitectureRegistry", "sm.HfConfig / sm.ArchitectureRegistry", "model.HfConfig", "synop::model::HfConfig", "HfConfig", "HfConfig", "31+ built-in LLM/VLM/DiT architecture recipes"),
                ("WeightBank & CoW StateBank", "model.state_dict()", "WeightBank / StateBank / PrecisionMap", "sm.WeightBank / sm.PrecisionMap", "model.WeightBank / PrecisionMapManager", "synop::model::WeightBank", "WeightBank", "WeightBank", "Zero-copy shared weights + per-request CoW state"),
                ("Multi-LoRA AdapterBank", "peft.PeftModel", "AdapterBank / ModalityRouter", "sm.AdapterBank", "model.AdapterBank", "synop::model::AdapterBank", "AdapterBank", "AdapterBank", "Hot-swappable per-request LoRA adapters (SGMV)"),
            ],
        },
        {
            "sub": "2. Pure Inference Serving Engine (Layer 5)",
            "rows": [
                ("Serving Engine & Batching", "vllm.LLMEngine", "ServingEngine / ContinuousBatcher", "ss.ServingEngine", "serve.ServingEngine", "synop::serve::ServingEngine", "ServingEngine", "ServingEngine", "Zero-autograd continuous batching inference server"),
                ("Paged KV & Prefix Radix", "vLLM PagedAttention", "PagedKvPool / RadixPrefixCache", "ss.PagedKvPool / ss.RadixPrefixCache", "serve.PagedKvPool / RadixPrefixCache", "synop::serve::PagedKvPool", "PagedKvPool", "PagedKvPool", "Block-paged KV pool with shared prompt prefix reuse"),
                ("Stateless Philox Sampler", "model.generate(temperature=...)", "SamplingParams / StatelessTokenSampler", "ss.SamplingParams / StatelessTokenSampler", "serve.SamplingParams / StatelessTokenSampler", "synop::serve::SamplingParams", "SamplingParams", "SamplingParams", "Bit-reproducible top-k/top-p/min-p + speculative verify"),
            ],
        },
    ],
    "rl-framework": [
        {
            "sub": "1. Online RLVR, Preference & Distillation Trainers (20 Live)",
            "rows": [
                ("LLM RLVR Trainers", "trl.GRPOTrainer / PPOTrainer", "GrpoTrainer / DrGrpoTrainer / RlooTrainer / PpoTrainer", "srl.GrpoTrainer / PpoTrainer", "rlTrainers.GrpoTrainer / PpoTrainer", "synop::rl::GrpoTrainer", "GrpoTrainer", "GrpoTrainer", "Group-relative & critic-based verifiable reward RL"),
                ("Offline Preference & SFT", "trl.DPOTrainer / SFTTrainer", "DpoTrainer (DPO/SimPO/ORPO/KTO) / SftTrainer", "srl.DpoTrainer / srl.SftTrainer", "rlTrainers.DpoTrainer / SftTrainer", "synop::rl::DpoTrainer", "DpoTrainer", "DpoTrainer", "6 preference objectives + SFT cold-start"),
                ("On-Policy Distillation", "Custom KL / JSD trainer", "OpdTrainer / HybridOpdRlvrTrainer", "srl.OpdTrainer", "rlTrainers.OpdTrainer", "synop::rl::OpdTrainer", "OpdTrainer", "OpdTrainer", "Forward/reverse KL & JSD teacher-student distillation"),
                ("Multimodal & Control RL", "CleanRL SAC/TD3 / Diffusion-DPO", "DiffusionDpo / FlowGrpo / Sac / Td3 / DreamerV3", "srl.SacTrainer / Td3Trainer / DreamerV3Trainer", "rlTrainers.SacTrainer / DreamerV3Trainer", "synop::rl::SacTrainer", "SacTrainer", "SacTrainer", "Diffusion/Flow/Video/Audio/VLA + continuous control"),
            ],
        },
        {
            "sub": "2. Advantage, KL Loss & Training Loop Utilities",
            "rows": [
                ("Advantage Estimators", "Custom GAE / GRPO norm", "grpo_advantages / rloo_advantages / gae_advantages", "srl.grpo_advantages / gae_advantages", "rl.grpoAdvantages / gaeAdvantages", "synop::rl::grpo_advantages", "RlMath.GrpoAdvantages", "RlMath.grpoAdvantages", "Zero-std-guarded group & temporal advantage math"),
                ("Replay Buffers & Callbacks", "torchrl.ReplayBuffer", "UniformReplayBuffer / PrioritizedReplayBuffer / TrainConfig", "srl.UniformReplayBuffer / sfw.TrainConfig", "rl.UniformReplayBuffer / framework.TrainConfig", "synop::framework::TrainConfig", "TrainConfig", "TrainConfig", "Replay storage, grad accumulation & checkpoint hooks"),
            ],
        },
    ],
    "diagnostics-inspect": [
        {
            "sub": "1. Five Core Deep Diagnostic Tools",
            "rows": [
                ("Zero-Overhead Hook Registry", "register_forward_hook", "ActiveSessionRegistry::new", "si.ActiveSessionRegistry", "diagnostics.ActiveSessionRegistry", "synop::diagnostics::ActiveSessionRegistry", "ActiveSessionRegistry", "ActiveSessionRegistry", "Single atomic bool check (0 ns when detached)"),
                ("Norm & Explosion Checker", "Manual grad_norm logging", "NormChecker::check", "si.NormChecker", "diagnostics.NormChecker", "synop::diagnostics::NormChecker", "NormChecker", "NormChecker", "L1/L2/Linf/RMS norms, dead ratios & NaN/Inf scan"),
                ("4th-Order Gradient Checker", "torch.autograd.gradcheck", "GradientChecker (Central + Richardson 4th)", "si.GradientChecker", "diagnostics.GradientChecker", "synop::diagnostics::GradientChecker", "GradientChecker", "GradientChecker", "O(h^4) Richardson finite-diff & VJP/JVP adjoint check"),
                ("Jacobian Spectral Lens", "torch.func.jacrev + svd", "JacobianLens::analyze", "si.JacobianLens", "diagnostics.JacobianLens", "synop::diagnostics::JacobianLens", "JacobianLens", "JacobianLens", "Exact SVD or Hutchinson/random-range spectral norms"),
                ("CKA & Quant SQNR Forensics", "Manual CKA / SQNR scripts", "RepresentationSimilarityProbe / QuantSensitivityForensics", "si.QuantSensitivityForensics / linear_cka", "inspect.linearCka / diagnostics.DiagnosticsSuite", "synop::inspect::linear_cka", "DiagnosticsSuite", "DiagnosticsSuite", "Linear CKA, Orthogonal Procrustes & 26-scheme SQNR"),
            ],
        },
    ],
    "translate-hub": [
        {
            "sub": "1. Dual-Mode Central Hub Commands (N -> SynOP -> N)",
            "rows": [
                ("Auto Transpile (Static + Dynamic)", "Manual PyTorch <-> JAX port", "SynopTranslationHub::transpile_ir", 'st.transpile_code(src, target, mode="auto")', "SynopTranslateHub.transpileIr", "synop::translate::transpile_ir", "SynopTranslationHub.TranspileIr", "SynopTranslate.transpileIr", "Routes static models to IR Hub & dynamic code to AST Rewriter"),
                ("Ingest HuggingFace config.json", "AutoConfig.from_pretrained", "ingest_hf_config_json", "st.ingest_hf_config_json", "SynopTranslateHub.ingestHfConfig", "synop::translate::ingest_hf_config", "SynopTranslationHub.IngestHfConfig", "SynopTranslate.ingestHfConfig", "Parses 11 HF families (20 model_types) into Canonical IR"),
                ("Weave All 7 Dialects", "N/A (unique to SynOP)", "SynopTranslationHub::weave_all", "st.weave_all", "SynopTranslateHub.weaveAll", "synop::translate::weave_all", "SynopTranslationHub.WeaveAll", "SynopTranslate.weaveAll", "Verify once in Rust -> emit all 7 framework targets"),
                ("Verify & Certify (HubOracle)", "Manual numerical diff test", "DialectVerifier / certify_model_hub", "st.certify_model_hub_json", "SynopTranslateHub.certifyModelHub", "synop::translate::certify_model_hub", "SynopTranslationHub.CertifyModelHub", "SynopTranslate.certifyModelHub", "7-pass SSA/RNG/MaskSafe audit + f64 golden oracle"),
                ("Weight Layout Remapper", "Manual state_dict transpose", "WeightTranslator::build_plan / transpose_2d_f32", "st.build_weight_remap_plan_json / apply_weight_remap_f32", "SynopTranslateHub.buildWeightRemapPlan", "synop::translate::build_weight_remap_plan", "SynopTranslationHub.BuildWeightRemapPlan", "SynopTranslate.buildWeightRemapPlan", "OutIn<->InOut, OIHW<->HWIO, QKV split/fuse, RoPE permute"),
                ("58-Op Rewrite Registry Query", "N/A (unique to SynOP)", "RewriteRegistry::lookup_by_alias", "st.lookup_hub_rewrite_op", "SynopTranslateHub.lookupRewriteOp", "synop::translate::lookup_rewrite_op", "SynopTranslationHub.LookupRewriteOp", "SynopTranslate.lookupRewriteOp", "Project op symbols & kwargs (dim<->axis, bias<->use_bias)"),
            ],
        },
    ],
}


# ============================================================================
# 3. Live Multi-Language Source Symbol Extractor (Zero Drift)
# ============================================================================

def _infer_kind(name: str, default: str = "function") -> str:
    if name.isupper() and "_" in name:
        return "const"
    if name[:1].isupper():
        return "type"
    return default


def _extract_rust_crate_exports(repo_root: Path, crate_name: str, cat_slug: str) -> list[dict[str, str]]:
    lib_rs = repo_root / "crates" / crate_name / "src" / "lib.rs"
    if not lib_rs.exists():
        return []
    txt = lib_rs.read_text(encoding="utf-8", errors="ignore")
    mod_path = crate_name.replace("-", "_")
    seen: set[str] = set()
    items: list[dict[str, str]] = []

    # Direct pub items
    for kind_kw, sym in re.findall(
        r"^\s*pub\s+(?:async\s+|unsafe\s+|const\s+)?(fn|struct|enum|trait|type|const|mod)\s+([A-Za-z_][A-Za-z0-9_]*)",
        txt,
        re.M,
    ):
        if sym in seen:
            continue
        seen.add(sym)
        k = "module" if kind_kw == "mod" else ("function" if kind_kw == "fn" else ("const" if kind_kw == "const" else "type"))
        items.append({"lang": "rust", "category": cat_slug, "module": mod_path, "name": sym, "kind": k, "usage": f"{mod_path}::{sym}"})

    # Re-exported pub use ...::{A, B, c};
    for block in re.findall(r"pub\s+use\s+[A-Za-z0-9_:]+::\{([^}]+)\};", txt, re.S):
        for raw in block.split(","):
            tok = raw.strip()
            if not tok or tok == "self" or tok == "*":
                continue
            if " as " in tok:
                tok = tok.split(" as ", 1)[1].strip()
            tok = tok.split("::")[-1].strip()
            if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", tok) and tok not in seen:
                seen.add(tok)
                items.append({
                    "lang": "rust",
                    "category": cat_slug,
                    "module": mod_path,
                    "name": tok,
                    "kind": _infer_kind(tok),
                    "usage": f"{mod_path}::{tok}",
                })
    return items


def _extract_python_exports(repo_root: Path, mod_name: str, cat_slug: str) -> list[dict[str, str]]:
    py_file = repo_root / "python" / "synop" / f"{mod_name}.py"
    if not py_file.exists():
        py_file = repo_root / "python" / "synop" / mod_name / "__init__.py"
    if not py_file.exists():
        return []
    txt = py_file.read_text(encoding="utf-8", errors="ignore")
    try:
        tree = ast.parse(txt)
    except SyntaxError:
        return []

    exports: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "__all__" and isinstance(node.value, (ast.List, ast.Tuple)):
                    exports = [
                        e.value for e in node.value.elts
                        if isinstance(e, ast.Constant) and isinstance(e.value, str)
                    ]
    if not exports:
        exports = [
            n.name for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and not n.name.startswith("_")
        ]

    seen: set[str] = set()
    items: list[dict[str, str]] = []
    for sym in exports:
        if sym in seen:
            continue
        seen.add(sym)
        items.append({
            "lang": "python",
            "category": cat_slug,
            "module": f"synop.{mod_name}",
            "name": sym,
            "kind": _infer_kind(sym),
            "usage": f"synop.{mod_name}.{sym}",
        })
    return items


def _extract_ts_exports(repo_root: Path, mod_name: str, cat_slug: str) -> list[dict[str, str]]:
    ts_file = repo_root / "ts" / "src" / f"{mod_name}.ts"
    if not ts_file.exists():
        return []
    txt = ts_file.read_text(encoding="utf-8", errors="ignore")
    seen: set[str] = set()
    items: list[dict[str, str]] = []
    for kw, sym in re.findall(
        r"^export\s+(?:async\s+)?(function|class|const|enum|interface|type)\s+([A-Za-z_][A-Za-z0-9_]*)",
        txt,
        re.M,
    ):
        if sym in seen:
            continue
        seen.add(sym)
        k = "function" if kw == "function" else ("const" if kw == "const" else "type")
        items.append({
            "lang": "ts",
            "category": cat_slug,
            "module": f"@synop-rs/synop ({mod_name}.ts)",
            "name": sym,
            "kind": k,
            "usage": f'import {{ {sym} }} from "@synop-rs/synop"',
        })
    return items


def _extract_cpp_exports(repo_root: Path, header_name: str, cat_slug: str) -> list[dict[str, str]]:
    hdr = repo_root / "cpp" / "include" / "synop" / header_name
    if not hdr.exists():
        return []
    txt = hdr.read_text(encoding="utf-8", errors="ignore")
    seen: set[str] = set()
    items: list[dict[str, str]] = []
    for kw, sym in re.findall(r"^\s*(class|struct|enum class)\s+([A-Z][A-Za-z0-9_]*)\b", txt, re.M):
        if sym in seen or sym.startswith("Synop"):
            continue
        seen.add(sym)
        items.append({
            "lang": "cpp",
            "category": cat_slug,
            "module": f"synop/{header_name}",
            "name": sym,
            "kind": "type",
            "usage": f"synop::{sym}",
        })
    for sym in re.findall(r"^\s*inline\s+[A-Za-z0-9_:<> ,*&]+\s+([a-z][a-z0-9_]*)\s*\(", txt, re.M):
        if sym in seen or sym in ("operator", "if", "for", "while", "switch", "return", "sizeof"):
            continue
        seen.add(sym)
        items.append({
            "lang": "cpp",
            "category": cat_slug,
            "module": f"synop/{header_name}",
            "name": sym,
            "kind": "function",
            "usage": f"synop::{sym}(...)",
        })
    return items


def _extract_c99_exports(repo_root: Path, header_name: str, cat_slug: str) -> list[dict[str, str]]:
    hdr = repo_root / "cpp" / "include" / "synop" / header_name
    if not hdr.exists():
        return []
    txt = hdr.read_text(encoding="utf-8", errors="ignore")
    seen: set[str] = set()
    items: list[dict[str, str]] = []
    for sym in re.findall(r"\b(synop_[a-z0-9_]+)\s*\(", txt):
        if sym in seen:
            continue
        seen.add(sym)
        items.append({
            "lang": "c99",
            "category": cat_slug,
            "module": f"synop/{header_name}",
            "name": sym,
            "kind": "function",
            "usage": f"{sym}(...)",
        })
    return items


def _extract_csharp_exports(repo_root: Path, dir_name: str, cat_slug: str) -> list[dict[str, str]]:
    cs_dir = repo_root / "csharp" / "src" / "SynOP" / dir_name
    if not cs_dir.exists():
        return []
    seen: set[str] = set()
    items: list[dict[str, str]] = []
    for cs_file in sorted(cs_dir.glob("*.cs")):
        txt = cs_file.read_text(encoding="utf-8", errors="ignore")
        for sym in re.findall(
            r"^\s*public\s+(?:static\s+|sealed\s+|readonly\s+|partial\s+|abstract\s+)*(?:class|struct|enum|interface|record)\s+([A-Z][A-Za-z0-9_]*)",
            txt,
            re.M,
        ):
            if sym in seen:
                continue
            seen.add(sym)
            items.append({
                "lang": "csharp",
                "category": cat_slug,
                "module": f"SynOP.{dir_name}",
                "name": sym,
                "kind": "type",
                "usage": f"SynOP.{dir_name}.{sym}",
            })
        # Static public methods (e.g. SynopTranslationHub.WeaveAll)
        cur_class = cs_file.stem
        for mname in re.findall(
            r"^\s*public\s+static\s+(?:unsafe\s+)?[A-Za-z0-9_<>\[\]?,.\s]+\s+([A-Z][A-Za-z0-9_]*)\s*\(",
            txt,
            re.M,
        ):
            fq = f"{cur_class}.{mname}"
            if fq in seen:
                continue
            seen.add(fq)
            items.append({
                "lang": "csharp",
                "category": cat_slug,
                "module": f"SynOP.{dir_name}",
                "name": fq,
                "kind": "function",
                "usage": f"{fq}(...)",
            })
    return items


def _extract_java_exports(repo_root: Path, pkg_name: str, cat_slug: str) -> list[dict[str, str]]:
    jv_dir = repo_root / "jvm" / "synop-java" / "src" / "main" / "java" / "rs" / "synop" / pkg_name
    if not jv_dir.exists():
        return []
    seen: set[str] = set()
    items: list[dict[str, str]] = []
    for jv_file in sorted(jv_dir.glob("*.java")):
        txt = jv_file.read_text(encoding="utf-8", errors="ignore")
        for sym in re.findall(
            r"^\s*public\s+(?:final\s+|abstract\s+|static\s+)*(?:class|interface|enum|record)\s+([A-Z][A-Za-z0-9_]*)",
            txt,
            re.M,
        ):
            if sym in seen:
                continue
            seen.add(sym)
            items.append({
                "lang": "java",
                "category": cat_slug,
                "module": f"rs.synop.{pkg_name}",
                "name": sym,
                "kind": "type",
                "usage": f"rs.synop.{pkg_name}.{sym}",
            })
        cur_class = jv_file.stem
        for mname in re.findall(
            r"^\s*public\s+static\s+(?:<[^>]+>\s+)?[A-Za-z0-9_<>\[\]?.,\s]+\s+([a-z][A-Za-z0-9_]*)\s*\(",
            txt,
            re.M,
        ):
            fq = f"{cur_class}.{mname}"
            if fq in seen:
                continue
            seen.add(fq)
            items.append({
                "lang": "java",
                "category": cat_slug,
                "module": f"rs.synop.{pkg_name}",
                "name": fq,
                "kind": "function",
                "usage": f"{fq}(...)",
            })
    return items


def extract_all_language_symbols(repo_root: Path) -> dict[str, Any]:
    """Extracts all CLI commands and public symbols across all 6 host languages + C99 FFI."""
    all_items: list[dict[str, str]] = []
    by_category: dict[str, list[dict[str, str]]] = {}
    counts_by_lang: dict[str, int] = {k: 0 for k, _, _ in LANG_SPECS}

    # CLI commands
    cli_items: list[dict[str, str]] = []
    for grp in CLI_COMMAND_GROUPS:
        for target, cmd, desc in grp["rows"]:
            cli_items.append({
                "lang": "cli",
                "category": "cli-commands",
                "module": f"{grp['group']} ({target})",
                "name": cmd,
                "kind": "command",
                "usage": desc,
            })
    by_category["cli-commands"] = cli_items
    all_items.extend(cli_items)

    for cat in CATEGORIES:
        slug = cat["slug"]
        cat_items: list[dict[str, str]] = list(by_category.get(slug, []))
        for crate in cat["rust_crates"]:
            cat_items.extend(_extract_rust_crate_exports(repo_root, crate, slug))
        for pym in cat["py_mods"]:
            cat_items.extend(_extract_python_exports(repo_root, pym, slug))
        for tsm in cat["ts_mods"]:
            cat_items.extend(_extract_ts_exports(repo_root, tsm, slug))
        for hp in cat["cpp_headers"]:
            cat_items.extend(_extract_cpp_exports(repo_root, hp, slug))
        for ch in cat["c99_headers"]:
            cat_items.extend(_extract_c99_exports(repo_root, ch, slug))
        for cd in cat["cs_dirs"]:
            cat_items.extend(_extract_csharp_exports(repo_root, cd, slug))
        for jp in cat["java_pkgs"]:
            cat_items.extend(_extract_java_exports(repo_root, jp, slug))

        by_category[slug] = cat_items
        if slug != "cli-commands":
            all_items.extend(cat_items)
        else:
            # Also include synop-xtask rust items into all_items
            for it in cat_items[len(cli_items):]:
                all_items.append(it)

    for it in all_items:
        counts_by_lang[it["lang"]] = counts_by_lang.get(it["lang"], 0) + 1

    return {
        "counts_by_lang": counts_by_lang,
        "total_symbols": len(all_items),
        "categories": {c["slug"]: len(by_category.get(c["slug"], [])) for c in CATEGORIES},
        "by_category": by_category,
        "items": all_items,
    }


# ============================================================================
# 4. PyTorch-Style Reference Page HTML Builders
# ============================================================================

def _lang_badge_html(lang_key: str) -> str:
    for k, lbl, cls in LANG_SPECS:
        if k == lang_key:
            return f'<span class="lang-badge {cls}">{html.escape(lbl)}</span>'
    return f'<span class="lang-badge">{html.escape(lang_key)}</span>'


def build_reference_master_body(lang: str, sym_data: dict[str, Any]) -> str:
    rui = REF_UI.get(lang, REF_UI["en"])
    counts = sym_data["counts_by_lang"]

    stat_pills = "".join(
        f'<div class="stat-card"><div class="stat-val">{counts.get(k, 0):,}</div>'
        f'<div class="stat-lbl">{html.escape(lbl)}</div></div>'
        for k, lbl, _ in LANG_SPECS
    )

    cat_cards = []
    for cat in CATEGORIES:
        slug = cat["slug"]
        title = cat["titles"].get(lang, cat["titles"]["en"])
        desc = cat["descs"].get(lang, cat["descs"]["en"])
        cnt = sym_data["categories"].get(slug, 0)
        cat_cards.append(
            f'<a class="card ref-cat-card" href="{slug}.html">'
            f'<div class="ref-cat-top"><span class="pill pill-accent">{cnt:,} {html.escape(rui["items"])}</span></div>'
            f'<h3>{html.escape(title)}</h3><p>{html.escape(desc)}</p></a>'
        )

    mod_rows = []
    for cat in CATEGORIES:
        if cat["slug"] == "cli-commands":
            continue
        title = cat["titles"].get(lang, cat["titles"]["en"])
        rust_s = ", ".join(f"<code>{c}</code>" for c in cat["rust_crates"]) or "—"
        py_s = ", ".join(f"<code>synop.{m}</code>" for m in cat["py_mods"]) or "—"
        ts_s = ", ".join(f"<code>{m}.ts</code>" for m in cat["ts_mods"]) or "—"
        cpp_s = ", ".join(f"<code>{h}</code>" for h in cat["cpp_headers"]) or "—"
        cs_s = ", ".join(f"<code>SynOP.{d}</code>" for d in cat["cs_dirs"]) or "—"
        jv_s = ", ".join(f"<code>rs.synop.{p}</code>" for p in cat["java_pkgs"]) or "—"
        mod_rows.append(
            f'<tr><td><a href="{cat["slug"]}.html"><strong>{html.escape(title)}</strong></a></td>'
            f'<td>{rust_s}</td><td>{py_s}</td><td>{ts_s}</td><td>{cpp_s}</td><td>{cs_s}</td><td>{jv_s}</td></tr>'
        )

    return f"""
<h1>{html.escape(rui["master_title"])}</h1>
<p>{html.escape(rui["master_desc"])}</p>

<div class="stats-grid">{stat_pills}</div>

<h2>{html.escape(rui["master_cat_cards"])}</h2>
<div class="card-grid">{"".join(cat_cards)}</div>

<h2>{html.escape(rui["master_mod_map"])}</h2>
<div class="table-wrap">
  <table>
    <thead>
      <tr>
        <th>Category</th>
        <th>Rust Crate</th>
        <th>Python</th>
        <th>TypeScript</th>
        <th>C++20 Header</th>
        <th>C# / Unity</th>
        <th>Java 23</th>
      </tr>
    </thead>
    <tbody>{"".join(mod_rows)}</tbody>
  </table>
</div>
"""


def build_reference_category_body(
    lang: str,
    cat: dict[str, Any],
    sym_data: dict[str, Any],
    root_base: str,
    copy_label: str,
) -> tuple[str, str]:
    """Returns (body_html, extra_script_html) for a single PyTorch-style category page."""
    rui = REF_UI.get(lang, REF_UI["en"])
    slug = cat["slug"]
    title = cat["titles"].get(lang, cat["titles"]["en"])
    desc = cat["descs"].get(lang, cat["descs"]["en"])

    # 1. Synchronized 6-language Import Cheat-Sheet
    tab_meta = [
        ("rs", "Rust", "rust"),
        ("py", "Python", "python"),
        ("ts", "TypeScript", "typescript"),
        ("cpp", "C++20", "cpp"),
        ("cs", "C# / Unity", "csharp"),
        ("java", "Java 23 / KMP", "java"),
    ]
    btns = []
    panels = []
    for idx, (k, lbl, code_lang) in enumerate(tab_meta):
        snippet = cat["imports"].get(k, "")
        act = " active" if idx == 0 else ""
        btns.append(f'<button class="tab-btn{act}" data-tab="{k}" type="button">{html.escape(lbl)}</button>')
        panels.append(
            f'<div class="tab-panel{act}" data-panel="{k}">'
            f'<div class="code-block"><div class="code-bar"><span class="code-lang">{code_lang}</span>'
            f'<button class="copy-btn" data-copy type="button">{html.escape(copy_label)}</button></div>'
            f'<pre><code>{html.escape(snippet)}</code></pre></div></div>'
        )
    imports_html = f"""
<h2>{html.escape(rui["sec_imports"])}</h2>
<div class="tabs-container" data-tab-group="lang">
  <div class="tabs-bar">{"".join(btns)}</div>
  {"".join(panels)}
</div>
"""

    # 2. Curated Command / Cross-Language Tables
    matrix_sections: list[str] = []
    if slug == "cli-commands":
        matrix_sections.append(f'<p>{html.escape(rui["sec_cli_desc"])}</p>')
        for grp in CLI_COMMAND_GROUPS:
            rows_html = []
            for target, cmd, purpose in grp["rows"]:
                rows_html.append(
                    f'<tr>'
                    f'<td><span class="pill">{html.escape(target)}</span></td>'
                    f'<td><div class="cmd-cell"><code>{html.escape(cmd)}</code>'
                    f'<button class="copy-mini" data-copy-text="{html.escape(cmd)}" type="button">{html.escape(copy_label)}</button></div></td>'
                    f'<td>{html.escape(purpose)}</td>'
                    f'</tr>'
                )
            matrix_sections.append(
                f'<h3>{html.escape(grp["group"])}</h3>'
                f'<div class="table-wrap"><table><thead><tr>'
                f'<th>{html.escape(rui["col_target"])}</th>'
                f'<th>{html.escape(rui["col_cmd"])}</th>'
                f'<th>{html.escape(rui["col_what"])}</th>'
                f'</tr></thead><tbody>{"".join(rows_html)}</tbody></table></div>'
            )
    else:
        for block in CURATED_MATRICES.get(slug, []):
            rows_html = []
            for op, pt, rs, py, ts, cpp, cs, jv, purpose in block["rows"]:
                rows_html.append(
                    f'<tr>'
                    f'<td><strong>{html.escape(op)}</strong><div class="cell-sub">{html.escape(purpose)}</div></td>'
                    f'<td><code>{html.escape(pt)}</code></td>'
                    f'<td><code>{html.escape(rs)}</code></td>'
                    f'<td><code>{html.escape(py)}</code></td>'
                    f'<td><code>{html.escape(ts)}</code></td>'
                    f'<td><code>{html.escape(cpp)}</code></td>'
                    f'<td><code>{html.escape(cs)}</code></td>'
                    f'<td><code>{html.escape(jv)}</code></td>'
                    f'</tr>'
                )
            matrix_sections.append(
                f'<h3>{html.escape(block["sub"])}</h3>'
                f'<div class="table-wrap"><table><thead><tr>'
                f'<th>{html.escape(rui["col_op"])}</th>'
                f'<th>{html.escape(rui["col_pt"])}</th>'
                f'<th>Rust</th><th>Python</th><th>TypeScript</th><th>C++20</th><th>C#</th><th>Java 23</th>'
                f'</tr></thead><tbody>{"".join(rows_html)}</tbody></table></div>'
            )

    # 3. Live-Extracted Per-Language Symbol Directory with Interactive Language Filter Pills
    cat_items = sym_data["by_category"].get(slug, [])
    lang_counts: dict[str, int] = {}
    for it in cat_items:
        lang_counts[it["lang"]] = lang_counts.get(it["lang"], 0) + 1

    pill_btns = [
        f'<button class="lang-pill active" data-lang-filter="all" type="button">'
        f'{html.escape(rui["all_langs"])} ({len(cat_items):,})</button>'
    ]
    for k, lbl, cls in LANG_SPECS:
        c_n = lang_counts.get(k, 0)
        if c_n > 0:
            pill_btns.append(
                f'<button class="lang-pill" data-lang-filter="{k}" type="button">'
                f'{html.escape(lbl)} ({c_n:,})</button>'
            )

    directory_html = f"""
<h2>{html.escape(rui["sec_directory"])}</h2>
<div class="lang-filter-bar" id="cat-lang-pills">{"".join(pill_btns)}</div>
<div class="explorer-bar">
  <input id="cat-query" type="search" placeholder="{html.escape(rui['filter_placeholder'])}" />
  <span id="cat-count" class="pill pill-accent">{len(cat_items):,} {html.escape(rui["items"])}</span>
</div>
<div class="table-wrap">
  <table>
    <thead>
      <tr>
        <th>{html.escape(rui["col_lang"])}</th>
        <th>{html.escape(rui["col_symbol"])}</th>
        <th>{html.escape(rui["col_kind"])}</th>
        <th>{html.escape(rui["col_module"])}</th>
      </tr>
    </thead>
    <tbody id="cat-tbody"></tbody>
  </table>
</div>
"""

    body = f"""
<div class="ref-breadcrumb"><a href="index.html">&larr; {html.escape(rui["master_title"])}</a></div>
<h1>{html.escape(title)}</h1>
<p>{html.escape(desc)}</p>
{imports_html}
<h2>{html.escape(rui["sec_matrix"])}</h2>
{"".join(matrix_sections)}
{directory_html}
"""

    script = f"""<script>
(async function () {{
  const slug = "{slug}";
  const pillsWrap = document.getElementById("cat-lang-pills");
  const queryEl = document.getElementById("cat-query");
  const countEl = document.getElementById("cat-count");
  const tbody = document.getElementById("cat-tbody");
  const resp = await fetch("{root_base}synop-commands-index.json");
  const all = await resp.json();
  const items = all.filter((x) => x.category === slug);
  const badgeMap = {{
    cli: ["CLI", "badge-cli"], rust: ["Rust", "badge-rust"], python: ["Python", "badge-python"],
    ts: ["TypeScript", "badge-ts"], cpp: ["C++20", "badge-cpp"], c99: ["C99 FFI", "badge-c99"],
    csharp: ["C# / Unity", "badge-csharp"], java: ["Java 23 / KMP", "badge-java"]
  }};
  let activeLang = "all";

  function esc(s) {{
    return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
  }}

  function render() {{
    const q = queryEl.value.trim().toLowerCase();
    const filtered = items.filter((x) => {{
      if (activeLang !== "all" && x.lang !== activeLang) return false;
      if (!q) return true;
      return (x.name + " " + x.module + " " + x.kind + " " + x.usage).toLowerCase().includes(q);
    }});
    const limit = 300;
    countEl.textContent = filtered.length > limit
      ? `{rui["showing"]} ${{limit}} / ${{filtered.length}} {rui["items"]}`
      : `${{filtered.length}} {rui["items"]}`;
    tbody.innerHTML = filtered.slice(0, limit).map((x) => {{
      const [lbl, cls] = badgeMap[x.lang] || [x.lang, ""];
      return `<tr>
        <td><span class="lang-badge ${{cls}}">${{esc(lbl)}}</span></td>
        <td><code>${{esc(x.name)}}</code><div class="cell-sub">${{esc(x.usage)}}</div></td>
        <td><span class="pill">${{esc(x.kind)}}</span></td>
        <td><code>${{esc(x.module)}}</code></td>
      </tr>`;
    }}).join("");
  }}

  pillsWrap.querySelectorAll(".lang-pill").forEach((btn) => {{
    btn.addEventListener("click", () => {{
      activeLang = btn.getAttribute("data-lang-filter") || "all";
      pillsWrap.querySelectorAll(".lang-pill").forEach((b) => b.classList.toggle("active", b === btn));
      render();
    }});
  }});
  queryEl.addEventListener("input", render);
  render();
}})();
</script>"""
    return body, script
