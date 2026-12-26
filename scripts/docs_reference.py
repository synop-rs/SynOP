#!/usr/bin/env python3
"""PyTorch-style Multi-Language Command & API Reference extractor and page renderer for SynOP Docs.

Zero external dependencies (Python 3 stdlib only). Extracts real public symbols, doc-comments,
and parameter signatures directly from:
  - CLI & Build / Packaging scripts
  - Rust workspace crates (`crates/synop-*/src/**/*.rs`)
  - Python packages (`python/synop/**/*.py`)
  - TypeScript bindings (`ts/src/*.ts`)
  - C++20 headers (`cpp/include/synop/*.hpp`)
  - C99 FFI headers (`cpp/include/synop/synop_c*.h`)
  - C# / .NET / Unity (`csharp/src/SynOP/**/*.cs`)
  - Java 23 / KMP (`jvm/synop-java/src/main/java/rs/synop/**/*.java`)
  - Go cgo (`go/synop/*.go`)

Organizes everything into 13 fine-grained PyTorch-style functional categories + 1 Master Directory,
with individual detailed per-command API cards (signature, parameters, bilingual EN/KO explanation,
safety guarantee, multi-language call grid, and runnable snippet) plus a live per-language symbol browser.
"""

from __future__ import annotations

import ast
import html
from html.parser import HTMLParser
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any


# ============================================================================
# 1. Language Badges & Localized UI Copy (6 Locales)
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
    ("go", "Go (cgo)", "badge-go"),
]

REF_UI: dict[str, dict[str, str]] = {
    "en": {
        "nav_ref": "API Reference",
        "sidebar_ref": "API & Command Reference",
        "master_title": "Command & API Reference Directory",
        "master_desc": "PyTorch-style fine-grained reference organized across 13 functional categories and 9 target surfaces (CLI, Rust, Python, TypeScript, C++20, C99, C# / Unity, Java 23 / KMP, Go cgo).",
        "sec_imports": "Import / Include by Language",
        "sec_commands": "Detailed Command & API Reference (Per-Item Breakdown)",
        "sec_directory": "Complete Live-Extracted Symbol Directory by Language",
        "sec_cli_desc": "Each shell command is documented individually with its target toolchain, purpose, flags, and copy button.",
        "filter_placeholder": "Filter symbols, signatures, descriptions, or modules...",
        "all_langs": "All Languages",
        "all_cats": "All Categories",
        "all_kinds": "All Kinds",
        "col_lang": "Language",
        "col_module": "Module / Header",
        "col_symbol": "Command / Symbol & Description",
        "col_kind": "Kind",
        "showing": "Showing",
        "items": "items",
        "copy": "Copy",
        "lbl_sig": "Signature",
        "lbl_params": "Parameters & Contract",
        "lbl_langs": "Exact Call Syntax by Language",
        "lbl_example": "Minimal Example",
        "lbl_guide_link": "Read Concept & Architecture Guide",
        "master_mod_map": "Module & Namespace Map Across All 7 Host Languages",
        "master_cat_cards": "Browse 13 Functional Categories (PyTorch-Style)",
        "explorer_title": "Interactive Command & API Matrix Explorer",
        "explorer_desc": "Filter all live-extracted SynOP CLI commands, classes, functions, C99 FFI symbols, PODs, Go cgo APIs, and rewrite rules by language, category, kind, and keyword.",
    },
    "ko": {
        "nav_ref": "API 레퍼런스",
        "sidebar_ref": "API · 명령어 레퍼런스",
        "master_title": "명령어 및 API 레퍼런스 디렉터리",
        "master_desc": "PyTorch Docs처럼 13개 세분화 카테고리와 9개 타깃 언어(CLI · Rust · Python · TypeScript · C++20 · C99 · C#/Unity · Java 23/KMP · Go cgo)별로 각 명령어의 시그니처, 파라미터, 안전 계약, 언어별 호출법을 하나하나 상세히 안내합니다.",
        "sec_imports": "언어별 임포트 / 헤더 선언",
        "sec_commands": "명령어 · API 개별 상세 레퍼런스",
        "sec_directory": "언어별 실제 공개 심볼 전체 목록 (시그니처 · 주석 자동 추출)",
        "sec_cli_desc": "각 터미널 명령어를 대상 언어, 실행 목적, 옵션 및 예상 결과까지 하나씩 분리해 정리했습니다.",
        "filter_placeholder": "심볼명, 시그니처, 설명, 모듈명으로 필터링...",
        "all_langs": "전체 언어",
        "all_cats": "전체 카테고리",
        "all_kinds": "전체 종류",
        "col_lang": "사용 언어",
        "col_module": "모듈 / 헤더",
        "col_symbol": "명령어 / 심볼 및 설명",
        "col_kind": "종류",
        "showing": "표시 중",
        "items": "개",
        "copy": "복사",
        "lbl_sig": "시그니처",
        "lbl_params": "파라미터 및 동작 계약",
        "lbl_langs": "언어별 정확한 호출 명령",
        "lbl_example": "최소 실행 예제",
        "lbl_guide_link": "개념 · 아키텍처 가이드 읽기",
        "master_mod_map": "7개 호스트 언어 모듈 · 네임스페이스 1:1 대응표",
        "master_cat_cards": "13개 세분화 카테고리 탐색 (PyTorch Docs 스타일)",
        "explorer_title": "인터랙티브 명령어 · API 매트릭스 탐색기",
        "explorer_desc": "CLI 명령어부터 Rust·Python·TypeScript·C++20·C99·C#·Java 23·Go cgo의 모든 실제 공개 심볼과 시그니처·설명을 언어·카테고리·종류별로 즉시 필터링합니다.",
    },
    "fr": {
        "nav_ref": "Référence API",
        "sidebar_ref": "Référence API & Commandes",
        "master_title": "Annuaire des Commandes & API",
        "master_desc": "Référence granulaire façon PyTorch Docs organisée en 13 catégories fonctionnelles et 8 langages cibles (CLI, Rust, Python, TypeScript, C++20, C99, C#, Java 23).",
        "sec_imports": "Import / Inclusion par langage",
        "sec_commands": "Référence détaillée par commande & API",
        "sec_directory": "Annuaire complet des symboles extraits par langage",
        "sec_cli_desc": "Chaque commande shell est documentée individuellement avec sa cible, ses options et son rôle.",
        "filter_placeholder": "Filtrer symboles, signatures, descriptions ou modules...",
        "all_langs": "Tous les langages",
        "all_cats": "Toutes catégories",
        "all_kinds": "Tous types",
        "col_lang": "Langage",
        "col_module": "Module / En-tête",
        "col_symbol": "Commande / Symbole & Description",
        "col_kind": "Type",
        "showing": "Affichage",
        "items": "éléments",
        "copy": "Copier",
        "lbl_sig": "Signature",
        "lbl_params": "Paramètres & Contrat",
        "lbl_langs": "Syntaxe exacte par langage",
        "lbl_example": "Exemple minimal",
        "lbl_guide_link": "Lire le guide d'architecture",
        "master_mod_map": "Correspondance des modules sur les 6 langages",
        "master_cat_cards": "Explorer les 13 catégories fonctionnelles",
        "explorer_title": "Explorateur interactif Commandes & API",
        "explorer_desc": "Filtrez chaque commande CLI, classe, fonction et symbole FFI par langage cible, catégorie et type.",
    },
    "de": {
        "nav_ref": "API-Referenz",
        "sidebar_ref": "API- & Befehlsreferenz",
        "master_title": "Befehls- & API-Verzeichnis",
        "master_desc": "Feingranulare Referenz im PyTorch-Docs-Stil über 13 Funktionskategorien und 8 Zielsprachen (CLI, Rust, Python, TypeScript, C++20, C99, C#, Java 23).",
        "sec_imports": "Import / Header nach Sprache",
        "sec_commands": "Detaillierte Einzel-Referenz pro Befehl & API",
        "sec_directory": "Vollständiges Symbolverzeichnis nach Sprache (Live-Extraktion)",
        "sec_cli_desc": "Jeder Shell-Befehl wird einzeln mit Ziel-Toolchain, Zweck, Flags und Kopier-Button beschrieben.",
        "filter_placeholder": "Symbole, Signaturen, Beschreibungen oder Module filtern...",
        "all_langs": "Alle Sprachen",
        "all_cats": "Alle Kategorien",
        "all_kinds": "Alle Arten",
        "col_lang": "Sprache",
        "col_module": "Modul / Header",
        "col_symbol": "Befehl / Symbol & Beschreibung",
        "col_kind": "Art",
        "showing": "Angezeigt",
        "items": "Einträge",
        "copy": "Kopieren",
        "lbl_sig": "Signatur",
        "lbl_params": "Parameter & Vertrag",
        "lbl_langs": "Exakter Aufruf nach Sprache",
        "lbl_example": "Minimalbeispiel",
        "lbl_guide_link": "Architektur-Guide lesen",
        "master_mod_map": "Modul- & Namespace-Übersicht über alle 6 Sprachen",
        "master_cat_cards": "13 Funktionskategorien durchsuchen",
        "explorer_title": "Interaktiver Befehls- & API-Explorer",
        "explorer_desc": "Filtern Sie alle CLI-Befehle, Klassen, Funktionen und FFI-Symbole direkt nach Sprache, Kategorie und Art.",
    },
    "es": {
        "nav_ref": "Referencia API",
        "sidebar_ref": "Referencia API y Comandos",
        "master_title": "Directorio de Comandos y API",
        "master_desc": "Referencia granular al estilo PyTorch Docs en 13 categorías funcionales y 8 lenguajes objetivo (CLI, Rust, Python, TypeScript, C++20, C99, C#, Java 23).",
        "sec_imports": "Importación / Inclusión por lenguaje",
        "sec_commands": "Referencia detallada por comando y API",
        "sec_directory": "Directorio completo de símbolos extraídos por lenguaje",
        "sec_cli_desc": "Cada comando de consola se documenta individualmente con su objetivo, banderas y resultado esperado.",
        "filter_placeholder": "Filtrar símbolos, firmas, descripciones o módulos...",
        "all_langs": "Todos los lenguajes",
        "all_cats": "Todas las categorías",
        "all_kinds": "Todos los tipos",
        "col_lang": "Lenguaje",
        "col_module": "Módulo / Cabecera",
        "col_symbol": "Comando / Símbolo y Descripción",
        "col_kind": "Tipo",
        "showing": "Mostrando",
        "items": "elementos",
        "copy": "Copiar",
        "lbl_sig": "Firma",
        "lbl_params": "Parámetros y Contrato",
        "lbl_langs": "Llamada exacta por lenguaje",
        "lbl_example": "Ejemplo mínimo",
        "lbl_guide_link": "Leer guía de arquitectura",
        "master_mod_map": "Mapa de módulos y namespaces en los 6 lenguajes",
        "master_cat_cards": "Explorar las 13 categorías funcionales",
        "explorer_title": "Explorador interactivo de Comandos y API",
        "explorer_desc": "Filtra cada comando CLI, clase, función y símbolo FFI por lenguaje, categoría funcional y tipo.",
    },
    "zh": {
        "nav_ref": "API 参考",
        "sidebar_ref": "API 与命令参考",
        "master_title": "命令与 API 参考总览",
        "master_desc": "按 PyTorch Docs 风格拆分为 13 个精细功能分类与 8 个目标语言（CLI、Rust、Python、TypeScript、C++20、C99、C#/Unity、Java 23/KMP），逐条详述签名、参数、安全契约与跨语言调用方式。",
        "sec_imports": "各语言导入 / 头文件声明",
        "sec_commands": "逐条命令与 API 详细参考",
        "sec_directory": "按语言自动提取的全部公开符号（含签名与注释）",
        "sec_cli_desc": "每条终端命令均单独说明目标工具链、参数用途与验证效果。",
        "filter_placeholder": "按符号名、签名、说明或模块筛选...",
        "all_langs": "全部语言",
        "all_cats": "全部分类",
        "all_kinds": "全部类型",
        "col_lang": "适用语言",
        "col_module": "模块 / 头文件",
        "col_symbol": "命令 / 符号与说明",
        "col_kind": "类型",
        "showing": "显示",
        "items": "项",
        "copy": "复制",
        "lbl_sig": "函数签名",
        "lbl_params": "参数与安全契约",
        "lbl_langs": "6 种语言精确调用语法",
        "lbl_example": "最小示例",
        "lbl_guide_link": "阅读架构与概念指南",
        "master_mod_map": "6 种语言模块与命名空间 1:1 对照表",
        "master_cat_cards": "浏览 13 个功能分类（PyTorch Docs 风格）",
        "explorer_title": "交互式命令与 API 矩阵浏览器",
        "explorer_desc": "按目标语言、功能分类与类型实时筛选所有 CLI 命令、类、函数与 C99 FFI 符号。",
    },
}


# ============================================================================
# 2. 13 Fine-Grained PyTorch-Style Functional Categories
# ============================================================================

CATEGORIES: list[dict[str, Any]] = [
    {
        "slug": "cli-commands",
        "guide_slug": "01-getting-started",
        "titles": {
            "en": "01. CLI, Build & Packaging Commands",
            "ko": "01. CLI · 빌드 · 패키징 명령어",
            "fr": "01. Commandes CLI, Build & Packaging",
            "de": "01. CLI-, Build- & Packaging-Befehle",
            "es": "01. Comandos CLI, Build y Empaquetado",
            "zh": "01. CLI、构建与打包命令",
        },
        "descs": {
            "en": "Every shell command for cargo, synop-xtask codegen, maturin/pytest, npm, CMake, dotnet, Gradle, UE5, Unity, Android & iOS.",
            "ko": "cargo, synop-xtask 코드 생성, maturin/pytest, npm, CMake, dotnet, Gradle, UE5·Unity·Android·iOS 패키징 전체 명령어를 목적·옵션별로 분리 설명합니다.",
            "fr": "Toutes les commandes shell (cargo, synop-xtask, maturin, npm, CMake, dotnet, Gradle et moteurs).",
            "de": "Alle Shell-Befehle (cargo, synop-xtask, maturin, npm, CMake, dotnet, Gradle und Engines).",
            "es": "Todos los comandos shell (cargo, synop-xtask, maturin, npm, CMake, dotnet, Gradle y motores).",
            "zh": "涵盖 cargo、synop-xtask、maturin/pytest、npm、CMake、dotnet、Gradle 与引擎打包的全部终端命令。",
        },
        "rust_crates": ["synop-xtask"],
        "py_mods": [],
        "ts_mods": [],
        "cpp_headers": [],
        "c99_headers": [],
        "cs_dirs": [],
        "java_pkgs": [],
        "go_files": [],
        "imports": {
            "rs": "CUDA_VISIBLE_DEVICES= cargo test --workspace --exclude synop-node",
            "py": "CUDA_VISIBLE_DEVICES= .venv/bin/maturin develop --uv && .venv/bin/pytest -q tests/python/",
            "ts": "(cd ts && CUDA_VISIBLE_DEVICES= npm run build && npm test)",
            "cpp": "CUDA_VISIBLE_DEVICES= cmake -S cpp -B cpp/build && cmake --build cpp/build -j && ctest --test-dir cpp/build",
            "cs": "CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi && dotnet test csharp/SynOP.sln",
            "java": "CUDA_VISIBLE_DEVICES= gradle -p jvm :synop-java:test :synop-kmp:jvmTest",
            "go": "CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi && (cd go && CUDA_VISIBLE_DEVICES= go test -v ./...)",
        },
    },
    {
        "slug": "hal-hardware",
        "guide_slug": "09-what-is-hal-and-hardware-abstraction",
        "titles": {
            "en": "02. HAL & Hardware Abstraction (synop-hal)",
            "ko": "02. HAL · 하드웨어 추상화 (synop-hal)",
            "fr": "02. HAL & Abstraction Matérielle (synop-hal)",
            "de": "02. HAL & Hardware-Abstraktion (synop-hal)",
            "es": "02. HAL y Abstracción de Hardware (synop-hal)",
            "zh": "02. HAL 与硬件抽象层 (synop-hal)",
        },
        "descs": {
            "en": "Runtime dlopen OS PAL, CPU ISA & GPU SM probing, DeviceAddr/DeviceBacking, LaunchGrid, DenormalGuard, BLIS GEMM, and 6 hardware backends.",
            "ko": "런타임 dlopen OS PAL, CPU ISA·GPU SM 프로브, DeviceAddr/DeviceBacking, LaunchGrid, DenormalGuard, BLIS GEMM 및 6대 하드웨어 백엔드 API.",
            "fr": "OS PAL dlopen, sondes ISA/GPU, DeviceAddr/DeviceBacking, LaunchGrid, DenormalGuard et 6 backends.",
            "de": "Runtime-dlopen OS PAL, CPU-ISA/GPU-SM-Probes, DeviceAddr/DeviceBacking, LaunchGrid & 6 Backends.",
            "es": "OS PAL dlopen, sondas ISA/GPU, DeviceAddr/DeviceBacking, LaunchGrid, DenormalGuard y 6 backends.",
            "zh": "运行时 dlopen OS PAL、CPU ISA/GPU SM 探测、DeviceAddr/DeviceBacking、LaunchGrid 与 6 大硬件后端。",
        },
        "rust_crates": ["synop-hal"],
        "py_mods": ["hal"],
        "ts_mods": ["hal"],
        "cpp_headers": ["hal.hpp"],
        "c99_headers": ["synop_c_hal.h"],
        "cs_dirs": ["Hal"],
        "java_pkgs": ["hal"],
        "imports": {
            "rs": "use synop_hal::{enumerate_all_devices, DeviceAddr, DeviceBacking, GpuArchProfile, IsaCapabilityProbe, DenormalGuard};",
            "py": "from synop import hal as sh",
            "ts": 'import { hal } from "@synop-rs/synop";',
            "cpp": '#include "synop/hal.hpp"',
            "cs": "using SynOP.Hal;",
            "java": "import rs.synop.hal.*;",
        },
    },
    {
        "slug": "safety-types",
        "guide_slug": "02-safety-and-numeric-integrity",
        "titles": {
            "en": "03. Safety Typestates & PanicFirewall",
            "ko": "03. 안전성 타입스테이트 · PanicFirewall",
            "fr": "03. Typestates de Sûreté & PanicFirewall",
            "de": "03. Sicherheits-Typestates & PanicFirewall",
            "es": "03. Typestates de Seguridad y PanicFirewall",
            "zh": "03. 数值安全类型状态与 PanicFirewall",
        },
        "descs": {
            "en": "Compile-time NULL/NaN/Inf barriers: FiniteF32..LogProbF32, TypedTensor<Unverified|MaskSafe|Finite>, 4B DeviceNumericStatus, and 1032B TLS ErrorSlot.",
            "ko": "컴파일 타임 NULL·NaN·Inf 차단: FiniteF32~LogProbF32, TypedTensor<Unverified|MaskSafe|Finite>, 4B DeviceNumericStatus, 1032B TLS ErrorSlot.",
            "fr": "Barrières NULL/NaN/Inf : FiniteF32..LogProbF32, TypedTensor<S>, DeviceNumericStatus et ErrorSlot 1032o.",
            "de": "NULL/NaN/Inf-Schutz: FiniteF32..LogProbF32, TypedTensor<S>, DeviceNumericStatus und 1032B ErrorSlot.",
            "es": "Barreras NULL/NaN/Inf: FiniteF32..LogProbF32, TypedTensor<S>, DeviceNumericStatus y ErrorSlot 1032B.",
            "zh": "编译期 NULL/NaN/Inf 防护：FiniteF32~LogProbF32、TypedTensor<S>、4B 数值锁存器与 1032B TLS ErrorSlot。",
        },
        "rust_crates": ["synop-ffi"],
        "py_mods": [],
        "ts_mods": [],
        "cpp_headers": ["safety.hpp", "expected.hpp"],
        "c99_headers": ["synop_c.h"],
        "cs_dirs": ["Safety", "Core"],
        "java_pkgs": ["safety"],
        "go_files": ["cgo.go", "errors.go", "safety.go"],
        "imports": {
            "rs": "use synop_dtype::{FiniteF32, PositiveF32, UnitIntervalF32, LogProbF32};\nuse synop_compute::typed_tensor::{TypedTensor, DeviceNumericStatus};",
            "py": "from synop import dtype as sd, compute as sc",
            "ts": 'import { dtype, compute } from "@synop-rs/synop";',
            "cpp": '#include "synop/safety.hpp"\n#include "synop/expected.hpp"',
            "cs": "using SynOP.Safety;\nusing SynOP.Core;",
            "java": "import rs.synop.safety.*;\nimport rs.synop.SynopRuntime;",
            "go": 'import "github.com/synop-rs/SynOP/go/synop" // FiniteTensor, MaskSafeTensor, Error',
        },
    },
    {
        "slug": "dtype-opschema",
        "guide_slug": "03-core-stack-compute-nn-domains",
        "titles": {
            "en": "04. DTypes (33), Quantization (26) & OpSchema",
            "ko": "04. DType(33) · 양자화(26) · OpSchema(63)",
            "fr": "04. DTypes (33), Quantification (26) & OpSchema",
            "de": "04. DTypes (33), Quantisierung (26) & OpSchema",
            "es": "04. DTypes (33), Cuantización (26) y OpSchema",
            "zh": "04. 数据类型 (33)、量化 (26) 与 OpSchema",
        },
        "descs": {
            "en": "33 ScalarDTypes, 9 FP8 formats, 26 GGUF/NF4/MXFP4 quantization codecs, PhiloxRng keyed determinism, and 63 canonical SSOT core op descriptors.",
            "ko": "33종 ScalarDType, 9종 FP8, 26종 GGUF/NF4/MXFP4 양자화 코덱, 키 기반 PhiloxRng 결정론 난수, 63종 SSOT 코어 연산자 스키마.",
            "fr": "33 ScalarDTypes, 9 FP8, 26 codecs de quantification, PhiloxRng et 63 descripteurs SSOT.",
            "de": "33 ScalarDTypes, 9 FP8, 26 Quantisierungs-Codecs, PhiloxRng und 63 SSOT-Op-Deskriptoren.",
            "es": "33 ScalarDTypes, 9 FP8, 26 códecs de cuantización, PhiloxRng y 63 descriptores SSOT.",
            "zh": "33 种 ScalarDType、9 种 FP8、26 种量化编解码器、PhiloxRng 与 63 种 SSOT 核心算子描述。",
        },
        "rust_crates": ["synop-dtype", "synop-opschema"],
        "py_mods": ["dtype", "opschema"],
        "ts_mods": ["dtype", "opschema"],
        "cpp_headers": ["dtype.hpp", "opschema.hpp"],
        "c99_headers": ["synop_c_foundation.h"],
        "cs_dirs": ["Foundation"],
        "java_pkgs": ["foundation"],
        "imports": {
            "rs": "use synop_dtype::{ScalarDType, QuantScheme, PhiloxRng, RngDomain};\nuse synop_opschema::{OpCode, OpDescriptor};",
            "py": "from synop import dtype as sd, opschema as so",
            "ts": 'import { dtype, opschema } from "@synop-rs/synop";',
            "cpp": '#include "synop/dtype.hpp"\n#include "synop/opschema.hpp"',
            "cs": "using SynOP.Foundation;",
            "java": "import rs.synop.foundation.*;",
        },
    },
    {
        "slug": "tensor-compute",
        "guide_slug": "03-core-stack-compute-nn-domains",
        "titles": {
            "en": "05. Tensors, Math, Attention & Linalg (torch)",
            "ko": "05. 텐서 · 연산 · 어텐션 · 선형대수 (torch)",
            "fr": "05. Tenseurs, Maths, Attention & Algèbre (torch)",
            "de": "05. Tensoren, Mathe, Attention & Linalg (torch)",
            "es": "05. Tensores, Mates, Atención y Linalg (torch)",
            "zh": "05. 张量、数学、注意力与线代 (对应 torch)",
        },
        "descs": {
            "en": "DenseTensor creation, shape ops, elementwise math, fused norms, FlashAttention/SDPA, RoPE, losses, linear algebra (SVD/LU/QR) & sparse matrices.",
            "ko": "DenseTensor 생성, 형상 변환, 요소별 연산, 융합 정규화, FlashAttention/SDPA, RoPE, 손실 함수, SVD/LU/QR 선형대수 및 희소 행렬.",
            "fr": "DenseTensor, opérations de forme, maths, normes, FlashAttention/SDPA, RoPE, pertes, linalg et sparse.",
            "de": "DenseTensor, Shape-Ops, Mathe, Normen, FlashAttention/SDPA, RoPE, Losses, Linalg & Sparse.",
            "es": "DenseTensor, forma, matemáticas, normas, FlashAttention/SDPA, RoPE, pérdidas, linalg y dispersas.",
            "zh": "DenseTensor 创建、形状操作、逐元素计算、融合归一化、SDPA、RoPE、损失函数、线代与稀疏矩阵。",
        },
        "rust_crates": ["synop-compute", "synop-tensor"],
        "py_mods": ["compute", "tensor"],
        "ts_mods": ["compute", "tensor", "tensor_core"],
        "cpp_headers": ["compute.hpp", "tensor.hpp", "linalg.hpp"],
        "c99_headers": ["synop_c_compute.h", "synop_c_tensor.h"],
        "cs_dirs": ["Compute", "Linalg"],
        "java_pkgs": ["compute", "tensor"],
        "go_files": ["tensor.go", "compute.go"],
        "imports": {
            "rs": "use synop_compute::{ComputeContext, DenseTensor, ops};\nuse synop_tensor::{CsrMatrix, einsum};",
            "py": "from synop import compute as sc, tensor as st",
            "ts": 'import { compute, tensor } from "@synop-rs/synop";',
            "cpp": '#include "synop/compute.hpp"\n#include "synop/tensor.hpp"\n#include "synop/linalg.hpp"',
            "cs": "using SynOP.Compute;\nusing SynOP.Linalg;",
            "java": "import rs.synop.compute.*;\nimport rs.synop.tensor.*;",
            "go": 'import "github.com/synop-rs/SynOP/go/synop" // Tensor, Fp8ScaledLinear, GgufLinear, GroupInt4Linear',
        },
    },
    {
        "slug": "nn-layers",
        "guide_slug": "03-core-stack-compute-nn-domains",
        "titles": {
            "en": "06. Neural Network & LLM Layers (torch.nn)",
            "ko": "06. 신경망 · LLM · MoE · SSM 레이어 (torch.nn)",
            "fr": "06. Couches NN & LLM (torch.nn)",
            "de": "06. Neuronale Netze & LLM-Layer (torch.nn)",
            "es": "06. Capas Neuronales y LLM (torch.nn)",
            "zh": "06. 神经网络与 LLM 层 (对应 torch.nn)",
        },
        "descs": {
            "en": "Linear, Embedding, RmsNorm, LayerNorm, Conv1d/2d/3d, KV-Cache, LlamaForCausalLM, MoE routers, Mamba SSM, DiT & speculative drafters.",
            "ko": "Linear, Embedding, RmsNorm, LayerNorm, Conv1d/2d/3d, KV 캐시, LlamaForCausalLM, MoE 라우터, Mamba SSM, DiT, 투기적 드래프터.",
            "fr": "Linear, Embedding, RmsNorm, Conv, cache KV, LlamaForCausalLM, MoE, Mamba SSM et DiT.",
            "de": "Linear, Embedding, RmsNorm, Conv, KV-Cache, LlamaForCausalLM, MoE, Mamba SSM und DiT.",
            "es": "Linear, Embedding, RmsNorm, Conv, caché KV, LlamaForCausalLM, MoE, Mamba SSM y DiT.",
            "zh": "Linear、Embedding、RmsNorm、Conv、KV 缓存、LlamaForCausalLM、MoE、Mamba SSM 与 DiT。",
        },
        "rust_crates": ["synop-nn"],
        "py_mods": ["nn"],
        "ts_mods": ["nn"],
        "cpp_headers": ["nn.hpp"],
        "c99_headers": ["synop_c_nn.h"],
        "cs_dirs": ["Nn"],
        "java_pkgs": ["nn"],
        "imports": {
            "rs": "use synop_nn::{Linear, Embedding, RmsNorm, LayerNorm, LlamaForCausalLM, MoeBlock};",
            "py": "from synop import nn as snn",
            "ts": 'import { nn } from "@synop-rs/synop";',
            "cpp": '#include "synop/nn.hpp"',
            "cs": "using SynOP.Nn;",
            "java": "import rs.synop.nn.*;",
        },
    },
    {
        "slug": "domains-multimodal",
        "guide_slug": "03-core-stack-compute-nn-domains",
        "titles": {
            "en": "07. Vision, Audio DSP & 3D Rendering",
            "ko": "07. 비전 · 오디오 DSP · 3DGS / NeRF",
            "fr": "07. Vision, Audio DSP & Rendu 3D",
            "de": "07. Vision, Audio-DSP & 3D-Rendering",
            "es": "07. Visión, Audio DSP y Renderizado 3D",
            "zh": "07. 视觉、音频 DSP 与 3D 渲染",
        },
        "descs": {
            "en": "Computer vision (RoIAlign, GridSample, NMS, GIoU, Swin/ViT), Audio DSP (STFT, Mel, MFCC, Conformer, RVQ), and 3D (3DGS, Instant-NGP NeRF, PointNet++).",
            "ko": "비전(RoIAlign, GridSample, NMS, GIoU, Swin/ViT), 오디오 DSP(STFT, Mel, MFCC, Conformer, RVQ), 3D(3DGS, Instant-NGP NeRF, PointNet++).",
            "fr": "Vision (RoIAlign, NMS, ViT), Audio DSP (STFT, Mel, Conformer) et 3D (3DGS, Instant-NGP NeRF).",
            "de": "Vision (RoIAlign, NMS, ViT), Audio-DSP (STFT, Mel, Conformer) und 3D (3DGS, NeRF).",
            "es": "Visión (RoIAlign, NMS, ViT), Audio DSP (STFT, Mel, Conformer) y 3D (3DGS, NeRF).",
            "zh": "计算机视觉（RoIAlign/NMS/ViT）、音频 DSP（STFT/Mel/Conformer）与 3D（3DGS/NeRF/PointNet++）。",
        },
        "rust_crates": ["synop-vision", "synop-audio", "synop-3d"],
        "py_mods": ["vision", "audio", "three_d"],
        "ts_mods": ["vision", "audio", "three_d"],
        "cpp_headers": ["vision.hpp", "audio.hpp", "three_d.hpp"],
        "c99_headers": ["synop_c_vision.h", "synop_c_audio.h", "synop_c_three_d.h"],
        "cs_dirs": ["Domains"],
        "java_pkgs": ["vision", "audio", "threed"],
        "imports": {
            "rs": "use synop_vision::{roi_align_2d, nms_2d};\nuse synop_audio::{stft_ex, mfcc};\nuse synop_3d::{GaussianSplat3dScene, InstantNgpNerfModel};",
            "py": "from synop import vision as sv, audio as sa, three_d as s3d",
            "ts": 'import { vision, audio, threeD } from "@synop-rs/synop";',
            "cpp": '#include "synop/vision.hpp"\n#include "synop/audio.hpp"\n#include "synop/three_d.hpp"',
            "cs": "using SynOP.Domains;",
            "java": "import rs.synop.vision.*;\nimport rs.synop.audio.*;\nimport rs.synop.threed.*;",
        },
    },
    {
        "slug": "autograd-optim",
        "guide_slug": "03-core-stack-compute-nn-domains",
        "titles": {
            "en": "08. Autograd & 12 Optimizers (torch.optim)",
            "ko": "08. 자동미분 · 12종 옵티마이저 (torch.optim)",
            "fr": "08. Autograd & 12 Optimiseurs (torch.optim)",
            "de": "08. Autograd & 12 Optimizer (torch.optim)",
            "es": "08. Autograd y 12 Optimizadores (torch.optim)",
            "zh": "08. 自动微分与 12 种优化器 (对应 torch.optim)",
        },
        "descs": {
            "en": "Reverse-mode Tape/VJP, affine VerifiedGrads<'a> token, 12 fused optimizers (AdamW, Lion, Muon, Adafactor, SGD...), and AMP GradScaler.",
            "ko": "역방향 모드 Tape/VJP, 아핀 VerifiedGrads<'a> 토큰, 12종 융합 옵티마이저(AdamW, Lion, Muon, Adafactor 등), AMP GradScaler.",
            "fr": "Tape/VJP, jeton affine VerifiedGrads<'a>, 12 optimiseurs fusionnés et AMP GradScaler.",
            "de": "Reverse-Mode Tape/VJP, affines VerifiedGrads<'a>, 12 fusionierte Optimizer und AMP GradScaler.",
            "es": "Tape/VJP inverso, token afín VerifiedGrads<'a>, 12 optimizadores fusionados y AMP GradScaler.",
            "zh": "反向 Tape/VJP、仿射 VerifiedGrads<'a>、12 种融合优化器与混合精度 GradScaler。",
        },
        "rust_crates": ["synop-math"],
        "py_mods": ["autograd"],
        "ts_mods": ["autograd"],
        "cpp_headers": ["autograd.hpp"],
        "c99_headers": ["synop_c_autograd.h"],
        "cs_dirs": ["Autograd"],
        "java_pkgs": ["autograd"],
        "imports": {
            "rs": "use synop_math::{Tape, TrackedTensor, VerifiedGrads, AdamW, Lion, GradScaler};",
            "py": "from synop import autograd as sag",
            "ts": 'import { autograd } from "@synop-rs/synop";',
            "cpp": '#include "synop/autograd.hpp"',
            "cs": "using SynOP.Autograd;",
            "java": "import rs.synop.autograd.*;",
        },
    },
    {
        "slug": "graph-dist-io",
        "guide_slug": "03-core-stack-compute-nn-domains",
        "titles": {
            "en": "09. SSA Graph, Distributed & Checkpoint I/O",
            "ko": "09. 정적 SSA 그래프 · 분산 FSDP · 체크포인트 I/O",
            "fr": "09. Graphe SSA, Distribué & I/O Checkpoints",
            "de": "09. SSA-Graph, Distributed & Checkpoint-I/O",
            "es": "09. Grafo SSA, Distribuido e I/O Checkpoints",
            "zh": "09. SSA 静态图、分布式与权重 I/O",
        },
        "descs": {
            "en": "Static SSA IrGraph compiler passes (DCE/CSE/fusion), runtime NCCL DeviceMesh/DTensor/FSDP ZeRO-3, and zero-pickle Safetensors/GGUF I/O.",
            "ko": "정적 SSA IrGraph 컴파일러 패스(DCE/CSE/융합), 런타임 NCCL DeviceMesh·DTensor·FSDP ZeRO-3, 제로 피클 Safetensors·GGUF 입출력.",
            "fr": "IrGraph SSA (DCE/CSE/fusion), DeviceMesh/FSDP NCCL et lecteurs/écrivains Safetensors/GGUF.",
            "de": "SSA IrGraph (DCE/CSE/Fusion), DeviceMesh/FSDP NCCL und Zero-Pickle Safetensors/GGUF I/O.",
            "es": "IrGraph SSA (DCE/CSE/fusión), DeviceMesh/FSDP NCCL y E/S Safetensors/GGUF sin pickle.",
            "zh": "SSA IrGraph 编译优化、运行时 NCCL DeviceMesh/FSDP 与零 Pickle Safetensors/GGUF 读写。",
        },
        "rust_crates": ["synop-graph", "synop-dist", "synop-io"],
        "py_mods": ["graph", "dist", "io"],
        "ts_mods": ["graph", "dist", "io"],
        "cpp_headers": ["graph.hpp", "dist.hpp", "io.hpp"],
        "c99_headers": ["synop_c_graph.h", "synop_c_dist.h", "synop_c_io.h"],
        "cs_dirs": ["Graph", "Dist", "Io"],
        "java_pkgs": ["graph", "dist", "io"],
        "imports": {
            "rs": "use synop_graph::{IrGraph, GraphBuilder};\nuse synop_dist::{DeviceMesh, DTensor};\nuse synop_io::safetensors;",
            "py": "from synop import graph as sg, dist as sdist, io as sio",
            "ts": 'import { graph, dist, io } from "@synop-rs/synop";',
            "cpp": '#include "synop/graph.hpp"\n#include "synop/dist.hpp"\n#include "synop/io.hpp"',
            "cs": "using SynOP.Graph;\nusing SynOP.Dist;\nusing SynOP.Io;",
            "java": "import rs.synop.graph.*;\nimport rs.synop.dist.*;\nimport rs.synop.io.*;",
        },
    },
    {
        "slug": "model-serve",
        "guide_slug": "04-models-and-serving",
        "titles": {
            "en": "10. Frozen Models & Paged KV Serving",
            "ko": "10. 모델 관리 · 페이징 KV 추론 서빙",
            "fr": "10. Modèles Figés & Serving KV Paginé",
            "de": "10. Modelle & Paged-KV-Serving",
            "es": "10. Modelos y Serving KV Paginado",
            "zh": "10. 冻结模型与分页 KV 推理服务",
        },
        "descs": {
            "en": "WeightBank, CoW StateBank, PrecisionMap, Multi-LoRA AdapterBank, ContinuousBatcher, PagedKvPool, RadixPrefixCache & Speculative Decoding.",
            "ko": "WeightBank, CoW StateBank, PrecisionMap, 멀티 LoRA AdapterBank, 연속 배칭, PagedKvPool, RadixPrefixCache, 투기적 디코딩.",
            "fr": "WeightBank, StateBank CoW, PrecisionMap, AdapterBank, PagedKvPool, RadixPrefixCache & décodage spéculatif.",
            "de": "WeightBank, CoW StateBank, PrecisionMap, AdapterBank, PagedKvPool, RadixPrefixCache & Speculative Decoding.",
            "es": "WeightBank, StateBank CoW, PrecisionMap, AdapterBank, PagedKvPool, RadixPrefixCache y decodificación especulativa.",
            "zh": "WeightBank、CoW StateBank、PrecisionMap、AdapterBank、PagedKvPool、RadixPrefixCache 与投机解码。",
        },
        "rust_crates": ["synop-model", "synop-serve"],
        "py_mods": ["model", "serve"],
        "ts_mods": ["model", "serve"],
        "cpp_headers": ["model.hpp", "serve.hpp"],
        "c99_headers": ["synop_c_model.h", "synop_c_serve.h"],
        "cs_dirs": ["Model", "Serve"],
        "java_pkgs": ["model", "serve"],
        "go_files": ["serve.go"],
        "imports": {
            "rs": "use synop_model::{HfConfig, WeightBank, StateBank, AdapterBank};\nuse synop_serve::{ServingEngine, PagedKvPool, SamplingParams, CandidateSuffixTrie, DecisionRuntime};",
            "py": "from synop import model as sm, serve as ss",
            "ts": 'import { model, serve } from "@synop-rs/synop";',
            "cpp": '#include "synop/model.hpp"\n#include "synop/serve.hpp"',
            "cs": "using SynOP.Model;\nusing SynOP.Serve;",
            "java": "import rs.synop.model.*;\nimport rs.synop.serve.*;",
            "go": 'import "github.com/synop-rs/SynOP/go/synop" // ScoreDecisionCandidates, FitTemperatureNewton, EvaluateEscalationGate',
        },
    },
    {
        "slug": "rl-framework",
        "guide_slug": "05-universal-rl-and-post-training",
        "titles": {
            "en": "11. Universal RL Trainers (23) & RLCD Framework",
            "ko": "11. 범용 강화학습(23종) · RLCD 프레임워크",
            "fr": "11. Entraîneurs RL Universels (23) & Framework",
            "de": "11. Universelle RL-Trainer (23) & Framework",
            "es": "11. Entrenadores RL Universales (23) y Framework",
            "zh": "11. 通用强化学习训练器 (23 种) 与框架",
        },
        "descs": {
            "en": "GRPO, AgenticGRPO, Dr.GRPO, RLOO, PPO, MAPPO, RoboticsChunkPPO, RLCD, DPO, SimPO, OPD, Diffusion/Video/Audio RL, SAC/DQN/DreamerV3 & masked surrogates.",
            "ko": "GRPO, AgenticGRPO, Dr.GRPO, RLOO, PPO, MAPPO, RoboticsChunkPPO, RLCD, DPO, SimPO, OPD, 디퓨전·비디오·오디오 RL, SAC/DQN/DreamerV3 및 마스킹 서로게이트.",
            "fr": "GRPO, AgenticGRPO, RLOO, PPO, MAPPO, RLCD, DPO, SimPO, OPD, RL multimodal/contrôle & surrogats masqués.",
            "de": "GRPO, AgenticGRPO, RLOO, PPO, MAPPO, RLCD, DPO, SimPO, OPD, Multimodal/Control-RL & maskierte Surrogate.",
            "es": "GRPO, AgenticGRPO, RLOO, PPO, MAPPO, RLCD, DPO, SimPO, OPD, RL multimodal/control y sustitutos enmascarados.",
            "zh": "GRPO、AgenticGRPO、RLOO、PPO、MAPPO、RLCD、DPO、SimPO、OPD、多模态/控制 RL 与掩码代理损失。",
        },
        "rust_crates": ["synop-framework"],
        "py_mods": ["framework", "rl"],
        "ts_mods": ["framework", "rl", "rl_trainers"],
        "cpp_headers": ["framework.hpp", "rl.hpp", "rl_trainers.hpp"],
        "c99_headers": ["synop_c_framework.h", "synop_c_rl.h", "synop_c_rl_trainers.h"],
        "cs_dirs": ["Framework", "Rl"],
        "java_pkgs": ["framework", "rl", "rltrainers"],
        "go_files": ["rl.go"],
        "imports": {
            "rs": "use synop_framework::rl::{GrpoTrainer, AgenticGrpoTrainer, MappoTrainer, RoboticsChunkPpoTrainer, PpoTrainer};\nuse synop_framework::{CalibratedDecisionObjective, ProperScoringRule, TrainConfig};",
            "py": "from synop import rl as srl, framework as sfw",
            "ts": 'import { rl, rlTrainers, framework } from "@synop-rs/synop";',
            "cpp": '#include "synop/rl.hpp"\n#include "synop/rl_trainers.hpp"\n#include "synop/framework.hpp"',
            "cs": "using SynOP.Rl;\nusing SynOP.Framework;",
            "java": "import rs.synop.rl.*;\nimport rs.synop.rltrainers.*;\nimport rs.synop.framework.*;",
            "go": 'import "github.com/synop-rs/SynOP/go/synop" // CalibratedDecisionLoss, RlcdReward, PpoClipLossMasked, CispoLossMasked, GspoLossMasked',
        },
    },
    {
        "slug": "diagnostics-inspect",
        "guide_slug": "06-deep-diagnostics-suite",
        "titles": {
            "en": "12. Deep Diagnostics & JacobianLens",
            "ko": "12. 딥 진단 · JacobianLens · 그래디언트 검사",
            "fr": "12. Diagnostics Profonds & JacobianLens",
            "de": "12. Tiefe Diagnose & JacobianLens",
            "es": "12. Diagnóstico Profundo y JacobianLens",
            "zh": "12. 深度诊断与 JacobianLens",
        },
        "descs": {
            "en": "ActiveSessionRegistry (0 ns detached), NormChecker, GradientChecker (Central + Richardson 4th), JacobianLens, Linear CKA & 26-scheme Quant SQNR.",
            "ko": "ActiveSessionRegistry(비활성 시 0 ns), NormChecker, GradientChecker(중심+Richardson 4차), JacobianLens, Linear CKA, 26종 양자화 SQNR.",
            "fr": "ActiveSessionRegistry, NormChecker, GradientChecker (Richardson 4e), JacobianLens, CKA & SQNR.",
            "de": "ActiveSessionRegistry, NormChecker, GradientChecker (Richardson 4.), JacobianLens, CKA & SQNR.",
            "es": "ActiveSessionRegistry, NormChecker, GradientChecker (Richardson 4.º), JacobianLens, CKA y SQNR.",
            "zh": "ActiveSessionRegistry、NormChecker、GradientChecker（Richardson 4 阶）、JacobianLens、CKA 与量化 SQNR。",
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
        "guide_slug": "07-synop-central-hub-transpiler",
        "titles": {
            "en": "13. Central Hub Transpiler (synop-translate)",
            "ko": "13. 중앙 허브 트랜스파일러 (synop-translate)",
            "fr": "13. Transpileur Hub Central (synop-translate)",
            "de": "13. Central-Hub-Transpiler (synop-translate)",
            "es": "13. Transpilador Hub Central (synop-translate)",
            "zh": "13. 中心枢纽转译器 (synop-translate)",
        },
        "descs": {
            "en": "N -> SynOP -> N transpiler across 7 dialects, 11 HF families, DialectVerifier, WeightTranslator, HubOracle & 58-Op AST SourceRewriter.",
            "ko": "7개 방언 양방향 N -> SynOP -> N 변환기, 11개 HF 계열, DialectVerifier, WeightTranslator, HubOracle, 58종 정밀 AST SourceRewriter.",
            "fr": "Transpileur 7 dialectes, 11 familles HF, DialectVerifier, WeightTranslator, HubOracle & 58 ops AST.",
            "de": "7-Dialekt-Transpiler, 11 HF-Familien, DialectVerifier, WeightTranslator, HubOracle & 58 AST-Ops.",
            "es": "Transpilador de 7 dialectos, 11 familias HF, DialectVerifier, WeightTranslator, HubOracle y 58 ops AST.",
            "zh": "7 方言双向转译、11 个 HF 架构家族、DialectVerifier、WeightTranslator、HubOracle 与 58 算子 AST 重写。",
        },
        "rust_crates": ["synop-translate"],
        "py_mods": ["translate"],
        "ts_mods": ["translate"],
        "cpp_headers": ["translate.hpp"],
        "c99_headers": ["synop_c_translate.h"],
        "cs_dirs": ["Translate"],
        "java_pkgs": ["translate"],
        "go_files": ["translate.go"],
        "imports": {
            "rs": "use synop_translate::{SynopTranslationHub, FrameworkDialect, ingest_hf_config_json, RewriteRegistry};",
            "py": "from synop import translate as st",
            "ts": 'import { SynopTranslateHub, translate } from "@synop-rs/synop";',
            "cpp": '#include "synop/translate.hpp"',
            "cs": "using SynOP.Translate;",
            "java": "import rs.synop.translate.SynopTranslate;",
            "go": 'import "github.com/synop-rs/SynOP/go/synop" // IngestHFConfig, TranspileIR, WeaveAll, CertifyModelHub',
        },
    },
]


# ============================================================================
# 3. Detailed Individual CLI Commands & Per-Item PyTorch-Style API Cards
# ============================================================================

CLI_COMMAND_GROUPS: list[dict[str, Any]] = [
    {
        "group_en": "1. Core Rust Safety, Diagnostics & Transpiler Gates",
        "group_ko": "1. Rust 코어 안전성 · 진단 · 트랜스파일러 검증 명령",
        "rows": [
            {
                "target": "Rust",
                "cmd": "CUDA_VISIBLE_DEVICES= cargo test -p synop-compute --lib typed_tensor",
                "en": "Runs compile-time typestate tests for `TypedTensor<Unverified|MaskSafe|Finite>` and verifies zero-byte phantom size and `MaskSafe -> Finite` softmax gates.",
                "ko": "`TypedTensor<Unverified|MaskSafe|Finite>` 컴파일 타임 상태 전이와 0바이트 팬텀 크기, `MaskSafe -> Finite` 소프트맥스 정화 게이트를 검증합니다.",
                "flags": "`CUDA_VISIBLE_DEVICES=` isolates CPU tests from active GPUs.",
            },
            {
                "target": "Rust",
                "cmd": "CUDA_VISIBLE_DEVICES= cargo test -p synop-hal",
                "en": "Verifies Layer-0 OS PAL dynamic loading, CPU ISA detection, MXCSR `DenormalGuard`, `DeviceAddr`/`DeviceBacking` NULL rejection, and `blis_gemm_f32`.",
                "ko": "레이어 0 OS PAL 동적 로딩, CPU ISA 프로브, MXCSR `DenormalGuard`, `DeviceAddr`/`DeviceBacking` NULL 차단 및 `blis_gemm_f32`를 검증합니다.",
                "flags": "Runs on any machine with zero vendor GPU SDKs installed.",
            },
            {
                "target": "Rust",
                "cmd": "CUDA_VISIBLE_DEVICES= cargo test -p synop-inspect",
                "en": "Tests `ActiveSessionRegistry`, `NormChecker`, 4-mode `GradientChecker` (Central + Richardson 4th-order), `JacobianLens`, Linear CKA, and 26-scheme Quant SQNR.",
                "ko": "`ActiveSessionRegistry`, `NormChecker`, 4모드 `GradientChecker`(중심+Richardson 4차), `JacobianLens`, Linear CKA, 26종 양자화 SQNR을 테스트합니다.",
                "flags": "Expected: all tests PASS in < 2s on CPU.",
            },
            {
                "target": "Rust",
                "cmd": 'CUDA_VISIBLE_DEVICES= RUSTFLAGS="-D warnings" cargo test -p synop-translate',
                "en": "Tests Central Hub Canonical IR JSON round-trip, 7-pass `DialectVerifier`, 11 HF families, `WeightTranslator` permutations, `HubOracle`, and 58-op `RewriteRegistry`.",
                "ko": "중앙 허브 Canonical IR JSON 왕복, 7패스 `DialectVerifier`, 11개 HF 계열, `WeightTranslator` 순열, `HubOracle`, 58종 `RewriteRegistry`를 경고 0건 조건으로 검증합니다.",
                "flags": "`RUSTFLAGS=\"-D warnings\"` promotes any compiler warning to a hard error.",
            },
            {
                "target": "Rust",
                "cmd": "CUDA_VISIBLE_DEVICES= cargo test -p synop-ffi",
                "en": "Validates the pure C99 ABI `PanicFirewall`, 1032B `dlclose`-safe `!needs_drop` TLS `ErrorSlot`, and compile-time size assertions for all 179 fixed-layout PODs.",
                "ko": "순수 C99 ABI `PanicFirewall`, 1032B `dlclose` 안전 TLS `ErrorSlot`, 179개 고정 레이아웃 POD 크기 단언을 검증합니다.",
                "flags": "Required before rebuilding C++20, C#/Unity, or Java/KMP bindings.",
            },
            {
                "target": "Rust",
                "cmd": "CUDA_VISIBLE_DEVICES= cargo clippy --workspace --exclude synop-node -- -D warnings",
                "en": "Enforces workspace `clippy.toml` rules including the global ban on `PartialOrd::partial_cmp` (prevents silent NaN sorting corruption).",
                "ko": "워크스페이스 전역 `clippy.toml` 규칙(`PartialOrd::partial_cmp` 금지로 NaN 침묵 정렬 버그 차단)과 경고 제로를 검사합니다.",
                "flags": "Excludes `synop-node` cdylib which requires Node-API linker flags.",
            },
        ],
    },
    {
        "group_en": "2. SSOT 6-Language ABI Codegen (`synop-xtask`)",
        "group_ko": "2. SSOT 6개 언어 ABI 스키마 코드 생성 (`synop-xtask`)",
        "rows": [
            {
                "target": "All 6 Langs",
                "cmd": "CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen",
                "en": "Regenerates deterministic operator tables and ABI headers across `generated/{include,python,ts,csharp,java,kotlin}` from `synop-opschema`.",
                "ko": "`synop-opschema` 단일 진실 공급원으로부터 6개 언어용 헤더와 연산자 테이블(`generated/{include,python,ts,csharp,java,kotlin}`)을 결정론적으로 재생성합니다.",
                "flags": "Run immediately after editing any op in `crates/synop-opschema/`.",
            },
            {
                "target": "All 6 Langs",
                "cmd": "CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check",
                "en": "CI drift gate: exits non-zero if any generated language binding header diverges from `synop-opschema`.",
                "ko": "CI 드리프트 게이트: 6개 언어 생성 파일 중 하나라도 `synop-opschema`와 어긋나면 즉시 실패 코드를 반환합니다.",
                "flags": "Read-only check; writes zero files.",
            },
        ],
    },
    {
        "group_en": "3. Python (`uv` + `maturin` + `pytest`)",
        "group_ko": "3. Python 빌드 및 테스트 (`uv` + `maturin` + `pytest`)",
        "rows": [
            {
                "target": "Python",
                "cmd": "uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python maturin pytest",
                "en": "Creates an isolated, zero-dependency Python 3.11 environment using `uv` with `maturin` (PyO3 builder) and `pytest`.",
                "ko": "`uv`로 외부 ML 의존성이 없는 깨끗한 Python 3.11 가상 환경(`.venv`)을 만들고 `maturin`과 `pytest`를 설치합니다.",
                "flags": "Never use raw `pip` directly inside SynOP workflows; prefer `uv`.",
            },
            {
                "target": "Python",
                "cmd": "CUDA_VISIBLE_DEVICES= .venv/bin/maturin develop --uv",
                "en": "Compiles the Rust PyO3 extension (`synop._core`) in editable mode and installs it into `.venv`.",
                "ko": "Rust PyO3 네이티브 확장(`synop._core`)을 편집 가능 모드로 컴파일해 `.venv`에 설치합니다.",
                "flags": "Pass `--release` for optimized native kernels.",
            },
            {
                "target": "Python",
                "cmd": "CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/",
                "en": "Runs the complete zero-dependency Python test suite covering tensors, NN, serving, RL, diagnostics, and Central Hub transpilation.",
                "ko": "텐서·NN·서빙·RL·진단·트랜스파일러 전반의 무의존성 Python 테스트 스위트를 실행합니다.",
                "flags": "Safe on GPU workstations thanks to `CUDA_VISIBLE_DEVICES=`.",
            },
            {
                "target": "Python + Torch",
                "cmd": "CUDA_VISIBLE_DEVICES= PYTHONPATH=python /path/to/torch-env/bin/python -m pytest -v tests/python/test_translate.py",
                "en": "Runs live numerical equivalence tests comparing PyTorch, HuggingFace `transformers`, and SynOP executions (`max_abs_diff < 1e-5`).",
                "ko": "실제 PyTorch·HuggingFace `transformers`와 SynOP 출력의 실시간 수치 동치성(`max_abs_diff < 1e-5`)을 검증합니다.",
                "flags": "Requires a separate environment containing `torch` and `transformers`.",
            },
        ],
    },
    {
        "group_en": "4. TypeScript / Node.js, C99 / C++20, C# / Unity, UE5 & Java / KMP / Mobile",
        "group_ko": "4. TypeScript · C99/C++20 · C#/Unity · UE5 · Java/KMP/모바일 빌드 및 패키징",
        "rows": [
            {
                "target": "TypeScript",
                "cmd": "(cd ts && npm install) && CUDA_VISIBLE_DEVICES= cargo build -p synop-node && node ts/scripts/stage-native.mjs && (cd ts && CUDA_VISIBLE_DEVICES= npm test)",
                "en": "Builds the Node-API v9 native addon (`synop_node.node`), syncs `_opschema_generated.ts`, compiles strict `tsc`, and runs the `node:test` suite.",
                "ko": "Node-API v9 네이티브 애드온(`synop_node.node`)을 빌드·스테이징하고 엄격 `tsc` 및 `node:test`를 실행합니다.",
                "flags": "Requires Node.js >= 20.0 (ESM + TC39 `using`). Pass `SYNOP_PROFILE=release` for release.",
            },
            {
                "target": "C99 / C++20",
                "cmd": "CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi && CUDA_VISIBLE_DEVICES= cmake -S cpp -B cpp/build && CUDA_VISIBLE_DEVICES= cmake --build cpp/build -j && CUDA_VISIBLE_DEVICES= ctest --test-dir cpp/build --output-on-failure -V",
                "en": "Compiles `libsynop_ffi`, runs C99 `-pedantic`, C++20 `-fno-exceptions -fno-rtti`, and Unreal Engine 5 macro-pollution tests via `ctest`.",
                "ko": "`libsynop_ffi`를 빌드한 뒤 C99 `-pedantic`, C++20 `-fno-exceptions -fno-rtti`, UE5 매크로 오염 방지 테스트를 `ctest`로 검증합니다.",
                "flags": "Pass `-DSYNOP_FFI_LIB_DIR=$PWD/target/release` to link against release build.",
            },
            {
                "target": "Unreal Engine 5",
                "cmd": "CUDA_VISIBLE_DEVICES= ./scripts/pack_unreal_plugin.sh",
                "en": "Validates `SynOP.uplugin` (UE 5.3+), builds release `libsynop_ffi`, and stages headers + `synop_abi.h` + binaries into `unreal/Plugins/SynOP/`.",
                "ko": "`SynOP.uplugin`(UE 5.3+)을 검증하고 릴리스 `libsynop_ffi`와 C++20 헤더를 `unreal/Plugins/SynOP/`에 패키징합니다.",
                "flags": "Optional flags: `--debug`, `--skip-rust`.",
            },
            {
                "target": "C# / Unity UPM",
                "cmd": "CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln && CUDA_VISIBLE_DEVICES= ./scripts/pack_unity_upm.sh",
                "en": "Tests `netstandard2.1` + `net8.0` + `Unsafe.SizeOf` POD checks, validates `.asmdef` layout, and packages Unity UPM `unity/Packages/com.synop.runtime/`.",
                "ko": "`netstandard2.1`/`net8.0` 및 `Unsafe.SizeOf` POD 크기 검증을 실행하고 `.asmdef` 충돌 검사 후 Unity UPM 패키지를 생성합니다.",
                "flags": "Optional flags: `--debug`, `--skip-rust`, `--skip-dotnet`.",
            },
            {
                "target": "Java 23 / KMP",
                "cmd": "CUDA_VISIBLE_DEVICES= gradle -p jvm :synop-java:test :synop-kmp:jvmTest",
                "en": "Runs JDK 23 Panama FFM (zero-JNI) and Kotlin Multiplatform JVM parity tests against `libsynop_ffi`.",
                "ko": "JDK 23 Panama FFM(제로 JNI)과 Kotlin Multiplatform JVM 패리티 테스트를 실행합니다.",
                "flags": "Requires JDK 23 active on `PATH` and `libsynop_ffi` built.",
            },
            {
                "target": "Go (cgo)",
                "cmd": "CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi && (cd go && CUDA_VISIBLE_DEVICES= go test -v ./...)",
                "en": "Builds `libsynop_ffi` and runs the Go 1.22+ cgo test suite (`go/synop`) covering RAII handles, `FiniteTensor`/`MaskSafeTensor`, quantized compute, calibrated decisions, RLCD, and `synop-translate`.",
                "ko": "`libsynop_ffi`를 빌드한 뒤 RAII 핸들, `FiniteTensor`/`MaskSafeTensor`, 양자화 연산, 보정 결정, RLCD 및 트랜스파일러 Go cgo 테스트를 실행합니다.",
                "flags": "Requires Go 1.22+ with `CGO_ENABLED=1` and a C99 compiler.",
            },
            {
                "target": "Android / iOS",
                "cmd": "CUDA_VISIBLE_DEVICES= ./scripts/pack_android_aar.sh && ./scripts/pack_ios_xcframework.sh",
                "en": "Cross-compiles Android `jniLibs` AAR via `cargo-ndk` (requires `ANDROID_NDK_HOME`) and macOS/Xcode `SynOPFFI.xcframework` for iOS arm64 + simulator.",
                "ko": "`cargo-ndk`로 Android `jniLibs` AAR을, macOS/Xcode 환경에서 iOS 실기기+시뮬레이터용 `SynOPFFI.xcframework`를 패키징합니다.",
                "flags": "Run `pack_ios_xcframework.sh` on macOS with Xcode installed.",
            },
            {
                "target": "Docs Portal",
                "cmd": "CUDA_VISIBLE_DEVICES= python3 scripts/build_docs.py --verify",
                "en": "Rebuilds all 6 localized portals, 13 API reference categories, inline SVG diagrams, `llms.txt`, `llms-full.txt`, and verifies links + XML SVGs.",
                "ko": "6개 언어 문서 사이트, 13개 API 레퍼런스 카테고리, 인라인 SVG 도표, `llms.txt`·`llms-full.txt`를 빌드하고 링크·XML을 검증합니다.",
                "flags": "Zero external Python packages required (stdlib only).",
            },
        ],
    },
]


# Detailed Per-Command Cards for all 12 API categories (every entry is ONE focused command/type!)
# Entry keys: name, kind, pytorch, sig, en, ko, params_en, params_ko, calls={rs,py,ts,cpp,cs,java}, example
API_CARDS: dict[str, list[dict[str, Any]]] = {
    "hal-hardware": [
        {
            "sub_en": "1. Hardware Discovery & Architecture Probes",
            "sub_ko": "1. 하드웨어 탐색 및 아키텍처 프로브",
            "entries": [
                {
                    "name": "enumerate_all_devices",
                    "kind": "function",
                    "pytorch": "torch.cuda.device_count()",
                    "sig": "enumerate_all_devices() -> Vec<DeviceCapabilitiesSummary>",
                    "en": "Always registers the local CPU device first, then dynamically probes CUDA, ROCm, Metal, Vulkan, TPU/PJRT, and registered OOT/NPU plugins via `OsPal` (`dlopen`). Never crashes if no GPU driver is installed.",
                    "ko": "항상 로컬 CPU 디바이스를 먼저 등록한 뒤 `OsPal`(`dlopen`)으로 CUDA·ROCm·Metal·Vulkan·TPU/PJRT 및 OOT/NPU 플러그인을 동적 탐색합니다. GPU 드라이버가 없어도 프로세스가 크래시하지 않고 CPU로 안전 폴백합니다.",
                    "params_en": "Returns a list of `DeviceInfo` / `DeviceCapabilitiesSummary` descriptors containing backend kind, memory capacity, and compute flags.",
                    "params_ko": "반환값: 백엔드 종류, 메모리 용량, 연산 기능 플래그가 담긴 `DeviceInfo` 목록.",
                    "calls": {"rs": "synop_hal::enumerate_all_devices()", "py": "sh.enumerate_devices()", "ts": "hal.enumerateDevices()", "cpp": "synop::hal::enumerate_devices()", "cs": "HalRuntime.EnumerateDevices()", "java": "HalRuntime.enumerateDevices()"},
                    "example": "from synop import hal as sh\nfor dev in sh.enumerate_devices():\n    print(dev)",
                },
                {
                    "name": "probe_cpu_isa",
                    "kind": "function",
                    "pytorch": "torch.__config__.show()",
                    "sig": "probe_cpu_isa() -> CpuIsaInfo",
                    "en": "Inspects runtime CPU vector instruction sets (AVX2, FMA, F16C, AVX-512, AMX, ARM NEON) so `synop-hal::cpu` dispatches optimal SIMD microkernels without illegal-instruction crashes on older CPUs.",
                    "ko": "실행 시점의 CPU 벡터 명령어 집합(AVX2, FMA, F16C, AVX-512, AMX, ARM NEON)을 조회합니다. 구형 CPU에서 불법 명령어 크래시 없이 최적의 SIMD 마이크로커널을 선택하는 기준이 됩니다.",
                    "params_en": "Returns `CpuIsaInfo` with boolean flags (`has_avx2`, `has_fma`, `has_f16c`, `level`).",
                    "params_ko": "반환값: `has_avx2`, `has_fma`, `has_f16c`, `level` 필드를 포함한 `CpuIsaInfo`.",
                    "calls": {"rs": "IsaCapabilityProbe::probe()", "py": "sh.probe_cpu_isa()", "ts": "hal.probeCpuIsa()", "cpp": "synop::hal::probe_cpu_isa()", "cs": "HalRuntime.ProbeCpuIsa()", "java": "HalRuntime.probeCpuIsa()"},
                    "example": "from synop import hal as sh\nprint(sh.probe_cpu_isa())",
                },
                {
                    "name": "GpuArchProfile::from_sm",
                    "kind": "type / method",
                    "pytorch": "torch.cuda.get_device_capability()",
                    "sig": "GpuArchProfile::from_sm(major: u32, minor: u32) -> GpuArchProfile",
                    "en": "Maps an NVIDIA Compute Capability `(major, minor)` (e.g. `(8, 9)` for Ada, `(9, 0)` for Hopper, `(10, 0)` for Blackwell) to supported FlashAttention generation (`FA1`..`FA4`), FP8 Tensor Core availability, and shared-memory limits.",
                    "ko": "NVIDIA SM 버전 `(major, minor)`(예: Ada `(8, 9)`, Hopper `(9, 0)`, Blackwell `(10, 0)`)을 지원 FlashAttention 세대(`FA1`..`FA4`), FP8 Tensor Core 지원 여부, 공유 메모리 한도에 매핑합니다.",
                    "params_en": "`major`: SM major version; `minor`: SM minor version.",
                    "params_ko": "`major`: SM 메이저 버전, `minor`: SM 마이너 버전.",
                    "calls": {"rs": "GpuArchProfile::from_sm(8, 9)", "py": "sh.GpuArchProfile.from_sm(8, 9)", "ts": "hal.gpuProfileFromSm(8, 9)", "cpp": "synop::hal::gpu_profile_from_sm(8, 9)", "cs": "HalRuntime.GpuProfileFromSm(8, 9)", "java": "HalRuntime.gpuProfileFromSm(8, 9)"},
                    "example": "from synop import hal as sh\nada = sh.GpuArchProfile.from_sm(8, 9)\nprint(ada, sh.resolve_nvrtc_target(8, 9, 12, 8))",
                },
            ],
        },
        {
            "sub_en": "2. Non-Null Device Memory, Fork Safety & CPU Microkernels",
            "sub_ko": "2. 논널 디바이스 메모리 · 포크 안전성 · CPU 커널",
            "entries": [
                {
                    "name": "DeviceBacking::from_raw",
                    "kind": "type / method",
                    "pytorch": "tensor.data_ptr() (raw u64)",
                    "sig": "DeviceBacking::from_raw(raw_ptr: u64, byte_len: usize, op: &str) -> HalResult<DeviceBacking>",
                    "en": "Layer-0 physical NULL barrier. Returns `Ok(DeviceBacking::Empty)` when `byte_len == 0`, `Ok(DeviceBacking::Allocated { addr: DeviceAddr(NonZeroU64), len })` when both are non-zero, and immediately fails with `Err(HalError::NullPointer)` if `raw_ptr == 0 && byte_len > 0`.",
                    "ko": "레이어 0의 물리적 NULL 차단 관문입니다. `byte_len == 0`이면 주소 필드 자체가 없는 `Empty`, 둘 다 0이 아니면 `NonZeroU64` 기반 `Allocated`를 반환하며, `raw_ptr == 0 && byte_len > 0`이면 즉시 `Err(HalError::NullPointer)`를 반환합니다.",
                    "params_en": "`raw_ptr`: raw device address; `byte_len`: allocation size in bytes; `op`: caller label for error diagnostics.",
                    "params_ko": "`raw_ptr`: 원시 디바이스 주소, `byte_len`: 바이트 길이, `op`: 오류 보고용 연산명.",
                    "calls": {"rs": "DeviceBacking::from_raw(ptr, len, \"op\")?", "py": "Managed internally by DenseTensor", "ts": "Managed internally by DenseTensor", "cpp": "synop::DeviceAddr::try_new(ptr)", "cs": "DeviceAddr.TryNew(ptr)", "java": "DeviceAddr.tryNew(ptr)"},
                    "example": "let backing = synop_hal::DeviceBacking::from_raw(0, 0, \"empty_view\")?;\nassert!(synop_hal::DeviceBacking::from_raw(0, 4096, \"bad\").is_err());",
                },
                {
                    "name": "DenormalGuard / blis_gemm_f32",
                    "kind": "function / guard",
                    "pytorch": "torch.set_flush_denormal(True)",
                    "sig": "blis_gemm_f32(a: &[f32], b: &[f32], c: &mut [f32], m, n, k)",
                    "en": "`DenormalGuard` sets MXCSR FTZ/DAZ bits via RAII to prevent 100x subnormal CPU stalls and restores register state on drop. `blis_gemm_f32` executes cache-blocked multi-core 6x16 AVX2+FMA matrix multiplication.",
                    "ko": "`DenormalGuard`는 RAII로 MXCSR FTZ/DAZ 비트를 설정해 비정규 부동소수점 100배 감속을 차단하고 스코프 종료 시 원상 복구합니다. `blis_gemm_f32`는 캐시 블로킹 기반 6x16 AVX2+FMA 멀티코어 행렬 곱셈을 수행합니다.",
                    "params_en": "`a` `[m, k]`, `b` `[k, n]`, output `c` `[m, n]` in row-major FP32.",
                    "params_ko": "행 우선 FP32 입력 `a` `[m, k]`, `b` `[k, n]`, 출력 `c` `[m, n]`.",
                    "calls": {"rs": "synop_hal::blis_gemm_f32(...)", "py": "sh.blis_gemm_f32(...) / sh.verify_denormal_guard()", "ts": "hal.blisGemmF32(...)", "cpp": "synop::hal::blis_gemm_f32(...)", "cs": "HalRuntime.BlisGemmF32(...)", "java": "HalRuntime.blisGemmF32(...)"},
                    "example": "from synop import hal as sh\nassert sh.verify_denormal_guard() is True",
                },
            ],
        },
    ],
    "safety-types": [
        {
            "sub_en": "1. Domain Scalar Newtypes & Zero-Byte Typestates",
            "sub_ko": "1. 도메인 스칼라 뉴타입 및 0바이트 타입스테이트",
            "entries": [
                {
                    "name": "FiniteF32 / PositiveF32 / UnitIntervalF32 / LogProbF32",
                    "kind": "type",
                    "pytorch": "Raw float (no runtime domain check)",
                    "sig": "FiniteF32::try_new(v: f32) -> Result<FiniteF32, DomainScalarError>",
                    "en": "`#[repr(transparent)]` 4-byte scalar types that validate domain constraints once at construction: `FiniteF32` rejects NaN/Inf (`Ord + Eq + Hash`), `PositiveF32` requires `v > 0` (`eps`, `lr`, `temperature`), `UnitIntervalF32` requires `0 <= v <= 1` (`dropout`), and `LogProbF32` requires finite `v <= 0`.",
                    "ko": "생성 시점에 단 한 번 도메인 조건을 검증하는 `#[repr(transparent)]` 4바이트 스칼라입니다. `FiniteF32`(NaN/Inf 거부 + 완전 전순서 `Ord`), `PositiveF32`(`v > 0`, `eps`/`lr`), `UnitIntervalF32`(`0 <= v <= 1`, 드롭아웃), `LogProbF32`(유한 `v <= 0`)를 강제합니다.",
                    "params_en": "`v`: raw IEEE-754 `f32`. Zero runtime overhead after construction.",
                    "params_ko": "`v`: 원시 `f32` 값. 생성 이후 핫패스 추가 비용 0바이트.",
                    "calls": {"rs": "PositiveF32::try_new(1e-5)?", "py": "sd.PositiveF32(1e-5)", "ts": "dtype.positiveF32(1e-5)", "cpp": "synop::PositiveF32::try_new(1e-5f)", "cs": "PositiveF32.TryNew(1e-5f)", "java": "PositiveF32.tryNew(1e-5f)"},
                    "example": "let eps = synop_dtype::PositiveF32::try_new(1e-6)?;\nassert!(synop_dtype::PositiveF32::try_new(0.0).is_err());",
                },
                {
                    "name": "TypedTensor<Unverified | MaskSafe | Finite>",
                    "kind": "type",
                    "pytorch": "torch.isfinite(x).all() (manual)",
                    "sig": "try_into_finite() -> Result<TypedTensor<Finite>, NonFiniteError>",
                    "en": "Zero-byte compile-time typestate wrapper around `DenseTensor`. Causal attention masks transition `Finite -> MaskSafe` (allowing `-Inf` only), and `softmax_mask_safe()` purifies `MaskSafe -> Finite`. Passing `MaskSafe` directly to `Linear` or `matmul` is a compile-time error.",
                    "ko": "`DenseTensor`를 감싸는 0바이트 컴파일 타임 타입스테이트입니다. 인과 마스크는 `Finite -> MaskSafe`(`-Inf`만 허용)로 전이시키며 `softmax_mask_safe()`가 `MaskSafe -> Finite`로 정화합니다. `MaskSafe` 텐서를 `Linear`나 `matmul`에 직접 넘기면 컴파일 자체가 거부됩니다.",
                    "params_en": "States: `Unverified` (external I/O), `MaskSafe` (finite or `-Inf`, no `NaN`/`+Inf`), `Finite` (strictly finite).",
                    "params_ko": "상태: `Unverified`(외부 입력), `MaskSafe`(유한 또는 `-Inf`), `Finite`(완전 유한).",
                    "calls": {"rs": "x.try_into_finite()?.apply_additive_mask(&m)?.softmax_mask_safe()?", "py": "sc.softmax(logits, dim=-1)", "ts": "compute.softmax(logits, -1)", "cpp": "fin.apply_additive_mask(m)->softmax_mask_safe()", "cs": "fin.ApplyAdditiveMask(m).SoftmaxMaskSafe()", "java": "fin.applyAdditiveMask(m).softmaxMaskSafe()"},
                    "example": "let probs = logits.try_into_finite()?.apply_additive_mask(&mask)?.softmax_mask_safe()?;",
                },
                {
                    "name": "synop_last_error_code / synop_last_error_utf8",
                    "kind": "function",
                    "pytorch": "Python traceback",
                    "sig": "synop_last_error_code() -> SynopStatus; synop_last_error_utf8(&mut len) -> *const u8",
                    "en": "Reads the thread-local 1032-byte `ErrorSlot` (`Copy + !needs_drop`, zero heap allocation, safe across `dlclose`/`FreeLibrary`). Every `extern \"C\"` entry runs inside `ffi_guard` (`PanicFirewall`) so Rust panics never unwind across FFI.",
                    "ko": "힙 할당이 없고 `!needs_drop`이라 `dlclose`/`FreeLibrary` 언로드에도 안전한 1032B 스레드 로컬 `ErrorSlot`을 조회합니다. 모든 `extern \"C\"` 진입점은 `PanicFirewall` 내부에서 실행되어 FFI UB를 원천 차단합니다.",
                    "params_en": "Status codes: `0=OK`, `1=NULL_POINTER`, `2=INVALID_ARG`, `3=NON_FINITE`, `4=OUT_OF_DOMAIN`, `5=COMPUTE`, `6=RL`, `255=PANIC`.",
                    "params_ko": "상태 코드: `0=OK`, `1=NULL_POINTER`, `2=INVALID_ARG`, `3=NON_FINITE`, `4=OUT_OF_DOMAIN`, `5=COMPUTE`, `6=RL`, `255=PANIC`.",
                    "calls": {"rs": "synop_ffi::synop_last_error_code()", "py": "Raised as Python Exception", "ts": "Thrown as JS Error", "cpp": "synop::last_error_code()", "cs": "SynopSafety.LastErrorCode()", "java": "SynopRuntime.lastErrorCode()"},
                    "example": "if (synop::last_error_code() != SYNOP_OK) { std::puts(synop::last_error_message().c_str()); }",
                },
            ],
        },
    ],
    "dtype-opschema": [
        {
            "sub_en": "1. Scalar DTypes, Quantization Codecs & Keyed PRNG",
            "sub_ko": "1. 33종 DType · 26종 양자화 코덱 · 키 기반 PhiloxRng",
            "entries": [
                {
                    "name": "ScalarDType & QuantScheme",
                    "kind": "type",
                    "pytorch": "torch.dtype / torch.float8_e4m3fn",
                    "sig": "ScalarDType (33 variants) / QuantScheme (26 variants)",
                    "en": "Defines 33 scalar formats (F64/F32/F16/BF16, 9 FP8 formats, INT4..INT64, complex32..256, BitPacked1) and 26 block-quantization schemes (GGUF Q4_0/Q4_K/Q6_K/Q8_0, NF4, MXFP4, AWQ, GPTQ).",
                    "ko": "33종 스칼라 포맷(F64~BF16, FP8 9종, 정수, 복소수, 1비트 패킹)과 26종 블록 양자화 방식(GGUF Q4_0/Q4_K/Q6_K/Q8_0, NF4, MXFP4 등)을 `#![no_std]`로 정의합니다.",
                    "params_en": "Use `classify_cast(src, dst)` to check lossless vs narrowing conversions before casting.",
                    "params_ko": "`classify_cast(src, dst)`로 캐스팅 전 무손실/축소 변환 여부를 사전 검사할 수 있습니다.",
                    "calls": {"rs": "ScalarDType::BF16 / QuantScheme::Q4K", "py": "sd.DType.bf16 / sd.QuantScheme.Q4K", "ts": "dtype.allDTypeNames() / dtype.classifyCast(...)", "cpp": "synop::dtype::classify_cast(...)", "cs": "ScalarDType.BF16 / QuantScheme.Q4K", "java": "ScalarDType.BF16 / QuantScheme.Q4K"},
                    "example": "from synop import dtype as sd\nprint(sd.classify_cast(sd.DType.f32, sd.DType.bf16))",
                },
                {
                    "name": "PhiloxRng::from_seed / split",
                    "kind": "type",
                    "pytorch": "torch.Generator().manual_seed(seed)",
                    "sig": "PhiloxRng::from_seed(seed: u64, domain: RngDomain) -> PhiloxRng",
                    "en": "Counter-based Philox 4x32-10 PRNG with explicit domain separation (`13 RngDomains`: Init, Dropout, Sampling, Rollout, etc.). Eliminates global mutable RNG drift so CPU and GPU produce bit-identical sequences regardless of call order.",
                    "ko": "전역 가변 RNG 상태를 제거한 카운터 기반 Philox 4x32-10 난수 생성기입니다. 13개 `RngDomain`(Init, Dropout, Sampling, Rollout 등)을 분리해 호출 순서가 바뀌거나 디바이스가 달라도 비트 단위 동일 시퀀스를 보장합니다.",
                    "params_en": "`seed`: 64-bit root seed; `domain`: `RngDomain` enum tag preventing stream collisions.",
                    "params_ko": "`seed`: 64비트 루트 시드, `domain`: 스트림 충돌을 막는 `RngDomain` 태그.",
                    "calls": {"rs": "PhiloxRng::from_seed(42, RngDomain::Sampling)", "py": "sd.PhiloxRng(42)", "ts": "new dtype.PhiloxRng(42n)", "cpp": "synop::PhiloxRng::from_seed(42)", "cs": "new PhiloxRng(42UL)", "java": "PhiloxRng.fromSeed(42L)"},
                    "example": "from synop import dtype as sd\nrng = sd.PhiloxRng(42)\nprint(rng)",
                },
            ],
        },
    ],
    "tensor-compute": [
        {
            "sub_en": "1. Tensor Creation, Shape & Selection",
            "sub_ko": "1. 텐서 생성 · 형상 변환 · 조건 선택",
            "entries": [
                {
                    "name": "DenseTensor / Tensor",
                    "kind": "type",
                    "pytorch": "torch.tensor(data, dtype=...)",
                    "sig": "DenseTensor::from_slice_f32(&ctx, data, shape) -> ComputeResult<DenseTensor>",
                    "en": "Allocates a contiguous native Rust tensor backed by `CachingAllocator` (power-of-two pool) and `DeviceBacking`. Supports zero-copy host/device views and deterministic cleanup.",
                    "ko": "2의 거듭제곱 캐싱 할당기(`CachingAllocator`)와 논널 `DeviceBacking` 위에 연속 메모리 텐서를 할당합니다. 결정론적 해제와 제로 카피 뷰를 지원합니다.",
                    "params_en": "`data`: flat float/int slice; `shape`: dimension sizes whose product equals `data.len()`.",
                    "params_ko": "`data`: 1차원 평탄 데이터 배열, `shape`: 곱이 데이터 길이와 일치하는 형상 튜플.",
                    "calls": {"rs": "DenseTensor::from_slice_f32(&ctx, &vals, &[2, 4])?", "py": "st.Tensor.from_list(vals, [2, 4])", "ts": "compute.DenseTensor.fromF32(vals, [2, 4])", "cpp": "synop::DenseTensor::from_f32(vals, {2, 4})", "cs": "DenseTensor.FromF32(vals, new[]{2, 4})", "java": "DenseTensor.fromF32(vals, new long[]{2, 4})"},
                    "example": "from synop import tensor as st\nx = st.Tensor.from_list([1.0, 2.0, 3.0, 4.0], [2, 2])",
                },
                {
                    "name": "cat_dim / stack_dim / slice_dim / permute_nd",
                    "kind": "function",
                    "pytorch": "torch.cat / torch.stack / x.permute",
                    "sig": "cat_dim(tensors, dim: isize) -> DenseTensor",
                    "en": "Concatenates, stacks, slices, or permutes N-dimensional tensors. Supports Python-style negative dimensions (`dim=-1` automatically resolves to `rank - 1` via `resolve_py_dim`).",
                    "ko": "다차원 텐서를 지정 축으로 연결(`cat_dim`), 새 축으로 쌓기(`stack_dim`), 슬라이싱(`slice_dim`), 축 재배열(`permute_nd`)합니다. Python 스타일 음수 축(`dim=-1`)을 자동 정규화합니다.",
                    "params_en": "`tensors`: sequence of tensors with matching non-concat dims; `dim`: axis in `[-rank, rank)`.",
                    "params_ko": "`tensors`: 입력 텐서 목록, `dim`: `[-rank, rank)` 범위의 축 인덱스.",
                    "calls": {"rs": "ops::cat_dim(&ctx, &[&a, &b], -1)?", "py": "sc.cat_dim([a, b], dim=-1)", "ts": "compute.catDim([a, b], -1)", "cpp": "synop::compute::cat_dim({a, b}, -1)", "cs": "ComputeOps.CatDim(arr, -1)", "java": "ComputeOps.catDim(arr, -1)"},
                    "example": "from synop import compute as sc\ny = sc.cat_dim([h, x], dim=-1)",
                },
            ],
        },
        {
            "sub_en": "2. Matrix Multiplication, Attention, Normalization & Activations",
            "sub_ko": "2. 행렬 곱셈 · 어텐션 · 정규화 · 활성화 함수",
            "entries": [
                {
                    "name": "matmul / quant_matmul",
                    "kind": "function",
                    "pytorch": "torch.matmul(a, b) / a @ b",
                    "sig": "matmul(a: &DenseTensor, b: &DenseTensor) -> ComputeResult<DenseTensor>",
                    "en": "Batched matrix multiplication dispatching to AVX2+FMA 6x16 BLIS GEMM on CPU or `cuBLASLt` on CUDA. `quant_matmul` fuses dequantization with GEMV/GEMM for 26 quantized formats (FP8, Q4_K, NF4, MXFP4).",
                    "ko": "배치 행렬 곱셈을 수행합니다. CPU에서는 AVX2+FMA 6x16 BLIS GEMM으로, CUDA에서는 `cuBLASLt`로 디스패치되며, `quant_matmul`은 26종 양자화 포맷의 역양자화와 곱셈을 단일 커널로 융합합니다.",
                    "params_en": "`a`: `[..., M, K]`, `b`: `[..., K, N]`; returns `[..., M, N]`.",
                    "params_ko": "`a`: `[..., M, K]`, `b`: `[..., K, N]`, 반환: `[..., M, N]`.",
                    "calls": {"rs": "ops::matmul(&ctx, &a, &b)?", "py": "sc.matmul(a, b)", "ts": "compute.matmul(a, b)", "cpp": "synop::compute::matmul(a, b)", "cs": "ComputeOps.Matmul(a, b)", "java": "ComputeOps.matmul(a, b)"},
                    "example": "from synop import compute as sc\ny = sc.matmul(x, w)",
                },
                {
                    "name": "sdpa / rope",
                    "kind": "function",
                    "pytorch": "F.scaled_dot_product_attention",
                    "sig": "sdpa(q, k, v, mask=None, is_causal=False, scale=None) -> DenseTensor",
                    "en": "FlashAttention-style tiled scaled dot-product attention with GQA/MQA head broadcast and `MaskSafe` causal masking. Pair with `rope(q, k, cos, sin)` for rotary positional embeddings.",
                    "ko": "GQA/MQA 헤드 브로드캐스트와 `MaskSafe` 인과 마스킹을 지원하는 FlashAttention 타일링 어텐션입니다. 회전 위치 임베딩 `rope(q, k, cos, sin)`과 함께 사용합니다.",
                    "params_en": "`q, k, v`: `[B, H, S, D]` tensors; `is_causal`: applies upper-triangular `-Inf` mask safely before softmax.",
                    "params_ko": "`q, k, v`: `[B, H, S, D]` 텐서, `is_causal`: 소프트맥스 직전 상삼각 `-Inf` 마스크를 안전 적용.",
                    "calls": {"rs": "ops::sdpa(&ctx, &q, &k, &v, true)?", "py": "sc.sdpa(q, k, v, is_causal=True)", "ts": "compute.sdpa(q, k, v, true)", "cpp": "synop::compute::sdpa(q, k, v, true)", "cs": "ComputeOps.Sdpa(q, k, v, true)", "java": "ComputeOps.sdpa(q, k, v, true)"},
                    "example": "from synop import compute as sc\nout = sc.sdpa(q, k, v, is_causal=True)",
                },
                {
                    "name": "rmsnorm / layernorm / softmax / swiglu",
                    "kind": "function",
                    "pytorch": "F.rms_norm / F.softmax / F.silu",
                    "sig": "rmsnorm(x, weight, eps: f32) -> DenseTensor; softmax(x, dim: isize) -> DenseTensor",
                    "en": "Fused normalization (`rmsnorm`, `layernorm`, `groupnorm`), max-shifted numerically stable `softmax`/`log_softmax`, and fused gated activations (`swiglu`, `geglu`, `activation`). All validate positive `eps > 0`.",
                    "ko": "융합 정규화(`rmsnorm`, `layernorm`, `groupnorm`), 최댓값 시프트 수치 안정 `softmax`/`log_softmax`, 융합 게이트 활성화(`swiglu`, `geglu`)를 제공합니다. 모든 정규화 연산은 `eps > 0`을 검증합니다.",
                    "params_en": "`eps`: strictly positive variance stabilizer (default `1e-5` or `1e-6`); `dim`: reduction axis.",
                    "params_ko": "`eps`: 양수 분산 안정화 상수(기본 `1e-5` 또는 `1e-6`), `dim`: 축소 축.",
                    "calls": {"rs": "ops::rmsnorm(&ctx, &x, &w, 1e-6)?", "py": "sc.rmsnorm(x, w, 1e-6)", "ts": "compute.rmsnorm(x, w, 1e-6)", "cpp": "synop::compute::rmsnorm(x, w, 1e-6f)", "cs": "ComputeOps.RmsNorm(x, w, 1e-6f)", "java": "ComputeOps.rmsNorm(x, w, 1e-6f)"},
                    "example": "from synop import compute as sc\nh = sc.softmax(logits, dim=-1)",
                },
                {
                    "name": "einsum / svd / CsrMatrix",
                    "kind": "function / type",
                    "pytorch": "torch.einsum / torch.linalg.svd",
                    "sig": "einsum(subscripts: &str, operands: &[&Tensor]) -> Tensor",
                    "en": "Standalone numerical linear algebra (`synop-tensor`) with zero neural-network overhead: Einstein summation, exact/randomized SVD, LU, QR, symmetric Eigh, matrix square root, and CSR/COO/CSC/BSR sparse matrices.",
                    "ko": "신경망 의존성 없이 독립 실행되는 수치 선형대수(`synop-tensor`)입니다. 아인슈타인 합(`einsum`), 정확·무작위 SVD/LU/QR/Eigh, CSR·COO·CSC·BSR 희소 행렬을 제공합니다.",
                    "params_en": "`subscripts`: standard Einstein notation string (e.g. `\"bij,bjk->bik\"`).",
                    "params_ko": "`subscripts`: 표준 아인슈타인 표기 문자열(예: `\"bij,bjk->bik\"`).",
                    "calls": {"rs": "synop_tensor::einsum(\"ij,jk->ik\", &[&a, &b])?", "py": "st.einsum(\"ij,jk->ik\", a, b)", "ts": "tensor.einsum(\"ij,jk->ik\", [a, b])", "cpp": "synop::linalg::svd(a)", "cs": "LinalgOps.Svd(a)", "java": "LinalgOps.svd(a)"},
                    "example": "from synop import tensor as st\nspec = st.EinsumSpec(\"ij,jk->ik\")",
                },
            ],
        },
    ],
    "nn-layers": [
        {
            "sub_en": "1. Core Projections, Normalization & LLM Blocks",
            "sub_ko": "1. 핵심 투영 · 정규화 · LLM / MoE / SSM 블록",
            "entries": [
                {
                    "name": "Linear / Embedding",
                    "kind": "type",
                    "pytorch": "nn.Linear / nn.Embedding",
                    "sig": "Linear::new(in_features, out_features, bias: bool, seed: u64)",
                    "en": "Deterministic Philox-initialized affine projection (`weight` stored in canonical `OutIn [out, in]` layout) and token lookup table (`Embedding`). Supports weight tying (`tied_to`) with `lm_head`.",
                    "ko": "결정론적 Philox 시드로 초기화되는 선형 투영(`OutIn [out, in]` 표준 레이아웃)과 토큰 임베딩 테이블입니다. `lm_head`와의 가중치 공유(`tied_to`)를 지원합니다.",
                    "params_en": "`in_features`, `out_features`: strictly positive dimensions; `seed`: deterministic Philox init seed.",
                    "params_ko": "`in_features`, `out_features`: 양수 차원, `seed`: 결정론적 Philox 초기화 시드.",
                    "calls": {"rs": "synop_nn::Linear::new(64, 128, true, 42)", "py": "snn.Linear(64, 128, bias=True, seed=42)", "ts": "new nn.Linear(64, 128, true, 42n)", "cpp": "synop::nn::Linear(64, 128, true, 42)", "cs": "new Linear(64, 128, true, 42UL)", "java": "new Linear(64, 128, true, 42L)"},
                    "example": "from synop import nn as snn\nfc = snn.Linear(64, 128, bias=True, seed=42)",
                },
                {
                    "name": "RmsNorm / LayerNorm / LlamaForCausalLM / MoeBlock",
                    "kind": "type",
                    "pytorch": "nn.RMSNorm / transformers.LlamaForCausalLM",
                    "sig": "RmsNorm::new(dim, eps) / LlamaForCausalLM::from_config(cfg)",
                    "en": "Composable neural modules covering pre-norm RMSNorm/LayerNorm, GQA Transformer decoders (`LlamaForCausalLM`), top-k sparse `MoeBlock` (using NaN-safe `total_cmp` routing), `MambaBlock` SSM, and `DiT` diffusion blocks.",
                    "ko": "프리-노름 `RmsNorm`/`LayerNorm`, GQA 트랜스포머 디코더(`LlamaForCausalLM`), `total_cmp` 기반 NaN 안전 top-k `MoeBlock`, `MambaBlock` SSM, `DiT` 블록을 제공합니다.",
                    "params_en": "`dim`: hidden dimension; `eps`: validated `PositiveF32` epsilon.",
                    "params_ko": "`dim`: 은닉 차원, `eps`: `PositiveF32`로 검증된 엡실론.",
                    "calls": {"rs": "synop_nn::RmsNorm::new(64, 1e-6)", "py": "snn.RmsNorm(64, eps=1e-6)", "ts": "new nn.RmsNorm(64, 1e-6)", "cpp": "synop::nn::RmsNorm(64, 1e-6f)", "cs": "new RmsNorm(64, 1e-6f)", "java": "new RmsNorm(64, 1e-6f)"},
                    "example": "from synop import nn as snn\nnorm = snn.RmsNorm(64, eps=1e-6)",
                },
            ],
        },
    ],
    "domains-multimodal": [
        {
            "sub_en": "1. Vision, Audio DSP & 3D Neural Rendering Commands",
            "sub_ko": "1. 비전 · 오디오 DSP · 3D 뉴럴 렌더링 명령어",
            "entries": [
                {
                    "name": "roi_align_2d / nms_2d / giou_loss_boxes",
                    "kind": "function",
                    "pytorch": "torchvision.ops.roi_align / nms",
                    "sig": "nms_2d(boxes, scores, iou_threshold: f32) -> Vec<usize>",
                    "en": "Native computer vision operators in `synop-vision`: bilinear `roi_align_2d`, `grid_sample_2d`, NaN-safe `nms_2d` (uses total ordering), `box_iou_matrix`, `giou_loss_boxes`, and Swin `window_partition_2d`.",
                    "ko": "`synop-vision`의 네이티브 비전 연산입니다. 이중선형 `roi_align_2d`, `grid_sample_2d`, 완전 전순서 기반 `nms_2d`, `box_iou_matrix`, `giou_loss_boxes`, Swin 윈도우 분할을 제공합니다.",
                    "params_en": "`boxes`: `[N, 4]` `(x1, y1, x2, y2)`; `iou_threshold`: suppression threshold in `(0, 1)`.",
                    "params_ko": "`boxes`: `[N, 4]` 좌표, `iou_threshold`: `(0, 1)` 범위의 억제 임계치.",
                    "calls": {"rs": "synop_vision::nms_2d(&boxes, &scores, 0.5)?", "py": "sv.nms_2d(boxes, scores, 0.5)", "ts": "vision.nms2d(boxes, scores, 0.5)", "cpp": "synop::vision::nms_2d(boxes, scores, 0.5f)", "cs": "VisionOps.Nms2d(boxes, scores, 0.5f)", "java": "VisionOps.nms2d(boxes, scores, 0.5f)"},
                    "example": "from synop import vision as sv\nkeep = sv.nms_2d(boxes, scores, 0.5)",
                },
                {
                    "name": "stft / log_mel_spectrogram / mfcc",
                    "kind": "function",
                    "pytorch": "torch.stft / torchaudio.transforms.MelSpectrogram",
                    "sig": "stft_ex(waveform, n_fft, hop_length, win_length, pad_mode)",
                    "en": "Zero-external-dependency audio DSP frontend (`synop-audio`): STFT/iSTFT, Mel filterbanks, MFCC, Griffin-Lim phase reconstruction, Sinc resampling, SpecAugment, Conformer, and RVQ/FSQ speech tokenizers.",
                    "ko": "외부 라이브러리 없는 순수 Rust 오디오 DSP(`synop-audio`)입니다. STFT/iSTFT, Mel 필터뱅크, MFCC, Griffin-Lim, Sinc 리샘플링, SpecAugment, Conformer, RVQ/FSQ를 지원합니다.",
                    "params_en": "`n_fft`: FFT window size (power of two); `hop_length`: frame stride in samples.",
                    "params_ko": "`n_fft`: FFT 윈도우 크기(2의 거듭제곱), `hop_length`: 프레임 보폭(샘플 단위).",
                    "calls": {"rs": "synop_audio::stft_ex(&wav, &cfg)?", "py": "sa.stft(wav, n_fft=512, hop_length=160)", "ts": "audio.stft(wav, 512, 160)", "cpp": "synop::audio::stft(wav, 512, 160)", "cs": "AudioOps.Stft(wav, 512, 160)", "java": "AudioOps.stft(wav, 512, 160)"},
                    "example": "from synop import audio as sa\nmel = sa.log_mel_spectrogram(wav, sample_rate=16000, n_fft=512, hop_length=160, n_mels=80)",
                },
                {
                    "name": "GaussianSplat3dScene / InstantNgpNerfModel",
                    "kind": "type",
                    "pytorch": "gsplat / tiny-cuda-nn",
                    "sig": "gaussian_3d_project_splats(scene, camera) -> ProjectedSplatSet",
                    "en": "Differentiable 3D neural rendering (`synop-3d`) directly usable in Unity/UE5: EWA 3D Gaussian Splatting projection + tile rasterizer (fwd/bwd), Instant-NGP multi-resolution `HashGrid`, and PointNet++ set abstraction.",
                    "ko": "Unity·UE5에서도 직접 호출할 수 있는 미분 가능 3D 렌더링(`synop-3d`)입니다. EWA 3D Gaussian Splatting 투영·타일 래스터라이저(순전파/역전파), Instant-NGP `HashGrid`, PointNet++을 제공합니다.",
                    "params_en": "`camera`: `CameraIntrinsics` (fx, fy, cx, cy, width, height); `scene`: Gaussian means, scales, rotations, SH colors.",
                    "params_ko": "`camera`: `CameraIntrinsics`(초점거리·주점·해상도), `scene`: 가우시안 위치·스케일·회전·SH 색상.",
                    "calls": {"rs": "synop_3d::GaussianSplat3dScene::new(...)", "py": "s3d.GaussianSplat3dScene(...)", "ts": "threeD.gaussian3dProjectSplats(...)", "cpp": "synop::three_d::project_splats(...)", "cs": "ThreeDOps.ProjectSplats(...)", "java": "ThreeDOps.projectSplats(...)"},
                    "example": "from synop import three_d as s3d\ncam = s3d.CameraIntrinsics(500.0, 500.0, 320.0, 240.0, 640, 480)",
                },
            ],
        },
    ],
    "autograd-optim": [
        {
            "sub_en": "1. Reverse-Mode Autograd & Transactional Verified Optimizer Step",
            "sub_ko": "1. 역방향 오토그래드 및 검증된 옵티마이저 스텝",
            "entries": [
                {
                    "name": "Tape / TrackedTensor::backward",
                    "kind": "type / method",
                    "pytorch": "loss.backward()",
                    "sig": "tape.backward(&loss) -> ComputeResult<GradStore>",
                    "en": "Records forward VJP closures on an explicit `Tape` and computes reverse-mode gradients into a `GradStore`. Unlike global implicit graphs, explicit `Tape` lifetimes prevent silent memory leaks.",
                    "ko": "명시적 `Tape` 위에 순전파 VJP를 기록하고 `GradStore`로 역방향 그래디언트를 계산합니다. 전역 암묵 그래프와 달리 수명이 명확해 메모리 누수를 방지합니다.",
                    "params_en": "`loss`: scalar tracked loss tensor; returns `GradStore` indexed by parameter ID.",
                    "params_ko": "`loss`: 스칼라 손실 텐서, 반환: 파라미터 ID로 인덱싱된 `GradStore`.",
                    "calls": {"rs": "let grads = tape.backward(&loss)?;", "py": "grads = tape.backward(loss)", "ts": "const grads = tape.backward(loss);", "cpp": "auto grads = tape.backward(loss);", "cs": "var grads = tape.Backward(loss);", "java": "var grads = tape.backward(loss);"},
                    "example": "from synop import autograd as sag\ntape = sag.Tape()",
                },
                {
                    "name": "VerifiedGrads::verify & 12 Optimizers (AdamW / Lion / Muon)",
                    "kind": "type",
                    "pytorch": "optimizer.step()",
                    "sig": "VerifiedGrads::verify(&grads, &latch)?.step(&mut optimizer)",
                    "en": "Affine (move-only) proof token that checks the 4-byte `DeviceNumericStatus` latch once per step before mutating optimizer moments (`m`, `v`). If any kernel observed `NaN`/`Inf`, `verify()` returns `Err` and moments stay 100% uncorrupted.",
                    "ko": "스텝당 단 1회 4바이트 `DeviceNumericStatus` 래치를 검사하는 아핀(1회 소비) 증명 토큰입니다. 커널 어디에서든 `NaN`/`Inf`가 발생했다면 `verify()`가 오류를 반환해 AdamW/Lion/Muon 모멘트 버퍼 오염을 원천 차단합니다.",
                    "params_en": "12 built-in optimizers: `SGD`, `Adam`, `AdamW`, `RAdam`, `NAdam`, `RMSprop`, `Adagrad`, `Adadelta`, `Adafactor`, `Lion`, `Muon`, `Lamb`.",
                    "params_ko": "12종 내장 옵티마이저: `SGD`, `Adam`, `AdamW`, `RAdam`, `NAdam`, `RMSprop`, `Adagrad`, `Adadelta`, `Adafactor`, `Lion`, `Muon`, `Lamb`.",
                    "calls": {"rs": "VerifiedGrads::verify(&grads, &latch)?.apply(&mut opt)?", "py": "sag.AdamW(lr=1e-3, weight_decay=0.01)", "ts": "new autograd.AdamW({ lr: 1e-3 })", "cpp": "synop::autograd::AdamW(1e-3f)", "cs": "new AdamW(1e-3f)", "java": "new AdamW(1e-3f)"},
                    "example": "if let Ok(vg) = VerifiedGrads::verify(&grads, &latch) { opt.step(vg)?; } else { scaler.backoff(); }",
                },
            ],
        },
    ],
    "graph-dist-io": [
        {
            "sub_en": "1. Static SSA Graph, Distributed FSDP & Zero-Pickle Checkpoint I/O",
            "sub_ko": "1. 정적 SSA 그래프 · 분산 FSDP · 제로 피클 체크포인트 I/O",
            "entries": [
                {
                    "name": "IrGraph / GraphBuilder / PassManager",
                    "kind": "type",
                    "pytorch": "torch.compile / torch.fx.Graph",
                    "sig": "GraphBuilder::new() -> IrGraph; optimize(&mut graph) -> PassReport",
                    "en": "Builds a static SSA execution graph and runs dead-code elimination (DCE), common subexpression elimination (CSE), operator fusion, static memory planning, and CUDA Graph capture/replay.",
                    "ko": "정적 SSA 실행 그래프를 구성하고 죽은 코드 제거(DCE), 공통 부분식 제거(CSE), 연산자 융합, 정적 메모리 플래닝 및 CUDA Graph 캡처·리플레이를 수행합니다.",
                    "params_en": "Returns `PassReport` detailing eliminated ops, fused groups, and peak planned memory bytes.",
                    "params_ko": "제거된 노드 수, 융합된 그룹 수, 정적 메모리 피크 바이트가 담긴 `PassReport`를 반환합니다.",
                    "calls": {"rs": "synop_graph::GraphBuilder::new()", "py": "sg.GraphBuilder()", "ts": "new graph.GraphBuilder()", "cpp": "synop::graph::GraphBuilder()", "cs": "new GraphBuilder()", "java": "new GraphBuilder()"},
                    "example": "from synop import graph as sg\ngb = sg.GraphBuilder()",
                },
                {
                    "name": "DeviceMesh / DTensor / FSDP ZeRO-3",
                    "kind": "type",
                    "pytorch": "torch.distributed.device_mesh.init_device_mesh",
                    "sig": "DeviceMesh::new(device_type, mesh_shape)",
                    "en": "Multi-GPU collective communication backed by runtime-loaded `libnccl.so.2` (zero compile-time NCCL SDK). Supports 1D/2D/3D mesh topologies, `DTensor` placements (`Shard`, `Replicate`), DDP, FSDP ZeRO-3, and 1F1B pipeline schedules.",
                    "ko": "런타임 로드 `libnccl.so.2`(컴파일 타임 NCCL SDK 불필요) 기반의 다중 GPU 분산 통신입니다. 1D/2D/3D `DeviceMesh`, `DTensor`(`Shard`/`Replicate`), DDP, FSDP ZeRO-3, 1F1B 파이프라인을 지원합니다.",
                    "params_en": "`mesh_shape`: e.g. `[2, 4]` for 2-way DP x 4-way TP.",
                    "params_ko": "`mesh_shape`: 예) 2-way DP × 4-way TP의 경우 `[2, 4]`.",
                    "calls": {"rs": "synop_dist::DeviceMesh::new(...)", "py": "sdist.DeviceMesh(...)", "ts": "dist.initDeviceMesh(...)", "cpp": "synop::dist::DeviceMesh(...)", "cs": "new DeviceMesh(...)", "java": "new DeviceMesh(...)"},
                    "example": "from synop import dist as sdist\nmesh = sdist.DeviceMesh(\"cpu\", [2, 2])",
                },
                {
                    "name": "load_safetensors / save_safetensors / GgufReader",
                    "kind": "function / type",
                    "pytorch": "safetensors.torch.load_file",
                    "sig": "load_safetensors(path) -> HashMap<String, DenseTensor>",
                    "en": "Zero-dependency, zero-pickle checkpoint serialization supporting HuggingFace Safetensors v1 (header bounds + alignment validated) and quantized GGUF v3 files (`Q4_0`..`Q8_0`, `Q4_K`..`Q6_K`).",
                    "ko": "임의 코드 실행 위험(pickle)이 없는 무의존성 체크포인트 입출력입니다. 헤더 범위·정렬이 검증된 HuggingFace Safetensors v1과 양자화 GGUF v3 파일을 직접 읽고 씁니다.",
                    "params_en": "`path`: filesystem path checked against `PathNormalizer`.",
                    "params_ko": "`path`: `PathNormalizer`로 검증되는 체크포인트 파일 경로.",
                    "calls": {"rs": "synop_io::load_safetensors(path)?", "py": "sio.load_safetensors(path)", "ts": "io.loadSafetensors(path)", "cpp": "synop::io::load_safetensors(path)", "cs": "IoStore.LoadSafetensors(path)", "java": "IoStore.loadSafetensors(path)"},
                    "example": "from synop import io as sio\ntensors = sio.load_safetensors(\"model.safetensors\")",
                },
            ],
        },
    ],
    "model-serve": [
        {
            "sub_en": "1. Immutable Topology & High-Throughput Paged KV Serving",
            "sub_ko": "1. 동결 모델 토폴로지 및 페이징 KV 고처리량 서빙",
            "entries": [
                {
                    "name": "WeightBank / StateBank / AdapterBank / PrecisionMap",
                    "kind": "type",
                    "pytorch": "model.state_dict() + peft.PeftModel",
                    "sig": "WeightBank::from_safetensors(path); AdapterBank::register_lora(id, weights)",
                    "en": "Layer-4 separation of concerns (`synop-model`): immutable zero-copy `WeightBank` shared across requests, copy-on-write per-request `StateBank`, 4-domain `PrecisionMap`, and hot-swappable Multi-LoRA `AdapterBank`.",
                    "ko": "레이어 4(`synop-model`)의 책임 분리 구조입니다. 요청 간 제로 카피 공유 `WeightBank`, 요청별 CoW `StateBank`, 4도메인 `PrecisionMap`, 핫스왑 멀티 LoRA `AdapterBank`로 구성됩니다.",
                    "params_en": "Enables serving hundreds of concurrent LoRA tenants without duplicating base weights.",
                    "params_ko": "베이스 가중치를 복제하지 않고 수백 개의 LoRA 어댑터를 동시 서빙할 수 있습니다.",
                    "calls": {"rs": "synop_model::WeightBank::new()", "py": "sm.WeightBank()", "ts": "new model.WeightBank()", "cpp": "synop::model::WeightBank()", "cs": "new WeightBank()", "java": "new WeightBank()"},
                    "example": "from synop import model as sm\nreg = sm.ArchitectureRegistry()",
                },
                {
                    "name": "ServingEngine / PagedKvPool / RadixPrefixCache / StatelessTokenSampler",
                    "kind": "type",
                    "pytorch": "vllm.LLMEngine",
                    "sig": "ServingEngine::new(cfg); StatelessTokenSampler::sample(logits, params, rng)",
                    "en": "Pure inference engine (`synop-serve`) with zero autograd tape overhead: continuous batching, block-paged KV cache pool, radix-tree shared prompt prefix caching, multi-LoRA SGMV, speculative decoding, and Philox bit-reproducible sampling.",
                    "ko": "오토그래드 테이프 오버헤드가 0인 순수 추론 엔진(`synop-serve`)입니다. 연속 배칭, 블록 페이징 KV 풀, 라딕스 프리픽스 캐시, 멀티 LoRA SGMV, 투기적 디코딩, Philox 비트 재현 샘플링을 제공합니다.",
                    "params_en": "`SamplingParams`: `temperature` (`>= 0`), `top_k`, `top_p`, `min_p`, `repetition_penalty`, `seed`.",
                    "params_ko": "`SamplingParams`: `temperature`(`>= 0`), `top_k`, `top_p`, `min_p`, 반복 패널티, 시드.",
                    "calls": {"rs": "synop_serve::SamplingParams::greedy()", "py": "ss.SamplingParams(temperature=0.7, top_p=0.9)", "ts": "new serve.SamplingParams({ temperature: 0.7 })", "cpp": "synop::serve::SamplingParams()", "cs": "new SamplingParams()", "java": "new SamplingParams()"},
                    "example": "from synop import serve as ss\nparams = ss.SamplingParams(temperature=0.7, top_p=0.95)",
                },
            ],
        },
    ],
    "rl-framework": [
        {
            "sub_en": "1. Universal RL Trainers (20 Live) & Advantage Math",
            "sub_ko": "1. 20종 범용 RL 학습기 및 어드밴티지 / KL 수식",
            "entries": [
                {
                    "name": "GrpoTrainer / DrGrpoTrainer / RlooTrainer / PpoTrainer",
                    "kind": "type",
                    "pytorch": "trl.GRPOTrainer / trl.PPOTrainer",
                    "sig": "GrpoTrainer::new(cfg).step(batch, reward_fn) -> StepMetrics",
                    "en": "Online RLVR post-training engines supporting 6-language custom reward callbacks, group-normalized advantages (with zero-std guard), clipped policy ratios, and KL penalty against a frozen reference policy.",
                    "ko": "6개 언어 커스텀 보상 콜백을 지원하는 온라인 RLVR 사후 학습 엔진입니다. 0-표준편차 가드가 내장된 그룹 정규화 어드밴티지, 클리핑된 정책 비율, 참조 정책 KL 패널티를 일관되게 계산합니다.",
                    "params_en": "`group_size` (G >= 2), `clip_eps` (`PositiveF32`), `kl_beta` (`>= 0`).",
                    "params_ko": "`group_size`(G >= 2), `clip_eps`(`PositiveF32`), `kl_beta`(`>= 0`).",
                    "calls": {"rs": "synop_framework::rl::GrpoTrainer::new(cfg)", "py": "srl.GrpoTrainer(cfg)", "ts": "new rlTrainers.GrpoTrainer(cfg)", "cpp": "synop::rl::GrpoTrainer(cfg)", "cs": "new GrpoTrainer(cfg)", "java": "new GrpoTrainer(cfg)"},
                    "example": "from synop import rl as srl\nadv = srl.grpo_advantages([1.0, 0.0, 1.0, 0.0], group_size=4)",
                },
                {
                    "name": "DpoTrainer / OpdTrainer / SacTrainer / DreamerV3Trainer",
                    "kind": "type",
                    "pytorch": "trl.DPOTrainer / CleanRL SAC",
                    "sig": "DpoTrainer (DPO|SimPO|ORPO|KTO|IPO|CPO) / OpdTrainer (KL|JSD)",
                    "en": "Unified non-RLVR trainers sharing the exact same numeric safety core: 6 offline preference objectives (`DpoTrainer`), on-policy teacher-student distillation (`OpdTrainer`), diffusion/video/audio/VLA RL, and continuous control (`SacTrainer`, `Td3Trainer`, `DreamerV3Trainer`).",
                    "ko": "동일한 수치 안전 코어를 공유하는 오프라인 선호 학습 6종(`DpoTrainer`), 온폴리시 증류(`OpdTrainer`), 디퓨전·비디오·오디오·VLA RL 및 연속 제어(`SacTrainer`, `Td3Trainer`, `DreamerV3Trainer`) 학습기입니다.",
                    "params_en": "All 20 trainers share 6-language native FFI parity and emit structured `StepMetrics`.",
                    "params_ko": "20종 학습기 모두 6개 언어 네이티브 FFI 패리티와 구조화 `StepMetrics`를 제공합니다.",
                    "calls": {"rs": "synop_framework::rl::DpoTrainer::new(cfg)", "py": "srl.DpoTrainer(cfg) / srl.OpdTrainer(cfg)", "ts": "new rlTrainers.DpoTrainer(cfg)", "cpp": "synop::rl::DpoTrainer(cfg)", "cs": "new DpoTrainer(cfg)", "java": "new DpoTrainer(cfg)"},
                    "example": "from synop import rl as srl\nloss = srl.opd_divergence_loss(student_logp, teacher_logp, mode=\"reverse_kl\")",
                },
            ],
        },
    ],
    "diagnostics-inspect": [
        {
            "sub_en": "1. Zero-Overhead Hooks, 4th-Order Gradient Check & Jacobian Lens",
            "sub_ko": "1. 제로 오버헤드 훅 · 4차 그래디언트 검사 · JacobianLens",
            "entries": [
                {
                    "name": "ActiveSessionRegistry / NormChecker",
                    "kind": "type",
                    "pytorch": "register_forward_hook + manual grad_norm",
                    "sig": "ActiveSessionRegistry::new().is_detached(); NormChecker::check(name, values)",
                    "en": "`ActiveSessionRegistry` gates all instrumentation behind a single atomic bool (0 ns overhead when detached). `NormChecker` inspects L1, L2, Linf, RMS norms, dead-neuron ratios, and non-finite counts per layer.",
                    "ko": "`ActiveSessionRegistry`는 단일 원자 불리언으로 계측을 제어해 비활성 시 0 ns 오버헤드를 보장합니다. `NormChecker`는 레이어별 L1/L2/Linf/RMS 노름, 죽은 뉴런 비율, NaN/Inf 개수를 즉시 진단합니다.",
                    "params_en": "Outputs `InspectReport` with `SeverityLevel::{Ok, Info, Warn, Critical}`.",
                    "params_ko": "`SeverityLevel::{Ok, Info, Warn, Critical}` 기반의 `InspectReport`를 출력합니다.",
                    "calls": {"rs": "NormChecker::default().check(\"fc1\", &vals)", "py": "si.NormChecker().check(\"fc1\", vals)", "ts": "diagnostics.normCheck(\"fc1\", vals)", "cpp": "synop::diagnostics::norm_check(\"fc1\", vals)", "cs": "NormChecker.Check(\"fc1\", vals)", "java": "NormChecker.check(\"fc1\", vals)"},
                    "example": "from synop import inspect as si\nprint(si.scan_non_finite([1.0, float('nan')]))",
                },
                {
                    "name": "GradientChecker (Central 2nd + Richardson 4th)",
                    "kind": "type",
                    "pytorch": "torch.autograd.gradcheck",
                    "sig": "GradientChecker::check_richardson_4th(f, analytical_grad, x, h)",
                    "en": "Verifies custom backward/VJP kernels against `O(h^4)` Richardson-extrapolated finite differences `( -f(x+2h) + 8f(x+h) - 8f(x-h) + f(x-2h) ) / (12h)` plus directional VJP/JVP adjoint inner-product consistency.",
                    "ko": "커스텀 역전파/VJP 커널을 `O(h^4)` Richardson 4차 유한차분 `(-f(x+2h)+8f(x+h)-8f(x-h)+f(x-2h))/(12h)` 및 VJP/JVP 수반 내적 항등식으로 정밀 검증합니다.",
                    "params_en": "`h`: finite-diff step (default `1e-3` for Richardson 4th); `rtol`/`atol`: pass tolerances.",
                    "params_ko": "`h`: 유한차분 스텝(Richardson 4차 기본 `1e-3`), `rtol`/`atol`: 허용 오차.",
                    "calls": {"rs": "GradientChecker::default().check_richardson_4th(...)", "py": "si.GradientChecker().check(...)", "ts": "diagnostics.gradientCheck(...)", "cpp": "synop::diagnostics::gradient_check(...)", "cs": "GradientChecker.Check(...)", "java": "GradientChecker.check(...)"},
                    "example": "CUDA_VISIBLE_DEVICES= cargo test -p synop-inspect gradient_checker",
                },
                {
                    "name": "JacobianLens / RepresentationSimilarityProbe / QuantSensitivityForensics",
                    "kind": "type",
                    "pytorch": "torch.func.jacrev + SVD / manual CKA",
                    "sig": "JacobianLens::analyze(f, x) -> JacobianReport (sigma_max, sigma_min, cond)",
                    "en": "`JacobianLens` computes exact SVD or Hutchinson/randomized spectral norms and condition numbers to diagnose gradient explosion/vanishing. `RepresentationSimilarityProbe` computes Linear CKA/Procrustes; `QuantSensitivityForensics` benchmarks SQNR across all 26 `QuantScheme`s in O(1) passes.",
                    "ko": "`JacobianLens`는 정확 SVD 또는 Hutchinson/무작위 스펙트럴 노름·조건수를 계산해 그래디언트 폭주/소실을 진단합니다. `RepresentationSimilarityProbe`는 Linear CKA/Procrustes를, `QuantSensitivityForensics`는 26종 양자화 SQNR을 한 번에 프로파일링합니다.",
                    "params_en": "Exports standalone interactive SVG+HTML dashboards via `DiagnosticsSuite::to_html()`.",
                    "params_ko": "`DiagnosticsSuite::to_html()`로 오프라인 인터랙티브 SVG+HTML 대시보드를 생성합니다.",
                    "calls": {"rs": "JacobianLens::default().analyze(...)", "py": "si.QuantSensitivityForensics().analyze(weights)", "ts": "inspect.linearCka(x, y)", "cpp": "synop::diagnostics::jacobian_lens(...)", "cs": "JacobianLens.Analyze(...)", "java": "JacobianLens.analyze(...)"},
                    "example": "from synop import inspect as si\nforensics = si.QuantSensitivityForensics()",
                },
            ],
        },
    ],
    "translate-hub": [
        {
            "sub_en": "1. Central Hub Transpilation, Certification & 58-Op AST Rewriting",
            "sub_ko": "1. 중앙 허브 코드 변환 · 수치 인증 · 58종 정밀 AST 재작성",
            "entries": [
                {
                    "name": "transpile_code (mode='auto' | 'canonical' | 'rewrite')",
                    "kind": "function",
                    "pytorch": "Manual PyTorch <-> JAX rewrite",
                    "sig": 'transpile_code(source, target, mode="auto") -> MigrationReceipt | SourceRewriteReceipt',
                    "en": "Unified entry point for `N -> SynOP -> N` cross-framework translation across 7 dialects (`synop_rust`, `synop_python`, `pytorch`, `huggingface`, `jax_flax_linen`, `jax_flax_nnx`, `jax_pure`). Auto-routes static models to Canonical IR + `HubOracle`, and dynamic `if`/`for`/KV-cache models to the 58-op surgical AST `SourceRewriter`.",
                    "ko": "7개 방언(`synop_rust`, `synop_python`, `pytorch`, `huggingface`, `jax_flax_linen`, `jax_flax_nnx`, `jax_pure`) 간 `N -> SynOP -> N` 통합 진입점입니다. 정적 모델은 Canonical IR + `HubOracle`로, 동적 제어 흐름(`if`/`for`/KV 캐시)은 58종 정밀 AST `SourceRewriter`로 자동 분기합니다.",
                    "params_en": "`source`: Python source string; `target`: one of 7 dialect keys; `mode`: `\"auto\"` (default), `\"canonical\"`, or `\"rewrite\"`.",
                    "params_ko": "`source`: 소스 문자열, `target`: 7개 타깃 방언 중 하나, `mode`: `\"auto\"`(기본) / `\"canonical\"` / `\"rewrite\"`.",
                    "calls": {"rs": "SynopTranslationHub::transpile_ir(&ir, target)?", "py": 'st.transpile_code(src, target="jax_flax_nnx", mode="auto")', "ts": "SynopTranslateHub.transpileIr(irJson, target)", "cpp": "synop::translate::transpile_ir(ir, target)", "cs": "SynopTranslationHub.TranspileIr(ir, target)", "java": "SynopTranslate.transpileIr(ir, target)"},
                    "example": 'from synop import translate as st\nreceipt = st.transpile_code(src, target="jax_flax_nnx", mode="auto")\nprint(receipt.code)',
                },
                {
                    "name": "ingest_hf_config_json & weave_all",
                    "kind": "function",
                    "pytorch": "AutoConfig.from_pretrained",
                    "sig": "ingest_hf_config_json(cfg_json, name=None) -> SynopCanonicalModel; weave_all(model) -> 7 Targets",
                    "en": "Parses HuggingFace `config.json` across 11 architecture families (20 `model_type`s: Llama, Qwen2/3, Mistral, Gemma1-3, DeepSeek v2/v3, Mixtral, Mamba1/2, GPT, ViT/DINOv2/SigLIP, Whisper, DiT/Flux) in pure Rust, verifies once via 7-pass `DialectVerifier`, and weaves all 7 target codebases + safetensors weight remapping scripts.",
                    "ko": "11개 HuggingFace 아키텍처 계열(20종 `model_type`: Llama, Qwen2/3, Mistral, Gemma1~3, DeepSeek v2/v3, Mixtral, Mamba, GPT, ViT/DINOv2/SigLIP, Whisper, DiT/Flux)을 순수 Rust로 파싱하고 7패스 검증 후 7개 타깃 코드와 가중치 리매핑 스크립트를 일괄 생성합니다.",
                    "params_en": "`cfg_json`: raw JSON text of `config.json`; `name`: optional model class name override.",
                    "params_ko": "`cfg_json`: `config.json` 원문 문자열, `name`: 선택적 모델 클래스명 지정.",
                    "calls": {"rs": "SynopTranslationHub::weave_all(ingest_hf_config_json(cfg, None)?)?", "py": "st.weave_all(st.ingest_hf_config_json(cfg))", "ts": "SynopTranslateHub.weaveAll(SynopTranslateHub.ingestHfConfig(cfg))", "cpp": "synop::translate::weave_all(ir)", "cs": "SynopTranslationHub.WeaveAll(ir)", "java": "SynopTranslate.weaveAll(ir)"},
                    "example": "from synop import translate as st\nir = st.ingest_hf_config_json(llama_cfg_json, \"TinyLlama\")\nwoven = st.weave_all(ir)",
                },
                {
                    "name": "WeightTranslator & HubOracle",
                    "kind": "type / function",
                    "pytorch": "Manual state_dict transpose + diff test",
                    "sig": "build_weight_remap_plan_json(ir, src, dst) / certify_model_hub_json(ir)",
                    "en": "`WeightTranslator` generates exact bidirectional layout permutations (`OutIn<->InOut`, `OIHW<->HWIO`, QKV split/fuse, Meta<->HF RoPE row permutation) and standalone `_check_finite`-guarded safetensors remap scripts. `HubOracle` certifies f64 golden equivalence.",
                    "ko": "`WeightTranslator`는 양방향 레이아웃 순열(`OutIn<->InOut`, `OIHW<->HWIO`, QKV 분할/융합, RoPE 행 순열)과 `_check_finite` 가드가 내장된 safetensors 리매핑 스크립트를 생성합니다. `HubOracle`은 f64 골든 수치 동치성을 인증합니다.",
                    "params_en": "Every `MigrationReceipt` bundles `weight_remap_script` ready to run with `numpy` + `safetensors`.",
                    "params_ko": "모든 `MigrationReceipt`에 즉시 실행 가능한 `weight_remap_script`가 내장됩니다.",
                    "calls": {"rs": "WeightTranslator::build_plan(&model, src, dst)", "py": "st.build_weight_remap_plan_json(ir, src, dst)", "ts": "SynopTranslateHub.buildWeightRemapPlan(ir, src, dst)", "cpp": "synop::translate::build_weight_remap_plan(ir, src, dst)", "cs": "SynopTranslationHub.BuildWeightRemapPlan(ir, src, dst)", "java": "SynopTranslate.buildWeightRemapPlan(ir, src, dst)"},
                    "example": "from synop import translate as st\nreport = st.certify_model_hub_json(ir)",
                },
            ],
        },
    ],
}


# ============================================================================
# 4. Live Multi-Language Source Extractor (With Real Doc-Comments & Signatures!)
# ============================================================================

def _infer_kind(name: str, default: str = "function") -> str:
    if name.isupper() and "_" in name:
        return "const"
    if name[:1].isupper():
        return "type"
    return default


def _norm_key(name: str) -> str:
    """Normalizes snake_case / camelCase / PascalCase into lowercase alphanumeric stem for doc lookup."""
    base = name.split(".")[-1].split("::")[-1]
    base = re.sub(r"^synop_(?:compute|hal|nn|autograd|serve|model|rl|inspect|diag|translate|dtype|graph|dist|io|vision|audio|three_d|framework|tensor)_", "", base)
    return re.sub(r"[^a-z0-9]", "", base.lower())


class _DocTagTextExtractor(HTMLParser):
    """Stdlib fallback text extractor for partial multi-line C# XML doc tags."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._chunks: list[str] = []

    def handle_data(self, data: str) -> None:
        self._chunks.append(data)

    def text(self) -> str:
        return "".join(self._chunks)


def _strip_xml_markup(text: str) -> str:
    if "<" not in text:
        return text
    try:
        root = ET.fromstring(f"<doc>{text}</doc>")
        return "".join(root.itertext())
    except ET.ParseError:
        parser = _DocTagTextExtractor()
        parser.feed(text)
        parser.close()
        return parser.text()


def _clean_doc_line(raw: str) -> str:
    s = re.sub(r"^\s*(?:///|//!|/\*\*|\*|#|\"\"\"|''')\s?", "", raw).strip()
    s = re.sub(r"\*/$", "", s).strip()
    s = _strip_xml_markup(s).strip()
    s = re.sub(r"\s+", " ", s)
    return s


def _preceding_doc(lines: list[str], idx: int, prefix_re: str) -> str:
    """Collects concise 1-sentence doc-comment immediately above line `idx`."""
    collected: list[str] = []
    j = idx - 1
    while j >= 0 and j >= idx - 12:
        ln = lines[j].strip()
        if not ln:
            if collected:
                break
            j -= 1
            continue
        if ln.startswith(("#[", "@", "[[")):  # Rust/Java/C++ attributes
            j -= 1
            continue
        if re.match(prefix_re, ln):
            c = _clean_doc_line(ln)
            if c and not c.startswith(("@param", "@return", "# Arguments", "# Examples", "```")):
                collected.append(c)
            j -= 1
            continue
        break
    if not collected:
        return ""
    collected.reverse()
    joined = " ".join(collected)
    if len(joined) < 12:
        return ""
    # Keep crisp first 1–2 sentences (max ~190 chars)
    return joined[:187] + "..." if len(joined) > 190 else joined


def _build_rust_doc_index(repo_root: Path) -> dict[str, str]:
    """Scans `///` doc-comments AND `//!` module headers across `crates/synop-*/src/**/*.rs`."""
    doc_map: dict[str, str] = {}
    pat = re.compile(r"^\s*pub(?:\([^)]*\))?\s+(?:async\s+|unsafe\s+|const\s+)?(?:fn|struct|enum|trait|type|const|mod)\s+([A-Za-z_][A-Za-z0-9_]*)")
    for rs_file in sorted((repo_root / "crates").glob("synop-*/src/**/*.rs")):
        if "tests" in rs_file.parts:
            continue
        lines = rs_file.read_text(encoding="utf-8", errors="ignore").splitlines()
        # Capture file-level `//!` doc for module name
        mod_lines: list[str] = []
        for ln in lines[:12]:
            if ln.strip().startswith("//!"):
                c = _clean_doc_line(ln)
                if c:
                    mod_lines.append(c)
            elif mod_lines:
                break
        if mod_lines:
            stem = rs_file.stem if rs_file.stem != "mod" else rs_file.parent.name
            mkey = _norm_key(stem)
            joined = " ".join(mod_lines)
            if mkey and (mkey not in doc_map or len(joined) > len(doc_map[mkey])):
                doc_map[mkey] = joined[:187] + "..." if len(joined) > 190 else joined

        for i, ln in enumerate(lines):
            m = pat.match(ln)
            if not m:
                continue
            sym = m.group(1)
            doc = _preceding_doc(lines, i, r"^///")
            if doc:
                key = _norm_key(sym)
                if key not in doc_map or len(doc) > len(doc_map[key]):
                    doc_map[key] = doc

    # Enrich with all 321 curated JSON spec summaries (highest priority!)
    specs_root = repo_root / "docs" / "reference_specs"
    if specs_root.exists():
        import json as _json
        for jf in sorted(specs_root.rglob("*.json")):
            try:
                sp = _json.loads(jf.read_text(encoding="utf-8"))
            except Exception:
                continue
            s_en = str((sp.get("summary") or {}).get("en") or "").strip()
            if not s_en:
                continue
            short_s = s_en[:187] + "..." if len(s_en) > 190 else s_en
            for alias in (sp.get("name", ""), sp.get("slug", "")):
                for part in re.split(r"\s*/\s*|\s*\(", alias):
                    k = _norm_key(part.strip())
                    if k:
                        doc_map[k] = short_s
    return doc_map


def _fallback_desc(lang: str, kind: str, module: str, sig: str, name: str) -> str:
    """Truthful semantic description for mechanical FFI/binding symbols without standalone doc-comments."""
    base = name.split(".")[-1].split("::")[-1]
    snake = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", base).lower()
    words = [w for w in re.split(r"[^a-z0-9]+", snake) if w]
    mod_short = Path(module).stem.removeprefix("synop_c_")
    label = " ".join(w for w in words if w not in ("synop",)) or base

    if any(snake.endswith(s) for s in ("_free", "_destroy", "_drop", "_dispose", "_release")):
        return f"Releases the native `{mod_short}` handle or buffer allocated by the matching constructor."
    if any(snake.endswith(s) for s in ("_new", "_create", "_init", "_default")) or base in ("Create", "New", "Default"):
        return f"Allocates and initializes a new `{label}` instance in `{mod_short}`."
    if any(snake.endswith(s) for s in ("_clear", "_reset", "_zero", "_empty")):
        return f"Clears or resets internal state for `{label}`."
    if any(snake.endswith(s) for s in ("_len", "_count", "_size", "_bytes")):
        return f"Returns the element count or byte size for `{label}`."
    if snake.startswith(("is_", "has_", "can_", "supports_")):
        return f"Queries boolean capability or state predicate `{label}` in `{mod_short}`."
    if snake.startswith(("get_", "query_", "inspect_", "read_")):
        return f"Reads field or runtime state `{label}` from `{mod_short}`."
    if snake.startswith(("set_", "update_", "configure_", "with_", "register_")):
        return f"Configures or updates `{label}` on `{mod_short}`."
    if snake.startswith(("from_", "parse_", "decode_", "load_", "deserialize_")):
        return f"Constructs or decodes `{mod_short}` data via `{label}`."
    if snake.startswith(("to_", "encode_", "save_", "serialize_", "export_")):
        return f"Serializes or exports `{mod_short}` data via `{label}`."
    if snake.startswith(("validate_", "verify_", "check_", "probe_", "scan_", "audit_")):
        return f"Validates invariant or probes runtime condition `{label}` in `{mod_short}`."
    if snake.endswith(("_fwd", "_forward")):
        return f"Executes forward pass kernel `{label}` in `{mod_short}`."
    if snake.endswith(("_bwd", "_backward")):
        return f"Executes backward VJP gradient kernel `{label}` in `{mod_short}`."
    if snake.endswith(("_step", "_apply", "_run", "_exec", "_launch")):
        return f"Runs execution step `{label}` inside `{mod_short}`."
    if snake.endswith(("_loss", "_divergence", "_penalty")):
        return f"Computes objective/loss scalar `{label}` in `{mod_short}`."
    if base.endswith(("Config", "Spec", "Params", "Options", "Policy", "Args")):
        return f"Configuration / specification descriptor `{base}` for `{mod_short}`."
    if base.endswith(("Result", "Output", "Outcome", "Receipt", "Report", "Summary", "Info", "Metrics", "Telemetry")):
        return f"Structured return payload `{base}` produced by `{mod_short}`."
    if base.endswith(("Error", "Status", "Exception", "Code")):
        return f"Typed error or status code `{base}` returned by `{mod_short}`."
    if base.endswith(("Handle", "Context", "Pool", "Bank", "Cache", "Registry", "Manager", "Controller", "Engine", "Scheduler", "Trainer", "Buffer", "Guard")):
        return f"Stateful native component `{base}` managed by `{mod_short}`."
    if base.endswith(("VTable", "ApiRaw", "Descriptor", "Catalog", "Table", "Schema")):
        return f"ABI table or metadata schema `{base}` defined in `{mod_short}`."
    if kind == "const":
        return f"Constant `{base}` exported by `{mod_short}`."
    if kind == "module":
        return f"Submodule `{base}` organizing `{mod_short}` internals."
    if kind == "type":
        return f"Data type `{base}` in `{mod_short}` ({lang})."
    return f"Native operation `{label}` in `{mod_short}` ({lang})."


def _extract_rust_crate_exports(repo_root: Path, crate_name: str, cat_slug: str, doc_idx: dict[str, str]) -> list[dict[str, str]]:
    lib_rs = repo_root / "crates" / crate_name / "src" / "lib.rs"
    if not lib_rs.exists():
        return []
    lines = lib_rs.read_text(encoding="utf-8", errors="ignore").splitlines()
    txt = "\n".join(lines)
    mod_path = crate_name.replace("-", "_")
    seen: set[str] = set()
    items: list[dict[str, str]] = []

    pat = re.compile(
        r"^\s*pub\s+(?:async\s+|unsafe\s+|const\s+)?(fn|struct|enum|trait|type|const|mod)\s+([A-Za-z_][A-Za-z0-9_]*)(\([^)]*\))?"
    )
    for idx, ln in enumerate(lines):
        m = pat.match(ln)
        if not m:
            continue
        kind_kw, sym, params = m.group(1), m.group(2), (m.group(3) or "")
        if sym in seen:
            continue
        seen.add(sym)
        k = "module" if kind_kw == "mod" else ("function" if kind_kw == "fn" else ("const" if kind_kw == "const" else "type"))
        sig = f"{sym}{params}" if params else f"{mod_path}::{sym}"
        doc = _preceding_doc(lines, idx, r"^///") or doc_idx.get(_norm_key(sym), "") or _fallback_desc("rust", k, mod_path, sig, sym)
        items.append({"lang": "rust", "category": cat_slug, "module": mod_path, "name": sym, "kind": k, "sig": sig, "desc": doc, "usage": f"{mod_path}::{sym}"})

    for block in re.findall(r"pub\s+use\s+[A-Za-z0-9_:]+::\{([^}]+)\};", txt, re.S):
        for raw in block.split(","):
            tok = raw.strip()
            if not tok or tok in ("self", "*"):
                continue
            if " as " in tok:
                tok = tok.split(" as ", 1)[1].strip()
            tok = tok.split("::")[-1].strip()
            if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", tok) and tok not in seen:
                seen.add(tok)
                k = _infer_kind(tok)
                doc = doc_idx.get(_norm_key(tok), "") or _fallback_desc("rust", k, mod_path, "", tok)
                items.append({"lang": "rust", "category": cat_slug, "module": mod_path, "name": tok, "kind": k, "sig": f"{mod_path}::{tok}", "desc": doc, "usage": f"{mod_path}::{tok}"})
    return items


def _extract_python_exports(repo_root: Path, mod_name: str, cat_slug: str, doc_idx: dict[str, str]) -> list[dict[str, str]]:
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

    def_docs: dict[str, tuple[str, str]] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            d = (ast.get_docstring(node) or "").splitlines()[0].strip() if ast.get_docstring(node) else ""
            sig = f"{node.name}({', '.join(a.arg for a in node.args.args)})" if isinstance(node, ast.FunctionDef) else f"class {node.name}"
            def_docs[node.name] = (sig, d)

    exports: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "__all__" and isinstance(node.value, (ast.List, ast.Tuple)):
                    exports = [e.value for e in node.value.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
    if not exports:
        exports = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and not n.name.startswith("_")]

    seen: set[str] = set()
    items: list[dict[str, str]] = []
    for sym in exports:
        if sym in seen:
            continue
        seen.add(sym)
        k = _infer_kind(sym)
        sig, py_doc = def_docs.get(sym, (f"synop.{mod_name}.{sym}", ""))
        doc = py_doc or doc_idx.get(_norm_key(sym), "") or _fallback_desc("python", k, f"synop.{mod_name}", sig, sym)
        items.append({"lang": "python", "category": cat_slug, "module": f"synop.{mod_name}", "name": sym, "kind": k, "sig": sig, "desc": doc, "usage": f"synop.{mod_name}.{sym}"})
    return items


def _extract_ts_exports(repo_root: Path, mod_name: str, cat_slug: str, doc_idx: dict[str, str]) -> list[dict[str, str]]:
    ts_file = repo_root / "ts" / "src" / f"{mod_name}.ts"
    if not ts_file.exists():
        return []
    lines = ts_file.read_text(encoding="utf-8", errors="ignore").splitlines()
    pat = re.compile(r"^export\s+(?:async\s+)?(function|class|const|enum|interface|type)\s+([A-Za-z_][A-Za-z0-9_]*)(\([^)]*\))?")
    seen: set[str] = set()
    items: list[dict[str, str]] = []
    for idx, ln in enumerate(lines):
        m = pat.match(ln)
        if not m:
            continue
        kw, sym, params = m.group(1), m.group(2), (m.group(3) or "")
        if sym in seen:
            continue
        seen.add(sym)
        k = "function" if kw == "function" else ("const" if kw == "const" else "type")
        sig = f"{sym}{params}" if params else sym
        doc = _preceding_doc(lines, idx, r"^(?:/\*\*|\*|//)") or doc_idx.get(_norm_key(sym), "") or _fallback_desc("ts", k, f"@synop-rs/synop ({mod_name}.ts)", sig, sym)
        items.append({"lang": "ts", "category": cat_slug, "module": f"@synop-rs/synop ({mod_name}.ts)", "name": sym, "kind": k, "sig": sig, "desc": doc, "usage": f'import {{ {sym} }} from "@synop-rs/synop"'})
    return items


def _extract_cpp_exports(repo_root: Path, header_name: str, cat_slug: str, doc_idx: dict[str, str]) -> list[dict[str, str]]:
    hdr = repo_root / "cpp" / "include" / "synop" / header_name
    if not hdr.exists():
        return []
    lines = hdr.read_text(encoding="utf-8", errors="ignore").splitlines()
    type_pat = re.compile(r"^\s*(class|struct|enum class)\s+([A-Z][A-Za-z0-9_]*)\b")
    fn_pat = re.compile(r"^\s*inline\s+[A-Za-z0-9_:<> ,*&]+\s+([a-z][a-z0-9_]*)\s*(\([^)]*\))?")
    seen: set[str] = set()
    items: list[dict[str, str]] = []
    for idx, ln in enumerate(lines):
        mt = type_pat.match(ln)
        if mt:
            sym = mt.group(2)
            if sym not in seen and not sym.startswith("Synop"):
                seen.add(sym)
                doc = _preceding_doc(lines, idx, r"^(?:///|/\*\*|\*)") or doc_idx.get(_norm_key(sym), "") or _fallback_desc("cpp", "type", f"synop/{header_name}", "", sym)
                items.append({"lang": "cpp", "category": cat_slug, "module": f"synop/{header_name}", "name": sym, "kind": "type", "sig": f"synop::{sym}", "desc": doc, "usage": f"synop::{sym}"})
            continue
        mf = fn_pat.match(ln)
        if mf:
            sym, params = mf.group(1), (mf.group(2) or "(...)")
            if sym not in seen and sym not in ("operator", "if", "for", "while", "switch", "return", "sizeof"):
                seen.add(sym)
                sig = f"{sym}{params}"
                doc = _preceding_doc(lines, idx, r"^(?:///|/\*\*|\*)") or doc_idx.get(_norm_key(sym), "") or _fallback_desc("cpp", "function", f"synop/{header_name}", sig, sym)
                items.append({"lang": "cpp", "category": cat_slug, "module": f"synop/{header_name}", "name": sym, "kind": "function", "sig": sig, "desc": doc, "usage": f"synop::{sym}(...)"})
    return items


def _extract_c99_exports(repo_root: Path, header_name: str, cat_slug: str, doc_idx: dict[str, str]) -> list[dict[str, str]]:
    hdr = repo_root / "cpp" / "include" / "synop" / header_name
    if not hdr.exists():
        return []
    lines = hdr.read_text(encoding="utf-8", errors="ignore").splitlines()
    pat = re.compile(r"\b(synop_[a-z0-9_]+)\s*(\([^)]*\))?")
    seen: set[str] = set()
    items: list[dict[str, str]] = []
    for idx, ln in enumerate(lines):
        st = ln.strip()
        if st.startswith(("//", "*", "/*", "#")):
            continue
        m = pat.search(ln)
        if not m:
            continue
        sym, params = m.group(1), (m.group(2) or "(...)")
        if sym in seen:
            continue
        seen.add(sym)
        sig = f"{sym}{params}"
        doc = _preceding_doc(lines, idx, r"^(?:///|/\*\*|\*|//)") or doc_idx.get(_norm_key(sym), "") or _fallback_desc("c99", "function", f"synop/{header_name}", sig, sym)
        items.append({"lang": "c99", "category": cat_slug, "module": f"synop/{header_name}", "name": sym, "kind": "function", "sig": sig, "desc": doc, "usage": f"{sym}(...)"})
    return items


def _extract_csharp_exports(repo_root: Path, dir_name: str, cat_slug: str, doc_idx: dict[str, str]) -> list[dict[str, str]]:
    cs_dir = repo_root / "csharp" / "src" / "SynOP" / dir_name
    if not cs_dir.exists():
        return []
    t_pat = re.compile(r"^\s*public\s+(?:static\s+|sealed\s+|readonly\s+|partial\s+|abstract\s+)*(?:class|struct|enum|interface|record)\s+([A-Z][A-Za-z0-9_]*)")
    m_pat = re.compile(r"^\s*public\s+static\s+(?:unsafe\s+)?[A-Za-z0-9_<>\[\]?,.\s]+\s+([A-Z][A-Za-z0-9_]*)\s*(\([^)]*\))?")
    seen: set[str] = set()
    items: list[dict[str, str]] = []
    for cs_file in sorted(cs_dir.glob("*.cs")):
        lines = cs_file.read_text(encoding="utf-8", errors="ignore").splitlines()
        cur_class = cs_file.stem
        for idx, ln in enumerate(lines):
            mt = t_pat.match(ln)
            if mt:
                sym = mt.group(1)
                if sym not in seen:
                    seen.add(sym)
                    doc = _preceding_doc(lines, idx, r"^///") or doc_idx.get(_norm_key(sym), "") or _fallback_desc("csharp", "type", f"SynOP.{dir_name}", "", sym)
                    items.append({"lang": "csharp", "category": cat_slug, "module": f"SynOP.{dir_name}", "name": sym, "kind": "type", "sig": f"SynOP.{dir_name}.{sym}", "desc": doc, "usage": f"SynOP.{dir_name}.{sym}"})
                continue
            mm = m_pat.match(ln)
            if mm:
                mname, params = mm.group(1), (mm.group(2) or "(...)")
                fq = f"{cur_class}.{mname}"
                if fq not in seen:
                    seen.add(fq)
                    sig = f"{fq}{params}"
                    doc = _preceding_doc(lines, idx, r"^///") or doc_idx.get(_norm_key(mname), "") or _fallback_desc("csharp", "function", f"SynOP.{dir_name}", sig, fq)
                    items.append({"lang": "csharp", "category": cat_slug, "module": f"SynOP.{dir_name}", "name": fq, "kind": "function", "sig": sig, "desc": doc, "usage": f"{fq}(...)"})
    return items


def _extract_java_exports(repo_root: Path, pkg_name: str, cat_slug: str, doc_idx: dict[str, str]) -> list[dict[str, str]]:
    jv_dir = repo_root / "jvm" / "synop-java" / "src" / "main" / "java" / "rs" / "synop" / pkg_name
    if not jv_dir.exists():
        return []
    t_pat = re.compile(r"^\s*public\s+(?:final\s+|abstract\s+|static\s+)*(?:class|interface|enum|record)\s+([A-Z][A-Za-z0-9_]*)")
    m_pat = re.compile(r"^\s*public\s+static\s+(?:<[^>]+>\s+)?[A-Za-z0-9_<>\[\]?.,\s]+\s+([a-z][A-Za-z0-9_]*)\s*(\([^)]*\))?")
    seen: set[str] = set()
    items: list[dict[str, str]] = []
    for jv_file in sorted(jv_dir.glob("*.java")):
        lines = jv_file.read_text(encoding="utf-8", errors="ignore").splitlines()
        cur_class = jv_file.stem
        for idx, ln in enumerate(lines):
            mt = t_pat.match(ln)
            if mt:
                sym = mt.group(1)
                if sym not in seen:
                    seen.add(sym)
                    doc = _preceding_doc(lines, idx, r"^(?:/\*\*|\*)") or doc_idx.get(_norm_key(sym), "") or _fallback_desc("java", "type", f"rs.synop.{pkg_name}", "", sym)
                    items.append({"lang": "java", "category": cat_slug, "module": f"rs.synop.{pkg_name}", "name": sym, "kind": "type", "sig": f"rs.synop.{pkg_name}.{sym}", "desc": doc, "usage": f"rs.synop.{pkg_name}.{sym}"})
                continue
            mm = m_pat.match(ln)
            if mm:
                mname, params = mm.group(1), (mm.group(2) or "(...)")
                fq = f"{cur_class}.{mname}"
                if fq not in seen:
                    seen.add(fq)
                    sig = f"{fq}{params}"
                    doc = _preceding_doc(lines, idx, r"^(?:/\*\*|\*)") or doc_idx.get(_norm_key(mname), "") or _fallback_desc("java", "function", f"rs.synop.{pkg_name}", sig, fq)
                    items.append({"lang": "java", "category": cat_slug, "module": f"rs.synop.{pkg_name}", "name": fq, "kind": "function", "sig": sig, "desc": doc, "usage": f"{fq}(...)"})
    return items


def _extract_go_exports(repo_root: Path, go_file_name: str, cat_slug: str, doc_idx: dict[str, str]) -> list[dict[str, str]]:
    """Extracts exported Go types, methods, functions, and constants from `go/synop/*.go`."""
    go_file = repo_root / "go" / "synop" / go_file_name
    if not go_file.exists():
        return []
    lines = go_file.read_text(encoding="utf-8", errors="ignore").splitlines()
    type_pat = re.compile(r"^type\s+([A-Z][A-Za-z0-9_]*)\s+([A-Za-z0-9_\[\]*]+)")
    method_pat = re.compile(r"^func\s+\(\s*[A-Za-z_][A-Za-z0-9_]*\s+\*?([A-Z][A-Za-z0-9_]*)\s*\)\s+([A-Z][A-Za-z0-9_]*)\s*(\([^)]*\))?")
    func_pat = re.compile(r"^func\s+([A-Z][A-Za-z0-9_]*)\s*(\([^)]*\))?")
    const_pat = re.compile(r"^(?:const\s+|\t+)([A-Z][A-Za-z0-9_]*)\s+[A-Za-z0-9_*]+\s*=")
    seen: set[str] = set()
    items: list[dict[str, str]] = []
    mod_label = f"go/synop/{go_file_name}"

    for idx, ln in enumerate(lines):
        mt = type_pat.match(ln)
        if mt:
            sym, underlying = mt.group(1), mt.group(2)
            if sym not in seen:
                seen.add(sym)
                sig = f"type {sym} {underlying}"
                doc = _preceding_doc(lines, idx, r"^//") or doc_idx.get(_norm_key(sym), "") or _fallback_desc("go", "type", mod_label, sig, sym)
                items.append({"lang": "go", "category": cat_slug, "module": mod_label, "name": sym, "kind": "type", "sig": sig, "desc": doc, "usage": f"synop.{sym}"})
            continue
        mm = method_pat.match(ln)
        if mm:
            recv, mname, params = mm.group(1), mm.group(2), (mm.group(3) or "(...)")
            fq = f"{recv}.{mname}"
            if fq not in seen:
                seen.add(fq)
                sig = f"(*{recv}).{mname}{params}"
                doc = _preceding_doc(lines, idx, r"^//") or doc_idx.get(_norm_key(mname), "") or _fallback_desc("go", "function", mod_label, sig, fq)
                items.append({"lang": "go", "category": cat_slug, "module": mod_label, "name": fq, "kind": "function", "sig": sig, "desc": doc, "usage": f"{fq}(...)"})
            continue
        mf = func_pat.match(ln)
        if mf:
            sym, params = mf.group(1), (mf.group(2) or "(...)")
            if sym not in seen:
                seen.add(sym)
                sig = f"{sym}{params}"
                doc = _preceding_doc(lines, idx, r"^//") or doc_idx.get(_norm_key(sym), "") or _fallback_desc("go", "function", mod_label, sig, sym)
                items.append({"lang": "go", "category": cat_slug, "module": mod_label, "name": sym, "kind": "function", "sig": sig, "desc": doc, "usage": f"synop.{sym}(...)"})
            continue
        mc = const_pat.match(ln)
        if mc:
            sym = mc.group(1)
            if sym not in seen:
                seen.add(sym)
                sig = f"synop.{sym}"
                doc = _preceding_doc(lines, idx, r"^//") or doc_idx.get(_norm_key(sym), "") or _fallback_desc("go", "const", mod_label, sig, sym)
                items.append({"lang": "go", "category": cat_slug, "module": mod_label, "name": sym, "kind": "const", "sig": sig, "desc": doc, "usage": f"synop.{sym}"})
    return items


def extract_all_language_symbols(repo_root: Path) -> dict[str, Any]:
    """Extracts all CLI commands and public symbols (with signatures & docstrings) across all 9 surfaces."""
    doc_idx = _build_rust_doc_index(repo_root)
    all_items: list[dict[str, str]] = []
    by_category: dict[str, list[dict[str, str]]] = {}
    counts_by_lang: dict[str, int] = {k: 0 for k, _, _ in LANG_SPECS}

    cli_items: list[dict[str, str]] = []
    for grp in CLI_COMMAND_GROUPS:
        for row in grp["rows"]:
            cli_items.append({
                "lang": "cli",
                "category": "cli-commands",
                "module": f"{grp['group_en']} ({row['target']})",
                "name": row["cmd"],
                "kind": "command",
                "sig": row["cmd"],
                "desc": f"{row['en']} ({row['flags']})",
                "usage": row["cmd"],
            })
    by_category["cli-commands"] = cli_items
    all_items.extend(cli_items)

    mapped_go_files: set[str] = set()
    for cat in CATEGORIES:
        slug = cat["slug"]
        cat_items: list[dict[str, str]] = list(by_category.get(slug, []))
        for crate in cat["rust_crates"]:
            cat_items.extend(_extract_rust_crate_exports(repo_root, crate, slug, doc_idx))
        for pym in cat["py_mods"]:
            cat_items.extend(_extract_python_exports(repo_root, pym, slug, doc_idx))
        for tsm in cat["ts_mods"]:
            cat_items.extend(_extract_ts_exports(repo_root, tsm, slug, doc_idx))
        for hp in cat["cpp_headers"]:
            cat_items.extend(_extract_cpp_exports(repo_root, hp, slug, doc_idx))
        for ch in cat["c99_headers"]:
            cat_items.extend(_extract_c99_exports(repo_root, ch, slug, doc_idx))
        for cd in cat["cs_dirs"]:
            cat_items.extend(_extract_csharp_exports(repo_root, cd, slug, doc_idx))
        for jp in cat["java_pkgs"]:
            cat_items.extend(_extract_java_exports(repo_root, jp, slug, doc_idx))
        for gf in cat.get("go_files", []):
            mapped_go_files.add(gf)
            cat_items.extend(_extract_go_exports(repo_root, gf, slug, doc_idx))

        by_category[slug] = cat_items
        if slug != "cli-commands":
            all_items.extend(cat_items)
        else:
            all_items.extend(cat_items[len(cli_items):])

    # Automatically ingest any additional non-test `go/synop/*.go` files into `tensor-compute`.
    go_dir = repo_root / "go" / "synop"
    if go_dir.exists():
        for extra_go in sorted(go_dir.glob("*.go")):
            if extra_go.name.endswith("_test.go") or extra_go.name in mapped_go_files:
                continue
            extra_items = _extract_go_exports(repo_root, extra_go.name, "tensor-compute", doc_idx)
            by_category.setdefault("tensor-compute", []).extend(extra_items)
            all_items.extend(extra_items)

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
# 5. PyTorch-Style Reference Page HTML Builders (Detailed Individual Cards)
# ============================================================================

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
        go_s = ", ".join(f"<code>{g}</code>" for g in cat.get("go_files", [])) or "—"
        mod_rows.append(
            f'<tr><td><a href="{cat["slug"]}.html"><strong>{html.escape(title)}</strong></a></td>'
            f'<td>{rust_s}</td><td>{py_s}</td><td>{ts_s}</td><td>{cpp_s}</td><td>{cs_s}</td><td>{jv_s}</td><td>{go_s}</td></tr>'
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
        <th>Go (cgo)</th>
      </tr>
    </thead>
    <tbody>{"".join(mod_rows)}</tbody>
  </table>
</div>
"""


def _render_api_entry_card(entry: dict[str, Any], lang: str, rui: dict[str, str], copy_label: str) -> str:
    desc_txt = entry["ko"] if lang == "ko" else entry["en"]
    params_txt = entry["params_ko"] if lang == "ko" else entry["params_en"]
    call_meta = [
        ("rs", "Rust", "badge-rust"),
        ("py", "Python", "badge-python"),
        ("ts", "TypeScript", "badge-ts"),
        ("cpp", "C++20", "badge-cpp"),
        ("cs", "C# / Unity", "badge-csharp"),
        ("java", "Java 23", "badge-java"),
    ]
    call_cells = []
    for k, lbl, cls in call_meta:
        val = entry["calls"].get(k, "—")
        call_cells.append(
            f'<div class="api-lang-cell">'
            f'<div class="api-lang-top"><span class="lang-badge {cls}">{lbl}</span>'
            f'<button class="copy-mini" data-copy-text="{html.escape(val)}" type="button">{html.escape(copy_label)}</button></div>'
            f'<code>{html.escape(val)}</code></div>'
        )
    ex_html = (
        f'<details class="api-ex-fold"><summary>{html.escape(rui["lbl_example"])}</summary>'
        f'<div class="code-block"><div class="code-bar"><span class="code-lang">example</span>'
        f'<button class="copy-btn" data-copy type="button">{html.escape(copy_label)}</button></div>'
        f'<pre><code>{html.escape(entry["example"])}</code></pre></div></details>'
        if entry.get("example")
        else ""
    )
    return f"""
<article class="api-entry">
  <div class="api-entry-head">
    <div class="api-entry-title"><code>{html.escape(entry["name"])}</code> <span class="pill">{html.escape(entry["kind"])}</span></div>
    <span class="pill pill-accent">PyTorch: {html.escape(entry["pytorch"])}</span>
  </div>
  <div class="api-sig-bar"><span class="api-meta-lbl">{html.escape(rui["lbl_sig"])}</span> <code>{html.escape(entry["sig"])}</code></div>
  <p class="api-desc">{html.escape(desc_txt)}</p>
  <div class="api-params"><strong>{html.escape(rui["lbl_params"])}:</strong> {html.escape(params_txt)}</div>
  <div class="api-meta-lbl" style="margin:0.7rem 0 0.35rem;">{html.escape(rui["lbl_langs"])}</div>
  <div class="api-lang-grid">{"".join(call_cells)}</div>
  {ex_html}
</article>
"""


def build_reference_category_body(
    lang: str,
    cat: dict[str, Any],
    sym_data: dict[str, Any],
    root_base: str,
    copy_label: str,
) -> tuple[str, str]:
    """Returns (body_html, extra_script_html) for a single fine-grained PyTorch-style category page."""
    rui = REF_UI.get(lang, REF_UI["en"])
    slug = cat["slug"]
    title = cat["titles"].get(lang, cat["titles"]["en"])
    desc = cat["descs"].get(lang, cat["descs"]["en"])
    guide_slug = cat.get("guide_slug", "01-getting-started")

    # 1. Synchronized 7-language Import Cheat-Sheet
    tab_meta = [
        ("rs", "Rust", "rust"),
        ("py", "Python", "python"),
        ("ts", "TypeScript", "typescript"),
        ("cpp", "C++20", "cpp"),
        ("cs", "C# / Unity", "csharp"),
        ("java", "Java 23 / KMP", "java"),
        ("go", "Go (cgo)", "go"),
    ]
    btns, panels = [], []
    for idx, (k, lbl, code_lang) in enumerate(tab_meta):
        snippet = cat["imports"].get(k, 'import "github.com/synop-rs/SynOP/go/synop"' if k == "go" else "")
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

    # 2. Detailed Individual Command / API Specification Cards
    cards_sections: list[str] = []
    if slug == "cli-commands":
        cards_sections.append(f'<p>{html.escape(rui["sec_cli_desc"])}</p>')
        for grp in CLI_COMMAND_GROUPS:
            gtitle = grp["group_ko"] if lang == "ko" else grp["group_en"]
            cards_sections.append(f'<h3>{html.escape(gtitle)}</h3>')
            for row in grp["rows"]:
                rdesc = row["ko"] if lang == "ko" else row["en"]
                cards_sections.append(
                    f'<article class="api-entry">'
                    f'<div class="api-entry-head">'
                    f'<span class="pill pill-accent">{html.escape(row["target"])}</span>'
                    f'<button class="copy-mini" data-copy-text="{html.escape(row["cmd"])}" type="button">{html.escape(copy_label)}</button>'
                    f'</div>'
                    f'<div class="api-sig-bar"><code>{html.escape(row["cmd"])}</code></div>'
                    f'<p class="api-desc">{html.escape(rdesc)}</p>'
                    f'<div class="api-params"><strong>Note:</strong> {html.escape(row["flags"])}</div>'
                    f'</article>'
                )
    else:
        for block in API_CARDS.get(slug, []):
            stitle = block["sub_ko"] if lang == "ko" else block["sub_en"]
            cards_sections.append(f'<h3>{html.escape(stitle)}</h3>')
            for entry in block["entries"]:
                cards_sections.append(_render_api_entry_card(entry, lang, rui, copy_label))

    # 3. Live-Extracted Full Symbol Directory with Language Filter Pills & Real Signatures/Descriptions
    cat_items = sym_data["by_category"].get(slug, [])
    lang_counts: dict[str, int] = {}
    for it in cat_items:
        lang_counts[it["lang"]] = lang_counts.get(it["lang"], 0) + 1

    pill_btns = [
        f'<button class="lang-pill active" data-lang-filter="all" type="button">'
        f'{html.escape(rui["all_langs"])} ({len(cat_items):,})</button>'
    ]
    for k, lbl, _ in LANG_SPECS:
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
<div class="ref-top-links">
  <a href="index.html">&larr; {html.escape(rui["master_title"])}</a>
  <a class="pill pill-accent" href="../guides/{guide_slug}.html">{html.escape(rui["lbl_guide_link"])} &rarr;</a>
</div>
<h1>{html.escape(title)}</h1>
<p>{html.escape(desc)}</p>
{imports_html}
<h2>{html.escape(rui["sec_commands"])}</h2>
{"".join(cards_sections)}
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
    csharp: ["C# / Unity", "badge-csharp"], java: ["Java 23 / KMP", "badge-java"],
    go: ["Go (cgo)", "badge-go"]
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
      return (x.name + " " + (x.sig || "") + " " + (x.desc || "") + " " + x.module + " " + x.kind).toLowerCase().includes(q);
    }});
    const limit = 300;
    countEl.textContent = filtered.length > limit
      ? `{rui["showing"]} ${{limit}} / ${{filtered.length}} {rui["items"]}`
      : `${{filtered.length}} {rui["items"]}`;
    tbody.innerHTML = filtered.slice(0, limit).map((x) => {{
      const [lbl, cls] = badgeMap[x.lang] || [x.lang, ""];
      const copyVal = x.lang === "cli" ? x.name : (x.usage || x.name);
      return `<tr>
        <td><span class="lang-badge ${{cls}}">${{esc(lbl)}}</span></td>
        <td>
          <div class="cmd-cell"><code>${{esc(x.sig || x.name)}}</code><button class="copy-mini" data-copy-text="${{esc(copyVal)}}" type="button">{html.escape(rui['copy'])}</button></div>
          <div class="cell-sub">${{esc(x.desc || x.usage)}}</div>
        </td>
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
