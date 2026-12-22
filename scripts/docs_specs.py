#!/usr/bin/env python3
"""Per-symbol PyTorch-style Reference Spec loader, validator, and 7-part HTML renderer.

Loads canonical JSON specifications from `docs/reference_specs/<category>/<slug>.json`
and renders dedicated pages at `/reference/<category>/<slug>.html` (and `/<lang>/...`).
Also loads standalone concept guides from `docs/concepts/*.md` (+ `docs/i18n/<lang>/concepts/*.md`).
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Callable


CONCEPTS_META: list[dict[str, Any]] = [
    {
        "slug": "os-pal-and-dynamic-dlopen",
        "titles": {
            "en": "What Is OS PAL & Runtime dlopen?",
            "ko": "OS PAL과 런타임 dlopen이란 무엇인가?",
            "fr": "Qu'est-ce que l'OS PAL et dlopen à l'exécution ?",
            "de": "Was ist OS PAL & Runtime-dlopen?",
            "es": "¿Qué es OS PAL y dlopen en tiempo de ejecución?",
            "zh": "什么是 OS PAL 与运行时 dlopen？",
        },
        "descs": {
            "en": "Why SynOP compiles with zero vendor SDKs, discovers GPU drivers dynamically, guards fork(), and jails file paths.",
            "ko": "벤더 SDK 없이 단일 바이너리로 빌드하고 실행 시 GPU 드라이버를 탐색하며 fork()·경로 탈출을 막는 레이어 0 방화벽",
            "fr": "Pourquoi SynOP compile sans SDK constructeur, charge les pilotes GPU dynamiquement, protège fork() et confine les chemins de fichiers.",
            "de": "Warum SynOP ohne Vendor-SDKs kompiliert, GPU-Treiber dynamisch lädt, fork() absichert und Dateipfade einsperrt.",
            "es": "Por qué SynOP compila sin SDKs del fabricante, carga controladores GPU dinámicamente, protege fork() y confina rutas de archivo.",
            "zh": "SynOP 为何无需厂商 SDK 编译、如何动态加载 GPU 驱动、防护 fork() 并限制文件路径。",
        },
        "category": "hal-hardware",
    },
    {
        "slug": "compile-time-typestates-and-numeric-safety",
        "titles": {
            "en": "What Are Typestates & Physical NULL/NaN/Inf Elimination?",
            "ko": "타입스테이트와 NULL·NaN·Inf 물리적 배제란 무엇인가?",
            "fr": "Qu'est-ce que les typestates et l'élimination de NULL/NaN/Inf ?",
            "de": "Was sind Typestates & physische NULL/NaN/Inf-Eliminierung?",
            "es": "¿Qué son los typestates y la eliminación física de NULL/NaN/Inf?",
            "zh": "什么是类型状态与 NULL/NaN/Inf 物理消除？",
        },
        "descs": {
            "en": "How zero-byte PhantomData markers, domain scalars, 4B DeviceNumericStatus, and affine VerifiedGrads prevent silent bugs.",
            "ko": "0바이트 팬텀 마커, 도메인 스칼라, 4B 래치, 아핀 VerifiedGrads가 조용한 수치 붕괴를 컴파일 타임에 막는 원리",
            "fr": "Comment les marqueurs PhantomData de 0 octet, les scalaires de domaine, DeviceNumericStatus 4 o et VerifiedGrads affine empêchent les bogues silencieux.",
            "de": "Wie 0-Byte-PhantomData-Marker, Domänenskalare, 4B DeviceNumericStatus und affine VerifiedGrads stille Fehler verhindern.",
            "es": "Cómo los marcadores PhantomData de 0 bytes, escalares de dominio, DeviceNumericStatus de 4 B y VerifiedGrads afín evitan errores silenciosos.",
            "zh": "0 字节 PhantomData 标记、域标量、4B DeviceNumericStatus 与仿射 VerifiedGrads 如何在编译期阻断静默数值崩溃。",
        },
        "category": "safety-types",
    },
    {
        "slug": "quantization-and-philox-determinism",
        "titles": {
            "en": "What Are Quantization Codecs, TurboQuant & Keyed Philox PRNG?",
            "ko": "양자화 코덱(FP8/GGUF/NF4/TurboQuant)과 키 기반 Philox 난수란 무엇인가?",
            "fr": "Qu'est-ce que la quantification, TurboQuant et Philox PRNG ?",
            "de": "Was sind Quantisierungs-Codecs, TurboQuant & Philox PRNG?",
            "es": "¿Qué son los códecs de cuantización, TurboQuant y Philox PRNG?",
            "zh": "什么是量化编解码器、TurboQuant 与基于密钥的 Philox 随机数？",
        },
        "descs": {
            "en": "How 33 ScalarDTypes, 9 FP8 formats, 26 block-quant schemes, Philox-rotated TurboQuant (Lloyd-Max + 1-bit QJL), and counter-based Philox 4x32-10 ensure bit-exact runs.",
            "ko": "33종 ScalarDType, 9종 FP8, 26종 블록 양자화, Philox 직교 회전 기반 TurboQuant(Lloyd-Max + 1비트 QJL)와 카운터 기반 Philox 4x32-10의 비트 단위 재현성 설계",
            "fr": "Comment 33 ScalarDType, 9 formats FP8, 26 schémas par bloc, TurboQuant (rotation Philox + Lloyd-Max + QJL 1 bit) et Philox 4x32-10 garantissent une reproductibilité bit à bit.",
            "de": "Wie 33 ScalarDTypes, 9 FP8-Formate, 26 Block-Quant-Schemata, Philox-rotiertes TurboQuant (Lloyd-Max + 1-Bit-QJL) und Philox 4x32-10 bitgenaue Läufe sichern.",
            "es": "Cómo 33 ScalarDTypes, 9 formatos FP8, 26 esquemas por bloque, TurboQuant con rotación Philox (Lloyd-Max + QJL de 1 bit) y Philox 4x32-10 garantizan ejecuciones exactas bit a bit.",
            "zh": "33 种 ScalarDType、9 种 FP8 格式、26 种分块量化、基于 Philox 正交旋转的 TurboQuant（Lloyd-Max + 1-bit QJL）与 Philox 4x32-10 如何确保比特级可复现。",
        },
        "category": "dtype-opschema",
    },
    {
        "slug": "dense-tensor-and-caching-allocator",
        "titles": {
            "en": "What Is DenseTensor & CachingAllocator?",
            "ko": "DenseTensor와 CachingAllocator란 무엇인가?",
            "fr": "Qu'est-ce que DenseTensor et CachingAllocator ?",
            "de": "Was sind DenseTensor & CachingAllocator?",
            "es": "¿Qué son DenseTensor y CachingAllocator?",
            "zh": "什么是 DenseTensor 与 CachingAllocator？",
        },
        "descs": {
            "en": "How power-of-two buffer pooling, RAII PooledBuffer, strides, broadcasting, and ComputeContext eliminate allocator thrashing.",
            "ko": "2의 거듭제곱 버퍼 풀링, RAII PooledBuffer, 스트라이드·브로드캐스팅, ComputeContext가 할당 오버헤드를 제거하는 원리",
            "fr": "Comment le pooling de tampons en puissance de deux, RAII PooledBuffer, les strides, le broadcasting et ComputeContext éliminent la fragmentation.",
            "de": "Wie Zweierpotenz-Buffer-Pooling, RAII PooledBuffer, Strides, Broadcasting und ComputeContext Allokator-Overhead eliminieren.",
            "es": "Cómo el pooling de búferes en potencia de dos, RAII PooledBuffer, strides, broadcasting y ComputeContext eliminan la sobrecarga del asignador.",
            "zh": "2 的幂次缓冲池、RAII PooledBuffer、步幅、广播与 ComputeContext 如何消除内存分配抖动。",
        },
        "category": "tensor-compute",
    },
    {
        "slug": "sequence-mixing-and-attention",
        "titles": {
            "en": "Sequence Mixing & Attention Architectures",
            "ko": "시퀀스 믹싱과 어텐션 아키텍처",
            "fr": "Architectures de mélange séquentiel et d'attention",
            "de": "Sequenz-Mixing- und Attention-Architekturen",
            "es": "Arquitecturas de mezcla secuencial y atención",
            "zh": "序列混合与注意力架构",
        },
        "descs": {
            "en": "Unified SequenceMixer design spanning Softmax/FlashAttention (GQA/MLA/RoPE), O(1)-state Linear Attention (DeltaNet/GDN/KDA/Mamba-2 SSD), SSMs, and vision/multimodal/3D geometric attention.",
            "ko": "Softmax·FlashAttention(GQA·MLA·RoPE), O(1) 상태 선형 어텐션(DeltaNet·GDN·KDA·Mamba-2 SSD), SSM, 비전·멀티모달·3D 기하 어텐션을 통합하는 시퀀스 믹싱 설계",
            "fr": "Conception unifiée SequenceMixer couvrant Softmax/FlashAttention (GQA/MLA/RoPE), l'attention linéaire à état O(1) (DeltaNet/GDN/KDA/Mamba-2 SSD), les SSM et l'attention vision/multimodale/3D.",
            "de": "Einheitliches SequenceMixer-Design für Softmax/FlashAttention (GQA/MLA/RoPE), O(1)-State Linear Attention (DeltaNet/GDN/KDA/Mamba-2 SSD), SSMs sowie Vision-/Multimodal-/3D-Attention.",
            "es": "Diseño unificado SequenceMixer que abarca Softmax/FlashAttention (GQA/MLA/RoPE), atención lineal con estado O(1) (DeltaNet/GDN/KDA/Mamba-2 SSD), SSM y atención visual/multimodal/3D.",
            "zh": "统一 SequenceMixer 设计：涵盖 Softmax/FlashAttention（GQA/MLA/RoPE）、O(1) 状态线性注意力（DeltaNet/GDN/KDA/Mamba-2 SSD）、SSM 以及视觉/多模态/3D 几何注意力。",
        },
        "category": "nn-layers",
    },
    {
        "slug": "multimodal-and-domain-architectures",
        "titles": {
            "en": "Multimodal Generation & Domain Extension Architectures",
            "ko": "멀티모달 생성과 도메인 확장 아키텍처",
            "fr": "Génération multimodale et architectures d'extension par domaine",
            "de": "Multimodale Generierung & Domänen-Erweiterungsarchitekturen",
            "es": "Generación multimodal y arquitecturas de extensión por dominio",
            "zh": "多模态生成与领域扩展架构",
        },
        "descs": {
            "en": "How SynOP unifies image/video/audio generation (MMDiT, CausalConv3d, Conformer, Snake), 3DGS/HashGrid NeRF, protein SE(3) IPA/Triangle, and GNNs on one core.",
            "ko": "단일 DenseTensor·PortModule 코어 위에 이미지·비디오·오디오 생성, 3DGS/NeRF, 단백질 SE(3) 기하, GNN을 통합하는 도메인 확장 구조",
            "fr": "Comment SynOP unifie la génération image/vidéo/audio (MMDiT, CausalConv3d, Conformer), 3DGS/NeRF, la géométrie SE(3) protéique et les GNN sur un noyau unique.",
            "de": "Wie SynOP Bild-/Video-/Audio-Generierung (MMDiT, CausalConv3d, Conformer), 3DGS/NeRF, Protein-SE(3)-Geometrie und GNNs auf einem Kern vereint.",
            "es": "Cómo SynOP unifica generación de imagen/video/audio (MMDiT, CausalConv3d, Conformer), 3DGS/NeRF, geometría SE(3) de proteínas y GNN sobre un solo núcleo.",
            "zh": "SynOP 如何在统一核心上集成图像/视频/音频生成（MMDiT、CausalConv3d、Conformer）、3DGS/NeRF、蛋白质 SE(3) 几何与 GNN。",
        },
        "category": "domains-multimodal",
    },
    {
        "slug": "distributed-parallelism-and-fsdp2",
        "titles": {
            "en": "Distributed Parallelism, DeviceMesh & FSDP2",
            "ko": "분산 병렬화와 DeviceMesh · FSDP2",
            "fr": "Parallélisme distribué, DeviceMesh et FSDP2",
            "de": "Verteilte Parallelität, DeviceMesh & FSDP2",
            "es": "Paralelismo distribuido, DeviceMesh y FSDP2",
            "zh": "分布式并行、DeviceMesh 与 FSDP2",
        },
        "descs": {
            "en": "Composable N-D parallelism over DeviceMesh and DTensor: FSDP2/HSDP, Tensor/Sequence, Ring & Ulysses Context Parallel, MoE Expert Parallel, 1F1B Pipeline, and dynamic NCCL.",
            "ko": "DeviceMesh·DTensor 기반 조합형 N차원 분산 학습: FSDP2/HSDP, Tensor·Sequence, Ring·Ulysses Context Parallel, MoE Expert, 1F1B Pipeline과 동적 NCCL 로딩",
            "fr": "Parallélisme N-D composable sur DeviceMesh et DTensor : FSDP2/HSDP, Tensor/Sequence, Ring & Ulysses CP, MoE Expert, Pipeline 1F1B et NCCL dynamique.",
            "de": "Komponierbare N-D-Parallelität über DeviceMesh und DTensor: FSDP2/HSDP, Tensor/Sequence, Ring & Ulysses CP, MoE Expert, 1F1B Pipeline und dynamisches NCCL.",
            "es": "Paralelismo N-D componible sobre DeviceMesh y DTensor: FSDP2/HSDP, Tensor/Sequence, Ring y Ulysses CP, MoE Expert, Pipeline 1F1B y NCCL dinámico.",
            "zh": "基于 DeviceMesh 与 DTensor 的可组合 N 维并行：FSDP2/HSDP、张量/序列并行、Ring 与 Ulysses 上下文并行、MoE 专家并行、1F1B 流水线与动态 NCCL。",
        },
        "category": "graph-dist-io",
    },
    {
        "slug": "hardware-dtype-compatibility-guard",
        "titles": {
            "en": "Hardware, CUDA & NCCL DType Compatibility Guard",
            "ko": "하드웨어·CUDA·NCCL DType 호환성 가드와 이종 클러스터 협상",
            "fr": "Garde de compatibilité DType matériel, CUDA et NCCL",
            "de": "Hardware-, CUDA- & NCCL-DType-Kompatibilitätswächter",
            "es": "Guardia de compatibilidad DType de hardware, CUDA y NCCL",
            "zh": "硬件、CUDA 与 NCCL DType 兼容性守卫与异构集群协商",
        },
        "descs": {
            "en": "How SynOP prevents PTX/NCCL DType crashes across GPU generations (Volta to Blackwell, ROCm, Metal), toolkit versions, and heterogeneous clusters.",
            "ko": "GPU 세대(Volta~Blackwell·ROCm·Metal), CUDA/NCCL 버전, 이종 클러스터 환경에서 DType 충돌과 PTX/집합 통신 장애를 사전에 차단하는 작동 원리",
            "fr": "Comment SynOP prévient les erreurs PTX/NCCL de DType selon les générations GPU (Volta à Blackwell, ROCm, Metal), les toolkits et les clusters hétérogènes.",
            "de": "Wie SynOP PTX-/NCCL-DType-Konflikte über GPU-Generationen (Volta bis Blackwell, ROCm, Metal), Toolkit-Versionen und heterogene Cluster verhindert.",
            "es": "Cómo SynOP evita fallos PTX/NCCL de DType entre generaciones de GPU (Volta a Blackwell, ROCm, Metal), toolkits y clústeres heterogéneos.",
            "zh": "SynOP 如何在跨代 GPU（Volta 至 Blackwell、ROCm、Metal）、CUDA/NCCL 版本与异构集群中事前阻断 DType 冲突与 PTX/通信故障。",
        },
        "category": "graph-dist-io",
    },
    {
        "slug": "eager-tape-vs-static-ssa-graph",
        "titles": {
            "en": "What Is Eager Tape Autograd vs Static SSA IrGraph?",
            "ko": "Eager Tape 자동미분 vs 정적 SSA IrGraph란 무엇인가?",
            "fr": "Autograd Eager Tape vs IrGraph SSA statique ?",
            "de": "Was ist Eager-Tape-Autograd vs. statischer SSA-IrGraph?",
            "es": "¿Qué es Autograd Eager Tape vs IrGraph SSA estático?",
            "zh": "什么是 Eager Tape 自动微分与静态 SSA IrGraph？",
        },
        "descs": {
            "en": "When to use dynamic reverse-mode Tape/VJP vs compiled SSA IrGraph with DCE, CSE, fusion, static memory planning, and CUDA Graphs.",
            "ko": "동적 역방향 Tape/VJP와 DCE·CSE·융합·정적 메모리 플래닝·CUDA Graph 기반 SSA IrGraph의 차이와 선택 기준",
            "fr": "Quand choisir Tape/VJP dynamique ou IrGraph SSA compilé avec DCE, CSE, fusion, planification mémoire statique et CUDA Graphs.",
            "de": "Wann dynamisches Reverse-Mode Tape/VJP vs. kompiliertes SSA-IrGraph mit DCE, CSE, Fusion, statischer Speicherplanung und CUDA Graphs passt.",
            "es": "Cuándo usar Tape/VJP dinámico en modo inverso frente a IrGraph SSA compilado con DCE, CSE, fusión, planificación estática y CUDA Graphs.",
            "zh": "何时使用动态反向 Tape/VJP，以及何时选择带 DCE、CSE、融合、静态内存规划与 CUDA Graph 的编译式 SSA IrGraph。",
        },
        "category": "graph-dist-io",
    },
    {
        "slug": "paged-kv-and-radix-prefix-cache",
        "titles": {
            "en": "What Are Paged KV Cache & Radix Prefix Reuse?",
            "ko": "Paged KV 캐시와 Radix 프리픽스 재사용이란 무엇인가?",
            "fr": "Qu'est-ce que le cache KV paginé et Radix Prefix ?",
            "de": "Was sind Paged-KV-Cache & Radix-Prefix-Wiederverwendung?",
            "es": "¿Qué son Paged KV Cache y reutilización Radix Prefix?",
            "zh": "什么是分页 KV 缓存与 Radix 前缀复用？",
        },
        "descs": {
            "en": "How block-paged KV pools (including 3/4-bit TurboQuant KV layouts) eliminate fragmentation and radix trees safely share system prompts across concurrent requests.",
            "ko": "블록 페이징 KV 풀(3·4비트 TurboQuant 포함 9종 레이아웃)이 메모리 단편화를 없애고 라딕스 트리가 공통 프롬프트를 요청 간 안전하게 공유하는 원리",
            "fr": "Comment les pools KV paginés (dont TurboQuant 3/4 bits) éliminent la fragmentation et comment les arbres radix partagent les prompts système entre requêtes.",
            "de": "Wie block-paginierte KV-Pools (inkl. 3/4-Bit-TurboQuant) Fragmentierung vermeiden und Radix-Bäume System-Prompts sicher über parallele Anfragen teilen.",
            "es": "Cómo los pools KV paginados (incluyendo TurboQuant de 3/4 bits) eliminan la fragmentación y los árboles radix comparten prompts de sistema de forma segura.",
            "zh": "分块分页 KV 池（含 3/4-bit TurboQuant 等 9 种布局）如何消除显存碎片，以及基数树如何在并发请求间安全共享系统提示词。",
        },
        "category": "model-serve",
    },
    {
        "slug": "zero-pickle-safetensors-and-gguf",
        "titles": {
            "en": "What Are Zero-Pickle Safetensors & GGUF Formats?",
            "ko": "제로 피클 Safetensors와 GGUF 포맷이란 무엇인가?",
            "fr": "Qu'est-ce que Safetensors sans pickle et GGUF ?",
            "de": "Was sind Zero-Pickle-Safetensors & GGUF-Formate?",
            "es": "¿Qué son los formatos Safetensors sin pickle y GGUF?",
            "zh": "什么是零 Pickle Safetensors 与 GGUF 格式？",
        },
        "descs": {
            "en": "Why SynOP parses Safetensors v1 and GGUF v3 headers safely in pure Rust with strict bounds, alignment, and non-finite checks.",
            "ko": "임의 코드 실행(pickle) 없이 순수 Rust로 Safetensors v1·GGUF v3의 범위·정렬·유한성을 검증해 로드하는 구조",
            "fr": "Pourquoi SynOP analyse les en-têtes Safetensors v1 et GGUF v3 en Rust pur avec bornes strictes, alignement et contrôle de finitude.",
            "de": "Warum SynOP Safetensors-v1- und GGUF-v3-Header in reinem Rust mit strengen Grenzen, Ausrichtung und Finitheitsprüfungen lädt.",
            "es": "Por qué SynOP analiza cabeceras Safetensors v1 y GGUF v3 en Rust puro con límites estrictos, alineación y comprobación de valores finitos.",
            "zh": "SynOP 为何在纯 Rust 中安全解析 Safetensors v1 与 GGUF v3 文件头，并执行严格的边界、对齐与有限性校验。",
        },
        "category": "graph-dist-io",
    },
    {
        "slug": "hub-and-spoke-ir-vs-ast-rewriter",
        "titles": {
            "en": "What Is Hub-and-Spoke IR vs Surgical AST Rewriting?",
            "ko": "중앙 허브 IR (N→SynOP→N) vs 정밀 AST 재작성기란 무엇인가?",
            "fr": "Qu'est-ce que l'IR Hub-and-Spoke vs réécriture AST ?",
            "de": "Was ist Hub-and-Spoke-IR vs. chirurgisches AST-Rewriting?",
            "es": "¿Qué es IR Hub-and-Spoke vs reescritura AST quirúrgica?",
            "zh": "什么是中心枢纽 IR 与外科手术式 AST 重写？",
        },
        "descs": {
            "en": "Why N->SynOP->N replaces 42 pairwise bridges with 14 spokes, and when mode='auto' chooses Canonical IR vs the 58-op AST rewriter.",
            "ko": "42개 쌍별 변환기를 14개 스포크로 줄이는 이유와 정적 모델 IR·동적 제어 흐름 AST 재작성 자동 분기 원리",
            "fr": "Pourquoi N->SynOP->N remplace 42 ponts par paires par 14 rayons et comment mode='auto' choisit entre l'IR canonique et la réécriture AST à 58 ops.",
            "de": "Warum N->SynOP->N 42 Paarbrücken durch 14 Speichen ersetzt und wann mode='auto' kanonisches IR vs. 58-Op-AST-Rewriter wählt.",
            "es": "Por qué N->SynOP->N reemplaza 42 puentes por pares con 14 radios y cuándo mode='auto' elige IR canónico o el reescritor AST de 58 ops.",
            "zh": "N->SynOP->N 为何用 14 条辐条替代 42 个两两桥接器，以及 mode='auto' 如何在规范 IR 与 58 算子 AST 重写器之间切换。",
        },
        "category": "translate-hub",
    },
    {
        "slug": "diagnostics-and-safety",
        "titles": {
            "en": "Diagnostics Suite: Gradient Health, Numeric Safety & JacobianLens",
            "ko": "종합 진단 도구: 기울기 폭발·수치 이상 감지와 JacobianLens",
            "fr": "Suite de diagnostic : santé des gradients, sécurité numérique & JacobianLens",
            "de": "Diagnose-Suite: Gradientengesundheit, numerische Sicherheit & JacobianLens",
            "es": "Suite de diagnóstico: salud de gradientes, seguridad numérica y JacobianLens",
            "zh": "综合诊断套件：梯度爆炸检测、数值安全与 JacobianLens",
        },
        "descs": {
            "en": "Unified control across gradient explosion/vanishing, LLM logit entropy/overflow, DType conflicts, unsupported GPU ISAs, OS fallbacks, and JacobianLens.",
            "ko": "기울기 폭발/소실, LLM 출력 엔트로피·로짓 오버플로, DType 충돌, 기기/OS 미지원 명령어 폴백, JacobianLens를 통합 제어하는 종합 진단 체계",
            "fr": "Contrôle unifié : explosion des gradients, entropie des logits LLM, conflits DType, instructions GPU/OS non supportées et JacobianLens.",
            "de": "Einheitliche Kontrolle für Gradientenexplosion, LLM-Logit-Entropie, DType-Konflikte, nicht unterstützte GPU-/OS-Befehle und JacobianLens.",
            "es": "Control unificado para explosión de gradientes, entropía de logits LLM, conflictos DType, instrucciones GPU/OS no soportadas y JacobianLens.",
            "zh": "统一控制梯度爆炸/消失、LLM Logit 熵与溢出、DType 冲突、不支持的 GPU/OS 指令回退与 JacobianLens。",
        },
        "category": "diagnostics-inspect",
    },
    {
        "slug": "multi-language-abi",
        "titles": {
            "en": "Multi-Language Support & Cross-Language ABI",
            "ko": "다중 프로그래밍 언어 지원과 언어 간 ABI",
            "fr": "Support multi-langages et ABI inter-langages",
            "de": "Multi-Sprachunterstützung & sprachübergreifende ABI",
            "es": "Soporte multilenguaje y ABI entre lenguajes",
            "zh": "多编程语言支持与跨语言 ABI",
        },
        "descs": {
            "en": "How SynOP shares one Rust core across 6 programming languages via a cross-language C99 ABI, PanicFirewall, 1032B ErrorSlot, and 4-layer POD proofs (180 PODs).",
            "ko": "단일 Rust 코어를 6개 프로그래밍 언어에서 재작성 없이 안전하게 공유하기 위한 언어 간 C99 ABI 경계와 PanicFirewall·1032B ErrorSlot·180개 4계층 POD 검증 구조",
            "fr": "Comment SynOP partage un cœur Rust unique entre 6 langages via une ABI C99, PanicFirewall, ErrorSlot (1032 o) et la vérification de 180 POD.",
            "de": "Wie SynOP einen Rust-Kern über eine C99-ABI, PanicFirewall, 1032B-ErrorSlot und 4-Schichten-Prüfung (180 PODs) mit 6 Programmiersprachen teilt.",
            "es": "Cómo SynOP comparte un núcleo Rust en 6 lenguajes mediante una ABI C99, PanicFirewall, ErrorSlot (1032 B) y verificación de 180 POD.",
            "zh": "SynOP 如何通过跨语言 C99 ABI、PanicFirewall、1032B ErrorSlot 与 180 个 POD 的 4 层校验，让 6 种编程语言安全共享同一 Rust 核心。",
        },
        "category": "safety-types",
    },
]

SPEC_LABELS: dict[str, dict[str, str]] = {
    "en": {
        "why": "Why It Exists & When to Use",
        "sig_calls": "Signature & Cross-Language Call Syntax",
        "params": "Parameters",
        "returns": "Return Value",
        "errors": "Possible Errors & Guarantees",
        "internals": "Internal Behavior & Contracts",
        "formula": "Mathematical Formula",
        "diagram": "Architecture / Execution Flow",
        "examples": "Minimal Runnable Examples",
        "compare": "Anti-Pattern vs SynOP Guarantee",
        "related": "Related APIs & Guides",
        "cmd_usage": "Exact Shell Command",
        "prereq": "Prerequisites",
        "flags": "Flags & Environment Variables",
        "expected": "Expected Output",
        "trouble": "Common Failures & Fixes",
        "back_cat": "Back to Category Index",
        "th_flag": "Flag / Env",
        "th_desc": "Description",
        "th_symptom": "Symptom",
        "th_fix": "Fix",
        "th_name": "Name",
        "th_type": "Type",
        "th_default": "Default",
        "th_error": "Error / Status",
        "th_when": "Trigger Condition",
        "anti_pattern": "Anti-Pattern",
        "synop_guarantee": "SynOP Guarantee",
        "read_guide": "Architecture Guide",
        "dedicated_pages": "Dedicated Item Pages (1 Item = 1 Page)",
        "detail_btn": "Open full page",
        "concepts_title": "Concepts & Deep Primers",
        "concepts_sidebar": "Concepts (What Is X?)",
        "concepts_desc": "Focused architectural explainers answering 'what is it and why does SynOP build it this way?'",
        "locale_note": "Full prose for this deep reference page is currently authored in English & Korean; translated UI labels are shown around it.",
    },
    "ko": {
        "why": "왜 필요한가 & 언제 쓰는가",
        "sig_calls": "시그니처 및 언어별 정확한 호출법",
        "params": "파라미터 상세",
        "returns": "반환값",
        "errors": "발생 가능한 오류 및 보장",
        "internals": "내부 동작 및 불변식 계약",
        "formula": "핵심 수식",
        "diagram": "아키텍처 / 실행 흐름도",
        "examples": "최소 실행 예제",
        "compare": "잘못된 사용 vs SynOP 보장 패턴",
        "related": "관련 API 및 가이드",
        "cmd_usage": "정확한 실행 명령어",
        "prereq": "사전 요구 사항",
        "flags": "옵션 및 환경 변수 상세",
        "expected": "예상 출력",
        "trouble": "자주 발생하는 오류 및 해결",
        "back_cat": "카테고리 목록으로",
        "th_flag": "옵션 / 환경변수",
        "th_desc": "설명",
        "th_symptom": "증상",
        "th_fix": "해결 방법",
        "th_name": "이름",
        "th_type": "타입",
        "th_default": "기본값",
        "th_error": "오류 / 상태",
        "th_when": "발생 조건",
        "anti_pattern": "안티패턴",
        "synop_guarantee": "SynOP 보장",
        "read_guide": "상위 개념 가이드",
        "dedicated_pages": "개별 전용 문서 페이지 (1 항목 = 1 페이지)",
        "detail_btn": "상세 페이지 열기",
        "concepts_title": "핵심 개념 입문서",
        "concepts_sidebar": "개념 입문 (OO이란?)",
        "concepts_desc": "'그것이 무엇이고 왜 SynOP이 이렇게 설계했는가?'를 주제별로 명확히 설명하는 개념 문서입니다.",
        "locale_note": "",
    },
    "fr": {
        "concepts_title": "Concepts et guides fondamentaux",
        "concepts_sidebar": "Concepts (Qu'est-ce que ?)",
        "concepts_desc": "Explications ciblées d'architecture répondant à « qu'est-ce que c'est et pourquoi SynOP est-il conçu ainsi ? »",
        "why": "Pourquoi existe-t-il et quand l'utiliser",
        "sig_calls": "Signature et appels multi-langages",
        "params": "Paramètres",
        "returns": "Valeur de retour",
        "errors": "Erreurs possibles et garanties",
        "internals": "Fonctionnement interne et contrats",
        "formula": "Formule mathématique",
        "diagram": "Architecture / Flux d'exécution",
        "examples": "Exemples minimaux exécutables",
        "compare": "Anti-pattern vs garantie SynOP",
        "related": "APIs et guides associés",
        "cmd_usage": "Commande shell exacte",
        "prereq": "Prérequis",
        "flags": "Options et variables d'environnement",
        "expected": "Sortie attendue",
        "trouble": "Erreurs fréquentes et correctifs",
        "back_cat": "Retour à l'index des catégories",
        "read_guide": "Guide d'architecture",
        "dedicated_pages": "Fiches dédiées (1 élément = 1 page)",
        "detail_btn": "Ouvrir la fiche",
        "th_flag": "Option / Env",
        "th_desc": "Description",
        "th_symptom": "Symptôme",
        "th_fix": "Correctif",
        "th_name": "Nom",
        "th_type": "Type",
        "th_default": "Défaut",
        "th_error": "Erreur / Statut",
        "th_when": "Condition de déclenchement",
        "anti_pattern": "Anti-pattern",
        "synop_guarantee": "Garantie SynOP",
        "locale_note": "Le texte intégral de cette fiche de référence est actuellement rédigé en anglais et en coréen ; les libellés d'interface sont traduits.",
    },
    "de": {
        "concepts_title": "Konzepte & Grundlagen",
        "concepts_sidebar": "Konzepte (Was ist X?)",
        "concepts_desc": "Kompakte Architekturerklärungen zu der Frage: „Was ist das und warum baut SynOP es so?“",
        "why": "Warum es existiert & wann nutzen",
        "sig_calls": "Signatur & sprachübergreifender Aufruf",
        "params": "Parameter",
        "returns": "Rückgabewert",
        "errors": "Mögliche Fehler & Garantien",
        "internals": "Internes Verhalten & Verträge",
        "formula": "Mathematische Formel",
        "diagram": "Architektur / Ausführungsfluss",
        "examples": "Minimale ausführbare Beispiele",
        "compare": "Anti-Pattern vs. SynOP-Garantie",
        "related": "Verwandte APIs & Guides",
        "cmd_usage": "Exakter Shell-Befehl",
        "prereq": "Voraussetzungen",
        "flags": "Flags & Umgebungsvariablen",
        "expected": "Erwartete Ausgabe",
        "trouble": "Häufige Fehler & Lösungen",
        "back_cat": "Zurück zum Kategorieindex",
        "read_guide": "Architektur-Guide",
        "dedicated_pages": "Einzelseiten (1 Eintrag = 1 Seite)",
        "detail_btn": "Detailseite öffnen",
        "th_flag": "Flag / Env",
        "th_desc": "Beschreibung",
        "th_symptom": "Symptom",
        "th_fix": "Lösung",
        "th_name": "Name",
        "th_type": "Typ",
        "th_default": "Standard",
        "th_error": "Fehler / Status",
        "th_when": "Auslösebedingung",
        "anti_pattern": "Anti-Pattern",
        "synop_guarantee": "SynOP-Garantie",
        "locale_note": "Der vollständige Fließtext dieser Detailreferenz liegt derzeit auf Englisch und Koreanisch vor; die UI-Beschriftungen sind übersetzt.",
    },
    "es": {
        "concepts_title": "Conceptos y guías fundamentales",
        "concepts_sidebar": "Conceptos (¿Qué es X?)",
        "concepts_desc": "Explicaciones arquitectónicas centradas en «¿qué es y por qué SynOP lo diseña así?»",
        "why": "Por qué existe y cuándo usarlo",
        "sig_calls": "Firma y sintaxis entre lenguajes",
        "params": "Parámetros",
        "returns": "Valor de retorno",
        "errors": "Posibles errores y garantías",
        "internals": "Comportamiento interno y contratos",
        "formula": "Fórmula matemática",
        "diagram": "Arquitectura / Flujo de ejecución",
        "examples": "Ejemplos mínimos ejecutables",
        "compare": "Antipatrón vs garantía SynOP",
        "related": "APIs y guías relacionadas",
        "cmd_usage": "Comando exacto de terminal",
        "prereq": "Requisitos previos",
        "flags": "Opciones y variables de entorno",
        "expected": "Salida esperada",
        "trouble": "Fallos comunes y soluciones",
        "back_cat": "Volver al índice de categorías",
        "read_guide": "Guía de arquitectura",
        "dedicated_pages": "Páginas dedicadas (1 elemento = 1 página)",
        "detail_btn": "Abrir página completa",
        "th_flag": "Opción / Env",
        "th_desc": "Descripción",
        "th_symptom": "Síntoma",
        "th_fix": "Solución",
        "th_name": "Nombre",
        "th_type": "Tipo",
        "th_default": "Por defecto",
        "th_error": "Error / Estado",
        "th_when": "Condición de disparo",
        "anti_pattern": "Antipatrón",
        "synop_guarantee": "Garantía SynOP",
        "locale_note": "El texto completo de esta ficha de referencia está actualmente en inglés y coreano; las etiquetas de interfaz están traducidas.",
    },
    "zh": {
        "concepts_title": "核心概念入门",
        "concepts_sidebar": "概念入门（什么是 X？）",
        "concepts_desc": "聚焦架构原理，回答“它是什么，以及 SynOP 为何如此设计？”",
        "why": "为何需要与适用场景",
        "sig_calls": "签名与跨语言调用语法",
        "params": "参数详解",
        "returns": "返回值",
        "errors": "可能错误与保证",
        "internals": "内部行为与不变量契约",
        "formula": "数学公式",
        "diagram": "架构 / 执行流程",
        "examples": "最小可运行示例",
        "compare": "反模式 vs SynOP 保证",
        "related": "相关 API 与指南",
        "cmd_usage": "精确 Shell 命令",
        "prereq": "前置条件",
        "flags": "参数与环境变量",
        "expected": "预期输出",
        "trouble": "常见故障与修复",
        "back_cat": "返回分类索引",
        "read_guide": "架构指南",
        "dedicated_pages": "独立详情页（1 项 = 1 页）",
        "detail_btn": "打开详情页",
        "th_flag": "参数 / 环境变量",
        "th_desc": "说明",
        "th_symptom": "现象",
        "th_fix": "解决方法",
        "th_name": "名称",
        "th_type": "类型",
        "th_default": "默认值",
        "th_error": "错误 / 状态",
        "th_when": "触发条件",
        "anti_pattern": "反模式",
        "synop_guarantee": "SynOP 保证",
        "locale_note": "该参考详情页的完整正文目前提供英文与韩文版本；界面标签已本地化。",
    },
}


def _sl(lang: str) -> dict[str, str]:
    if lang in SPEC_LABELS:
        return {**SPEC_LABELS["en"], **SPEC_LABELS[lang]}
    return SPEC_LABELS["en"]


def _loc_text(val: Any, lang: str) -> str:
    if isinstance(val, dict):
        if lang in val and val[lang]:
            return str(val[lang])
        return str(val.get("en") or val.get("ko") or "")
    return str(val or "")


def _loc_field(row: dict[str, Any], base: str, lang: str) -> str:
    if row.get(f"{base}_{lang}"):
        return str(row[f"{base}_{lang}"])
    return str(row.get(f"{base}_en") or row.get(f"{base}_ko") or "")


def _apply_locale_overlay(data: dict[str, Any], lang: str, ov: dict[str, Any], groups_map: dict[str, str]) -> None:
    """Applies translated sidecar overlay strings into per-spec dict fields for `lang`."""
    g_en = data.get("group_en", "")
    if g_en and groups_map.get(g_en):
        data[f"group_{lang}"] = groups_map[g_en]
    for k in ("summary", "why", "internals"):
        if ov.get(k) and isinstance(data.get(k), dict):
            data[k][lang] = ov[k]
    if isinstance(ov.get("params"), list) and isinstance(data.get("params"), list):
        if len(ov["params"]) != len(data["params"]):
            raise ValueError(f"Overlay params length mismatch for {lang}/{data['category']}/{data['slug']}")
        for p, tr in zip(data["params"], ov["params"]):
            if tr:
                p[f"desc_{lang}"] = tr
    if ov.get("returns") and isinstance(data.get("returns"), dict):
        data["returns"][f"desc_{lang}"] = ov["returns"]
    if isinstance(ov.get("errors"), list) and isinstance(data.get("errors"), list):
        if len(ov["errors"]) != len(data["errors"]):
            raise ValueError(f"Overlay errors length mismatch for {lang}/{data['category']}/{data['slug']}")
        for e, tr in zip(data["errors"], ov["errors"]):
            if tr:
                e[f"when_{lang}"] = tr
    if isinstance(ov.get("compare"), dict) and isinstance(data.get("compare"), dict):
        for ck in ("bad_title", "good_title"):
            if ov["compare"].get(ck):
                data["compare"][f"{ck}_{lang}"] = ov["compare"][ck]
    if isinstance(ov.get("cli_meta"), dict) and isinstance(data.get("cli_meta"), dict):
        cm_ov = ov["cli_meta"]
        cm = data["cli_meta"]
        if cm_ov.get("prerequisites"):
            cm[f"prerequisites_{lang}"] = cm_ov["prerequisites"]
        if isinstance(cm_ov.get("flags"), list) and isinstance(cm.get("flags"), list):
            if len(cm_ov["flags"]) != len(cm["flags"]):
                raise ValueError(f"Overlay flags length mismatch for {lang}/{data['category']}/{data['slug']}")
            for fl, tr in zip(cm["flags"], cm_ov["flags"]):
                if tr:
                    fl[f"desc_{lang}"] = tr
        if isinstance(cm_ov.get("troubleshooting"), list) and isinstance(cm.get("troubleshooting"), list):
            if len(cm_ov["troubleshooting"]) != len(cm["troubleshooting"]):
                raise ValueError(f"Overlay troubleshooting length mismatch for {lang}/{data['category']}/{data['slug']}")
            for tr_row, tr_ov in zip(cm["troubleshooting"], cm_ov["troubleshooting"]):
                if tr_ov.get("symptom"):
                    tr_row[f"symptom_{lang}"] = tr_ov["symptom"]
                if tr_ov.get("fix"):
                    tr_row[f"fix_{lang}"] = tr_ov["fix"]
    data.setdefault("_translated_langs", set()).add(lang)


def load_all_specs(repo_root: Path) -> dict[str, list[dict[str, Any]]]:
    """Loads & sorts all JSON specs under `docs/reference_specs/<category>/<slug>.json`
    and merges optional sidecar locale overlays from `docs/i18n/<lang>/reference_specs/<category>.json`."""
    specs_root = repo_root / "docs" / "reference_specs"
    i18n_root = repo_root / "docs" / "i18n"
    extra_langs = ("fr", "de", "es", "zh")
    by_cat: dict[str, list[dict[str, Any]]] = {}
    if not specs_root.exists():
        return by_cat

    for cat_dir in sorted(p for p in specs_root.iterdir() if p.is_dir()):
        cat_slug = cat_dir.name
        items: list[dict[str, Any]] = []
        seen_slugs: set[str] = set()
        overlays: dict[str, dict[str, Any]] = {}
        for lg in extra_langs:
            ov_path = i18n_root / lg / "reference_specs" / f"{cat_slug}.json"
            if ov_path.exists():
                overlays[lg] = json.loads(ov_path.read_text(encoding="utf-8"))
        for jf in sorted(cat_dir.glob("*.json")):
            data = json.loads(jf.read_text(encoding="utf-8"))
            slug = data.get("slug") or jf.stem
            if slug in seen_slugs:
                raise ValueError(f"Duplicate reference spec slug '{slug}' in {cat_slug}")
            seen_slugs.add(slug)
            data["slug"] = slug
            data["category"] = cat_slug
            for req in ("name", "kind", "summary"):
                if req not in data:
                    raise ValueError(f"Missing required field '{req}' in {jf}")
            for lg, ov_cat in overlays.items():
                if slug in ov_cat and isinstance(ov_cat[slug], dict):
                    groups_map = ov_cat.get("_groups", {}) if isinstance(ov_cat.get("_groups"), dict) else {}
                    _apply_locale_overlay(data, lg, ov_cat[slug], groups_map)
            items.append(data)
        items.sort(key=lambda x: (str(x.get("group_en", "")), int(x.get("order", 999)), str(x.get("name", ""))))
        by_cat[cat_slug] = items
    return by_cat


def validate_specs(specs_by_cat: dict[str, list[dict[str, Any]]], valid_categories: set[str]) -> int:
    all_slugs: set[str] = set()
    total = 0
    for cat_slug, items in specs_by_cat.items():
        if cat_slug not in valid_categories:
            raise ValueError(f"Unknown spec category directory: {cat_slug}")
        for it in items:
            all_slugs.add(it["slug"])
            total += 1
    # Validate related links warn-safely (must exist in same or another loaded category)
    missing_related: list[tuple[str, str]] = []
    for cat_slug, items in specs_by_cat.items():
        for it in items:
            for rel in it.get("related", []):
                rel_slug = rel.split("/")[-1]
                if rel_slug not in all_slugs:
                    missing_related.append((f"{cat_slug}/{it['slug']}", rel))
    if missing_related:
        # Strict check prevents dead links between dedicated reference pages
        raise ValueError(f"Broken related spec links: {missing_related[:12]}")
    return total


def build_category_spec_index_html(
    cat_slug: str,
    specs: list[dict[str, Any]],
    lang: str,
) -> str:
    """Renders grouped cards linking each dedicated 1-item page inside `/reference/<cat>.html`."""
    if not specs:
        return ""
    lbls = _sl(lang)
    groups: dict[str, list[dict[str, Any]]] = {}
    group_order: list[str] = []
    for sp in specs:
        gtitle = _loc_field(sp, "group", lang) or "Items"
        if gtitle not in groups:
            groups[gtitle] = []
            group_order.append(gtitle)
        groups[gtitle].append(sp)

    out = [f'<h2>{html.escape(lbls["dedicated_pages"])} ({len(specs)})</h2>']
    for gtitle in group_order:
        out.append(f'<h3>{html.escape(gtitle)}</h3><div class="spec-grid">')
        for sp in groups[gtitle]:
            href = f'{cat_slug}/{sp["slug"]}.html'
            sum_txt = _loc_text(sp.get("summary"), lang)
            if len(sum_txt) > 130:
                sum_txt = sum_txt[:127] + "..."
            pt = sp.get("pytorch_equiv", "")
            pt_pill = f'<span class="pill pill-accent">PT: {html.escape(pt)}</span>' if pt else ""
            out.append(
                f'<a class="spec-card" href="{href}">'
                f'<div class="spec-card-top"><span class="pill">{html.escape(sp["kind"])}</span>{pt_pill}</div>'
                f'<div class="spec-card-name"><code>{html.escape(sp["name"])}</code></div>'
                f'<p class="spec-card-desc">{html.escape(sum_txt)}</p>'
                f'<span class="spec-card-cta">{html.escape(lbls["detail_btn"])} &rarr;</span>'
                f'</a>'
            )
        out.append("</div>")
    return "\n".join(out)


def render_spec_detail_body(
    spec: dict[str, Any],
    cat_meta: dict[str, Any],
    slug_to_cat: dict[str, tuple[str, str]],
    lang: str,
    copy_label: str,
    render_md_inline: Callable[[str], str],
    render_mermaid: Callable[[str, int], str],
    prev_spec: dict[str, Any] | None = None,
    next_spec: dict[str, Any] | None = None,
) -> str:
    """Renders a complete PyTorch-Docs 7-part dedicated page for ONE command, type, or function."""
    lbls = _sl(lang)
    cat_slug = spec["category"]
    cat_title = cat_meta["titles"].get(lang, cat_meta["titles"]["en"])
    is_cli = spec.get("kind") == "command"
    translated_langs = spec.get("_translated_langs", set())
    locale_banner = (
        f'<blockquote class="callout"><p>{html.escape(lbls["locale_note"])}</p></blockquote>'
        if lang not in ("en", "ko") and lang not in translated_langs and lbls.get("locale_note")
        else ""
    )

    # 1. Header Badges
    safety_tag = spec.get("safety", "")
    safety_pill = ""
    if safety_tag:
        s_cls = "pill-teal" if "forbid" in safety_tag or "zero" in safety_tag else "pill-accent"
        safety_pill = f'<span class="pill {s_cls}">{html.escape(safety_tag)}</span>'
    pt_equiv = spec.get("pytorch_equiv", "")
    pt_pill = f'<span class="pill pill-accent">PyTorch: {html.escape(pt_equiv)}</span>' if pt_equiv else ""
    mod_pill = f'<span class="pill">{html.escape(spec["module"])}</span>' if spec.get("module") else ""
    guide_slug = spec.get("guide_slug") or cat_meta.get("guide_slug", "")
    guide_link = (
        f'<a class="pill pill-accent" href="../../guides/{guide_slug}.html">{html.escape(lbls["read_guide"])} &rarr;</a>'
        if guide_slug
        else ""
    )

    parts: list[str] = [
        f'<div class="ref-top-links">'
        f'<a href="../{cat_slug}.html">&larr; {html.escape(cat_title)}</a>'
        f'{guide_link}'
        f'</div>',
        locale_banner,
        f'<div class="spec-hero-badges">'
        f'<span class="pill">{html.escape(spec["kind"])}</span>'
        f'{mod_pill}{safety_pill}{pt_pill}'
        f'</div>',
        f'<h1 class="spec-title"><code>{html.escape(spec["name"])}</code></h1>',
        f'<p class="spec-lead">{render_md_inline(_loc_text(spec.get("summary"), lang))}</p>',
    ]

    # 2. Why It Exists
    why_txt = _loc_text(spec.get("why"), lang)
    if why_txt:
        parts.append(f'<h2>{html.escape(lbls["why"])}</h2><p>{render_md_inline(why_txt)}</p>')

    # CLI Dedicated Layout
    if is_cli and spec.get("cli_meta"):
        cm = spec["cli_meta"]
        cmd_str = cm.get("cmd") or spec["name"]
        parts.append(
            f'<h2>{html.escape(lbls["cmd_usage"])}</h2>'
            f'<div class="code-block"><div class="code-bar">'
            f'<span class="code-lang">bash &middot; {html.escape(cm.get("target", "CLI"))}</span>'
            f'<button class="copy-btn" data-copy type="button">{html.escape(copy_label)}</button></div>'
            f'<pre><code>{html.escape(cmd_str)}</code></pre></div>'
        )
        prereq = _loc_field(cm, "prerequisites", lang)
        if prereq:
            parts.append(f'<h2>{html.escape(lbls["prereq"])}</h2><p>{render_md_inline(prereq)}</p>')
        flags = cm.get("flags", [])
        if flags:
            rows = "".join(
                f'<tr><td><code>{html.escape(f["flag"])}</code></td>'
                f'<td>{render_md_inline(_loc_field(f, "desc", lang))}</td></tr>'
                for f in flags
            )
            parts.append(
                f'<h2>{html.escape(lbls["flags"])}</h2>'
                f'<div class="table-wrap"><table><thead><tr><th>{html.escape(lbls["th_flag"])}</th><th>{html.escape(lbls["th_desc"])}</th></tr></thead>'
                f'<tbody>{rows}</tbody></table></div>'
            )
        exp_out = cm.get("expected_output", "")
        if exp_out:
            parts.append(
                f'<h2>{html.escape(lbls["expected"])}</h2>'
                f'<div class="code-block"><div class="code-bar"><span class="code-lang">output</span></div>'
                f'<pre><code>{html.escape(exp_out)}</code></pre></div>'
            )
        trouble = cm.get("troubleshooting", [])
        if trouble:
            trows = "".join(
                f'<tr><td>{render_md_inline(_loc_field(t, "symptom", lang))}</td>'
                f'<td>{render_md_inline(_loc_field(t, "fix", lang))}</td></tr>'
                for t in trouble
            )
            parts.append(
                f'<h2>{html.escape(lbls["trouble"])}</h2>'
                f'<div class="table-wrap"><table><thead><tr><th>{html.escape(lbls["th_symptom"])}</th><th>{html.escape(lbls["th_fix"])}</th></tr></thead>'
                f'<tbody>{trows}</tbody></table></div>'
            )
    else:
        # 3. Signature & Synchronized Cross-Language Call Syntax
        sig = spec.get("signature", "")
        calls = spec.get("calls", {})
        if sig or calls:
            parts.append(f'<h2>{html.escape(lbls["sig_calls"])}</h2>')
            if sig:
                parts.append(
                    f'<div class="api-sig-bar"><code>{html.escape(sig)}</code></div>'
                )
            if calls:
                call_meta = [
                    ("rs", "Rust", "badge-rust"),
                    ("py", "Python", "badge-python"),
                    ("ts", "TypeScript", "badge-ts"),
                    ("cpp", "C++20", "badge-cpp"),
                    ("c99", "C99 FFI", "badge-c99"),
                    ("cs", "C# / Unity", "badge-csharp"),
                    ("java", "Java 23", "badge-java"),
                ]
                cells = []
                for k, lbl, cls in call_meta:
                    if k not in calls or not calls[k]:
                        continue
                    v = str(calls[k])
                    cells.append(
                        f'<div class="api-lang-cell">'
                        f'<div class="api-lang-top"><span class="lang-badge {cls}">{lbl}</span>'
                        f'<button class="copy-mini" data-copy-text="{html.escape(v)}" type="button">{html.escape(copy_label)}</button></div>'
                        f'<code>{html.escape(v)}</code></div>'
                    )
                if cells:
                    parts.append(f'<div class="api-lang-grid">{"".join(cells)}</div>')

        # 4. Parameters, Return Value & Errors
        params = spec.get("params", [])
        if params:
            prows = "".join(
                f'<tr><td><code>{html.escape(p["name"])}</code></td>'
                f'<td><code>{html.escape(p.get("type", ""))}</code></td>'
                f'<td><code>{html.escape(p.get("default", "required"))}</code></td>'
                f'<td>{render_md_inline(_loc_field(p, "desc", lang))}</td></tr>'
                for p in params
            )
            parts.append(
                f'<h2>{html.escape(lbls["params"])}</h2>'
                f'<div class="table-wrap"><table><thead><tr>'
                f'<th>{html.escape(lbls["th_name"])}</th><th>{html.escape(lbls["th_type"])}</th><th>{html.escape(lbls["th_default"])}</th><th>{html.escape(lbls["th_desc"])}</th>'
                f'</tr></thead><tbody>{prows}</tbody></table></div>'
            )

        ret = spec.get("returns")
        if isinstance(ret, dict) and (ret.get("type") or ret.get("desc_en") or ret.get("desc_ko")):
            parts.append(
                f'<h2>{html.escape(lbls["returns"])}</h2>'
                f'<p><code>{html.escape(ret.get("type", ""))}</code> &mdash; '
                f'{render_md_inline(_loc_field(ret, "desc", lang))}</p>'
            )

        errors = spec.get("errors", [])
        if errors:
            erows = "".join(
                f'<tr><td><code>{html.escape(e["code"])}</code></td>'
                f'<td>{render_md_inline(_loc_field(e, "when", lang))}</td></tr>'
                for e in errors
            )
            parts.append(
                f'<h2>{html.escape(lbls["errors"])}</h2>'
                f'<div class="table-wrap"><table><thead><tr><th>{html.escape(lbls["th_error"])}</th><th>{html.escape(lbls["th_when"])}</th></tr></thead>'
                f'<tbody>{erows}</tbody></table></div>'
            )

        # 5. Internals, Formula & Optional SVG Diagram
        internals = _loc_text(spec.get("internals"), lang)
        if internals:
            parts.append(f'<h2>{html.escape(lbls["internals"])}</h2><p>{render_md_inline(internals)}</p>')

        formula = spec.get("formula", "").strip()
        if formula:
            parts.append(f'<h2>{html.escape(lbls["formula"])}</h2><div class="math-block">$${html.escape(formula)}$$</div>')

        diagram = spec.get("diagram", "").strip()
        if diagram:
            svg_html = render_mermaid(diagram, 1)
            parts.append(f'<h2>{html.escape(lbls["diagram"])}</h2><figure class="diagram-card">{svg_html}</figure>')

        # 6. Synchronized Examples & Bad vs Good Comparison
        examples = spec.get("examples", {})
        if examples:
            tab_meta = [
                ("rs", "Rust", "rust"),
                ("py", "Python", "python"),
                ("ts", "TypeScript", "typescript"),
                ("cpp", "C++20", "cpp"),
                ("cs", "C# / Unity", "csharp"),
                ("java", "Java 23", "java"),
            ]
            btns, panels = [], []
            for k, lbl, code_lang in tab_meta:
                code_txt = examples.get(k)
                if not code_txt:
                    continue
                act = " active" if not btns else ""
                btns.append(f'<button class="tab-btn{act}" data-tab="{k}" type="button">{lbl}</button>')
                panels.append(
                    f'<div class="tab-panel{act}" data-panel="{k}">'
                    f'<div class="code-block"><div class="code-bar"><span class="code-lang">{code_lang}</span>'
                    f'<button class="copy-btn" data-copy type="button">{html.escape(copy_label)}</button></div>'
                    f'<pre><code>{html.escape(code_txt)}</code></pre></div></div>'
                )
            if btns:
                parts.append(
                    f'<h2>{html.escape(lbls["examples"])}</h2>'
                    f'<div class="tabs-container" data-tab-group="lang">'
                    f'<div class="tabs-bar">{"".join(btns)}</div>{"".join(panels)}</div>'
                )

        cmp_obj = spec.get("compare")
        if isinstance(cmp_obj, dict) and cmp_obj.get("bad_code") and cmp_obj.get("good_code"):
            bt = _loc_field(cmp_obj, "bad_title", lang) or lbls["anti_pattern"]
            gt = _loc_field(cmp_obj, "good_title", lang) or lbls["synop_guarantee"]
            parts.append(
                f'<h2>{html.escape(lbls["compare"])}</h2>'
                f'<div class="compare-grid">'
                f'<div class="compare-col compare-bad">'
                f'<div class="compare-head"><span class="compare-mark">&times;</span><span>{html.escape(bt)}</span></div>'
                f'<div class="compare-body"><pre><code>{html.escape(cmp_obj["bad_code"])}</code></pre></div></div>'
                f'<div class="compare-col compare-good">'
                f'<div class="compare-head"><span class="compare-mark">&#10003;</span><span>{html.escape(gt)}</span></div>'
                f'<div class="compare-body"><pre><code>{html.escape(cmp_obj["good_code"])}</code></pre></div></div>'
                f'</div>'
            )

    # 7. Related APIs + Prev/Next Pager
    related = spec.get("related", [])
    if related:
        rcards = []
        for rel in related:
            rel_slug = rel.split("/")[-1]
            target_info = slug_to_cat.get(rel_slug)
            if not target_info:
                continue
            r_cat, r_name = target_info
            href = f"{rel_slug}.html" if r_cat == cat_slug else f"../{r_cat}/{rel_slug}.html"
            rcards.append(f'<a class="rel-chip" href="{href}"><code>{html.escape(r_name)}</code> &rarr;</a>')
        if rcards:
            parts.append(f'<h2>{html.escape(lbls["related"])}</h2><div class="rel-chip-row">{"".join(rcards)}</div>')

    prev_html = (
        f'<a href="{prev_spec["slug"]}.html">&larr; {html.escape(prev_spec["name"])}</a>'
        if prev_spec
        else f'<a href="../{cat_slug}.html">&larr; {html.escape(cat_title)}</a>'
    )
    next_html = (
        f'<a href="{next_spec["slug"]}.html">{html.escape(next_spec["name"])} &rarr;</a>'
        if next_spec
        else f'<a href="../index.html">{html.escape(lbls["back_cat"])} &rarr;</a>'
    )
    parts.append(f'<nav class="pager">{prev_html}{next_html}</nav>')
    return "\n".join(parts)
