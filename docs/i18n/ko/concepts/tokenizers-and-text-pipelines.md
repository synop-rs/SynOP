# 토크나이저와 텍스트 파이프라인

:::tldr
- **해결하는 문제** | 모델마다 다른 서브워드 분할 규칙, 특수 토큰 ID 불일치, UTF-8 경계 손상, 학습·추론 간 전처리 드리프트.
- **동작 경로** | `TokenizerLoader` + `TokenizerRegistry` 아래 `ByteLevelBpeTokenizer` · `UnigramTokenizer` · `WordPieceTokenizer` + 공통 `SpecialTokenIds`
- **핵심 보증** | 같은 토크나이저 설정과 `SpecialTokenIds`를 Rust·Python·다중 언어 호스트에서 그대로 공유해 토큰 ID 불일치를 줄입니다.
:::

---

## 1. 먼저 알아둘 핵심 용어

- **서브워드 토크나이징 (Subword Tokenization)**: 텍스트를 단어 전체나 단일 문자 대신 자주 나타나는 조각(서브워드)으로 나눠 어휘 크기와 미지 단어(OOV) 사이의 균형을 맞추는 방법입니다.
- **BPE (Byte-Pair Encoding)**: 가장 자주 인접해 등장하는 바이트/문자 쌍을 반복 병합해 어휘를 구성합니다. `ByteLevelBpeTokenizer`는 모든 UTF-8 바이트를 매핑할 수 있어 깨진 문자나 이모지도 안전하게 인코딩합니다.
- **Unigram**: 큰 후보 어휘에서 시작해 전체 코퍼스 우도가 가장 덜 떨어지는 조각을 제거하며 학습하고, 인코딩 시 가장 확률이 높은 분할을 고릅니다(`UnigramTokenizer`).
- **WordPiece**: 접두사(`##` 등)로 단어 내부 조각을 구분하며 가능도 증가량 기준으로 병합합니다(`WordPieceTokenizer`).
- **특수 토큰 (`SpecialTokenIds`)**: `BOS`(문장 시작), `EOS`(문장 끝), `PAD`(패딩), `UNK`(미지 토큰) 등 모델 제어용 ID 묶음입니다.

---

## 2. SynOP 토크나이저 구성 (`crates/synop-model/src/tokenizer.rs`)

| 구성체 | 역할 |
| :--- | :--- |
| `SpecialTokenIds` | `bos`, `eos`, `pad`, `unk` 등 특수 토큰 ID를 구조체로 고정 관리 |
| `TokenizerRegistry` | 토크나이저 인스턴스 등록·조회 |
| `TokenizerLoader` | 저장된 토크나이저 정의 로드 |
| `ByteLevelBpeTokenizer` | 바이트 수준 BPE 인코딩·디코딩 (UTF-8 무손실) |
| `UnigramTokenizer` | Unigram 언어모델 기반 분할 (SentencePiece 계열 호환) |
| `WordPieceTokenizer` | BERT 계열 WordPiece 분할 |

```mermaid
flowchart LR
    RAW["UTF-8 원문"] --> NORM["정규화 · 사전 분할"]
    NORM --> ALG["ByteLevelBpe / Unigram / WordPiece"]
    ALG --> SPEC["SpecialTokenIds 결합<br/>(BOS · EOS · PAD)"]
    SPEC --> IDS["토큰 ID 텐서<br/>→ 모델 / PrefixRadixCache"]
```

---

## 3. 자주 생기는 함정과 예방

1. **`EOS` / `PAD` ID 혼동**: 학습 시 패딩 마스킹이 잘못되면 모델이 끝없이 생성하거나 출력 엔트로피가 급등합니다. `SpecialTokenIds`를 모델 설정과 함께 고정합니다.
2. **라벨 텐서 `DType` 불일치**: `cross_entropy_loss`는 정수 라벨(`U32`)을 요구합니다. 토크나이저 출력을 부동소수점으로 캐스팅하지 않습니다.
3. **`PrefixRadixCache` 키 일관성**: 서빙 시 시스템 프롬프트의 공백·개행이 바뀌면 토큰 ID가 달라져 Prefix 캐시 적중률이 떨어집니다. 전처리 규칙을 요청 경로 앞단에서 통일합니다.
4. **멀티 언어 호스트 문자열 검증**: C99/C++/C#/Unity 경계로 텍스트를 넘길 때는 잘못된 UTF-8이 `SYNOP_ERR_INVALID_ARG`로 차단되는지 확인합니다.

---

## 관련 문서

- [LLM Paged KV · Prefix 캐시](../tutorials/recipes/llm-inference-paged-kv.html)
- [오류 코드와 문제 해결 사전](../operations/error-codes-and-troubleshooting.html)
