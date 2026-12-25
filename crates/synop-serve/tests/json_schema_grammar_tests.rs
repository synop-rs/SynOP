use std::sync::Arc;

use synop_compute::{ComputeContext, DenseTensor};
use synop_dtype::PhiloxKey;
use synop_model::{ActionSafetyBounds, JsonValue};
use synop_serve::{
    compile_action_chunk_fsm, ActionConstraintMode, GrammarCompiler, JsonSchemaField,
    JsonSchemaNode, LogitProcessorChain, SamplingParams, SeqId, ServeError, StatelessTokenSampler,
    StopCriteriaEvaluator, StopReason, ToolSchemaDef,
};

fn build_tool_dispatch_schema() -> JsonSchemaNode {
    JsonSchemaNode::ToolCallDispatch {
        tools: vec![
            ToolSchemaDef {
                name: "get_weather".to_owned(),
                description: "Fetch weather for a city".to_owned(),
                parameters: vec![
                    JsonSchemaField {
                        name: "city".to_owned(),
                        schema: JsonSchemaNode::String {
                            min_len: 1,
                            max_len: 8,
                        },
                        required: true,
                    },
                    JsonSchemaField {
                        name: "unit".to_owned(),
                        schema: JsonSchemaNode::StringEnum(vec!["c".to_owned(), "f".to_owned()]),
                        required: true,
                    },
                ],
            },
            ToolSchemaDef {
                name: "search_docs".to_owned(),
                description: "Search indexed documentation".to_owned(),
                parameters: vec![
                    JsonSchemaField {
                        name: "query".to_owned(),
                        schema: JsonSchemaNode::String {
                            min_len: 1,
                            max_len: 8,
                        },
                        required: true,
                    },
                    JsonSchemaField {
                        name: "top_k".to_owned(),
                        schema: JsonSchemaNode::Integer {
                            min: Some(1),
                            max: Some(100),
                        },
                        required: true,
                    },
                ],
            },
        ],
    }
}

fn greedy_argmax(logits: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    assert!(best_val.is_finite(), "no finite logits left after grammar mask");
    best_idx as u32
}

#[test]
fn test_1_tool_call_dispatch_constrained_decoding_blocks_high_logit_distractors() {
    let schema = build_tool_dispatch_schema();

    // Realistic subword vocabulary + adversarial distractors + special EOS token.
    let vocab: Vec<String> = vec![
        "<eos>",       // 0
        "{\"",         // 1
        "name",        // 2
        "\": ",        // 3
        "\"",          // 4
        "get_weather", // 5
        "search_docs", // 6
        "\", ",        // 7
        "arguments",   // 8
        "\": {",       // 9
        "\"city\": \"",// 10
        "Seoul",       // 11
        "\"unit\": \"",// 12
        "c",           // 13
        "f",           // 14
        "\"query\": \"",// 15
        "rust",        // 16
        "\"top_k\": ", // 17
        "5",           // 18
        "}",           // 19
        "}}",          // 20
        "DROP TABLE",  // 21 (distractor: len 10 > max_len 8 and invalid outside strings)
        "invalid_tool",// 22 (distractor: invalid tool name, len 12 > max_len 8)
        "abc",         // 23 (distractor: invalid integer / enum / structural token)
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();

    let eos_id = 0u32;
    let tok_get_weather = 5usize;
    let tok_search_docs = 6usize;
    let tok_seoul = 11usize;
    let tok_unit_c = 13usize;
    let tok_rust = 16usize;
    let tok_five = 18usize;
    let tok_drop_table = 21usize;
    let tok_invalid_tool = 22usize;
    let tok_abc = 23usize;

    let compiled = GrammarCompiler::compile_schema(&schema, &vocab, &[eos_id])
        .expect("ToolCallDispatch compilation must succeed");
    assert!(compiled.state_count() >= 10);
    assert!(!compiled.is_accept(compiled.initial_state()));

    let chain = LogitProcessorChain::new();
    let params = SamplingParams::greedy(64);
    let seq_id = SeqId::new(1).unwrap();

    // Branch A: Drive greedy loop preferring `get_weather` while distractors have +100.0 raw logits!
    {
        let mut state = compiled.initial_state();
        let mut history: Vec<u32> = Vec::new();
        let mut output = String::new();
        let mut hit_accept = false;

        for step in 0..32 {
            let mut logits = vec![1.0f32; vocab.len()];
            // Adversarial distractors intentionally dominate raw logits.
            logits[tok_drop_table] = 100.0;
            logits[tok_invalid_tool] = 100.0;
            logits[tok_abc] = 100.0;
            // Among valid tokens, prefer `get_weather`, `Seoul`, `c`, and closing tokens over looping chars.
            logits[tok_get_weather] = 5.0;
            logits[tok_seoul] = 150.0; // beat `abc` inside string field while `DROP TABLE` is masked
            logits[tok_unit_c] = 5.0;
            logits[7] = 200.0; // `", ` closes `city` once min_len >= 1 is satisfied
            logits[4] = 200.0; // `"` closes `unit`
            logits[20] = 10.0; // `}}` closes both objects without outscoring `Seoul` inside string
            logits[eos_id as usize] = 50.0;

            // Ensure `Seoul` is picked before `", ` on the first string step (`", ` is masked until min_len >= 1!).
            chain
                .process_host_logits(
                    seq_id,
                    &history,
                    &params,
                    Some((compiled.fsm(), state)),
                    &mut logits,
                )
                .unwrap_or_else(|e| panic!("step {step} failed: {e:?}"));

            // In every single state, `DROP TABLE` and `invalid_tool` MUST be masked to -inf!
            assert_eq!(logits[tok_drop_table], f32::NEG_INFINITY);
            assert_eq!(logits[tok_invalid_tool], f32::NEG_INFINITY);

            let chosen = greedy_argmax(&logits);
            assert_ne!(chosen as usize, tok_drop_table);
            assert_ne!(chosen as usize, tok_invalid_tool);

            if chosen == eos_id {
                assert!(compiled.is_accept(state), "EOS emitted before accept state");
                hit_accept = true;
                break;
            }

            // Inside `get_weather` branch, `search_docs` fields must never appear.
            assert_ne!(chosen, 15, "\"query\" must never be emitted for get_weather");
            assert_ne!(chosen, 17, "\"top_k\" must never be emitted for get_weather");

            output.push_str(&vocab[chosen as usize]);
            history.push(chosen);
            state = compiled
                .advance(state, chosen)
                .expect("chosen unmasked token must have valid FSM transition");
        }

        assert!(hit_accept, "decoder must reach accept state and emit EOS");
        assert!(compiled.is_accept(state));
        assert_eq!(
            output,
            "{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Seoul\", \"unit\": \"c\"}}"
        );

        let parsed = JsonValue::parse(&output).expect("emitted JSON must be valid RFC 8259");
        assert_eq!(parsed.get_str("name"), Some("get_weather"));
        let args = parsed.get("arguments").expect("missing arguments");
        assert_eq!(args.get_str("city"), Some("Seoul"));
        assert_eq!(args.get_str("unit"), Some("c"));
    }

    // Branch B: Drive greedy loop preferring `search_docs` while `abc` (+100.0) tries to corrupt `top_k`!
    {
        let mut state = compiled.initial_state();
        let mut history: Vec<u32> = Vec::new();
        let mut output = String::new();
        let mut saw_top_k_mask_check = false;
        let mut hit_accept = false;

        for step in 0..32 {
            let mut logits = vec![1.0f32; vocab.len()];
            logits[tok_drop_table] = 100.0;
            logits[tok_invalid_tool] = 100.0;
            logits[tok_abc] = 100.0;
            logits[tok_search_docs] = 5.0;
            logits[tok_rust] = 150.0;
            logits[tok_five] = 1.0; // Intentionally MUCH LOWER than distractor `abc` (+100.0)!
            logits[7] = 200.0;
            logits[20] = 10.0;
            logits[eos_id as usize] = 50.0;

            chain
                .process_host_logits(
                    seq_id,
                    &history,
                    &params,
                    Some((compiled.fsm(), state)),
                    &mut logits,
                )
                .unwrap_or_else(|e| panic!("step {step} failed: {e:?}"));

            // Immediately after emitting `"top_k": ` (token 17), verify `abc` is masked to -inf
            // and ONLY integer token `5` (with lower raw logit +1.0) survives!
            if history.last().copied() == Some(17) {
                saw_top_k_mask_check = true;
                assert_eq!(logits[tok_abc], f32::NEG_INFINITY);
                assert_eq!(logits[tok_drop_table], f32::NEG_INFINITY);
                assert_eq!(logits[tok_invalid_tool], f32::NEG_INFINITY);
                assert!(logits[tok_five].is_finite());
            }

            let chosen = greedy_argmax(&logits);
            if chosen == eos_id {
                assert!(compiled.is_accept(state));
                hit_accept = true;
                break;
            }
            assert_ne!(chosen, 10, "\"city\" must never be emitted for search_docs");
            assert_ne!(chosen, 12, "\"unit\" must never be emitted for search_docs");

            output.push_str(&vocab[chosen as usize]);
            history.push(chosen);
            state = compiled.advance(state, chosen).unwrap();
        }

        assert!(saw_top_k_mask_check, "must have verified top_k integer mask");
        assert!(hit_accept);
        assert!(compiled.is_accept(state));
        assert_eq!(
            output,
            "{\"name\": \"search_docs\", \"arguments\": {\"query\": \"rust\", \"top_k\": 5}}"
        );

        let parsed = JsonValue::parse(&output).expect("emitted JSON must be valid RFC 8259");
        assert_eq!(parsed.get_str("name"), Some("search_docs"));
        let args = parsed.get("arguments").expect("missing arguments");
        assert_eq!(args.get_str("query"), Some("rust"));
        assert_eq!(args.get("top_k").and_then(JsonValue::as_i64), Some(5));
    }

    // Branch C: Stochastic multi-seed sweep with `StatelessTokenSampler` where distractors have +100.0 logits!
    let sampler = StatelessTokenSampler::new(PhiloxKey::from_u64(42, 0), LogitProcessorChain::new());
    let stop_eval = StopCriteriaEvaluator::new(&[eos_id], 64, 1);
    for seed in 1u64..=12 {
        let mut state = compiled.initial_state();
        let mut history = Vec::new();
        let mut output = String::new();
        let mut cum_lp = 0.0f32;
        let sp = SamplingParams::stochastic(seed, 1.0, 0, 1.0, 64);
        let mut finished = false;

        for step in 0..64u64 {
            let mut logits = vec![1.0f32; vocab.len()];
            logits[tok_drop_table] = 100.0;
            logits[tok_invalid_tool] = 100.0;
            logits[tok_abc] = 100.0;
            // Encourage closing strings rather than maxing out length randomly.
            logits[7] = 4.0;
            logits[4] = 4.0;
            logits[20] = 4.0;
            logits[eos_id as usize] = 4.0;

            let outcome = sampler
                .sample_host_step(
                    seq_id,
                    step,
                    step as u32,
                    cum_lp,
                    &history,
                    &sp,
                    Some((compiled.fsm(), state)),
                    &stop_eval,
                    &mut logits,
                )
                .unwrap();
            cum_lp = outcome.cumulative_logprob;
            state = outcome.next_grammar_state;
            if outcome.stop_reason() == StopReason::EosToken {
                assert!(compiled.is_accept(state));
                finished = true;
                break;
            }
            output.push_str(&vocab[outcome.token_id as usize]);
            history.push(outcome.token_id);
        }

        assert!(finished, "seed {seed} must terminate cleanly on EOS");
        let parsed = JsonValue::parse(&output)
            .unwrap_or_else(|e| panic!("seed {seed} emitted invalid JSON `{output}`: {e:?}"));
        let tool_name = parsed.get_str("name").expect("missing tool name");
        let args = parsed.get("arguments").expect("missing arguments");
        match tool_name {
            "get_weather" => {
                let city = args.get_str("city").expect("missing city");
                assert!((1..=8).contains(&city.chars().count()));
                let unit = args.get_str("unit").expect("missing unit");
                assert!(unit == "c" || unit == "f");
            }
            "search_docs" => {
                let query = args.get_str("query").expect("missing query");
                assert!((1..=8).contains(&query.chars().count()));
                let top_k = args.get("top_k").and_then(JsonValue::as_i64).expect("missing top_k");
                assert!((1..=100).contains(&top_k));
            }
            other => panic!("impossible tool name emitted: {other}"),
        }
    }
}

#[test]
fn test_2_from_json_schema_str_parse_compile_and_constrained_decode() {
    let schema_str = r#"{
        "type": "object",
        "properties": {
            "mode": { "type": "string", "enum": ["fast", "accurate"] },
            "tag": { "type": "string", "minLength": 2, "maxLength": 6 },
            "count": { "type": "integer", "minimum": 1, "maximum": 25 },
            "ratio": { "type": "number" },
            "enabled": { "type": "boolean" },
            "scores": {
                "type": "array",
                "items": { "type": "integer", "minimum": 0, "maximum": 9 },
                "minItems": 1,
                "maxItems": 3
            },
            "note": { "type": "null" }
        },
        "required": ["mode", "tag", "count", "ratio", "enabled", "scores"]
    }"#;

    let parsed_schema = JsonSchemaNode::from_json_schema_str(schema_str)
        .expect("JSON schema parsing must succeed");

    // Verify exact AST & preserved property order.
    match &parsed_schema {
        JsonSchemaNode::Object { fields } => {
            assert_eq!(fields.len(), 7);
            assert_eq!(fields[0].name, "mode");
            assert!(fields[0].required);
            assert_eq!(
                fields[0].schema,
                JsonSchemaNode::StringEnum(vec!["fast".to_owned(), "accurate".to_owned()])
            );
            assert_eq!(fields[1].name, "tag");
            assert_eq!(
                fields[1].schema,
                JsonSchemaNode::String {
                    min_len: 2,
                    max_len: 6
                }
            );
            assert_eq!(fields[2].name, "count");
            assert_eq!(
                fields[2].schema,
                JsonSchemaNode::Integer {
                    min: Some(1),
                    max: Some(25)
                }
            );
            assert_eq!(fields[3].name, "ratio");
            assert_eq!(fields[3].schema, JsonSchemaNode::Number);
            assert_eq!(fields[4].name, "enabled");
            assert_eq!(fields[4].schema, JsonSchemaNode::Boolean);
            assert_eq!(fields[5].name, "scores");
            assert_eq!(
                fields[5].schema,
                JsonSchemaNode::Array {
                    item: Box::new(JsonSchemaNode::Integer {
                        min: Some(0),
                        max: Some(9)
                    }),
                    min_items: 1,
                    max_items: 3,
                }
            );
            assert_eq!(fields[6].name, "note");
            assert!(!fields[6].required);
            assert_eq!(fields[6].schema, JsonSchemaNode::Null);
        }
        other => panic!("expected Object schema, got {other:?}"),
    }

    // Build a realistic mixed subword vocabulary + out-of-range/invalid distractors.
    let vocab: Vec<String> = vec![
        "<eos>",       // 0
        "{\"mode\": \"", // 1
        "fast",        // 2
        "accurate",    // 3
        "\", \"tag\": \"", // 4
        "ok",          // 5 (len 2, valid)
        "\", \"count\": ", // 6
        "12",          // 7 (in [1, 25], valid)
        "26",          // 8 (OUT OF RANGE > 25! distractor)
        "0",           // 9 (OUT OF RANGE < 1 for count, valid for scores!)
        "-5",          // 10 (OUT OF RANGE < 1! distractor)
        ", \"ratio\": ", // 11
        "0.75",        // 12
        ", \"enabled\": ", // 13
        "true",        // 14
        "false",       // 15
        ", \"scores\": [", // 16
        "7",           // 17
        ", ",          // 18
        "9",           // 19
        "]",           // 20
        ", \"note\": ", // 21
        "null",        // 22
        "}",           // 23
        "BAD_ENUM",    // 24 (distractor: len 8 > maxLength 6 and invalid enum)
        "not_a_num",   // 25 (distractor: len 9 > maxLength 6)
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();

    let eos_id = 0u32;
    let compiled = GrammarCompiler::compile_json_schema_str(schema_str, &vocab, &[eos_id])
        .expect("schema compilation must succeed");

    let chain = LogitProcessorChain::new();
    let params = SamplingParams::greedy(64);
    let seq_id = SeqId::new(2).unwrap();

    let mut state = compiled.initial_state();
    let mut history = Vec::new();
    let mut output = String::new();
    let mut verified_count_bounds = false;

    for step in 0..32 {
        let mut logits = vec![1.0f32; vocab.len()];
        // Give invalid/out-of-range distractors +100.0 raw logits!
        logits[24] = 100.0; // "BAD_ENUM" (invalid enum, len 8 > maxLength 6)
        logits[25] = 100.0; // "not_a_num" (invalid number/int/bool, len 9 > maxLength 6)
        if history.last().copied() == Some(6) {
            // At `count` (Integer [1, 25]), out-of-range numeric distractors dominate raw logits!
            logits[8] = 100.0; // "26" (> max 25)
            logits[9] = 100.0; // "0" (< min 1)
            logits[10] = 100.0; // "-5" (< min 1)
        }
        // Prefer specific valid tokens over unintended continuations.
        logits[3] = 5.0; // "accurate"
        logits[5] = 15.0; // "ok" (wins inside `tag` over shorter tokens)
        logits[4] = 20.0; // `", "tag": "`
        logits[6] = 20.0; // `", "count": "` (masked until tag minLength >= 2 is met!)
        logits[7] = 5.0; // "12" (still 20x lower than out-of-range distractors at +100.0!)
        logits[11] = 20.0; // `, "ratio": `
        logits[12] = 6.0; // `0.75` (masked at `count: Integer`, picked at `ratio: Number`!)
        logits[13] = 20.0; // `, "enabled": `
        logits[14] = 5.0; // `true`
        logits[16] = 20.0; // `, "scores": [`
        logits[17] = 4.0; // `7`
        logits[20] = 8.0; // `]` closes array after 1 item
        logits[21] = 6.0; // `, "note": ` (include optional null field)
        logits[23] = 4.0; // `}`
        logits[eos_id as usize] = 10.0;

        chain
            .process_host_logits(
                seq_id,
                &history,
                &params,
                Some((compiled.fsm(), state)),
                &mut logits,
            )
            .unwrap_or_else(|e| panic!("step {step} failed: {e:?}"));

        // Immediately after `", "count": ` (token 6), verify out-of-range integers `26`, `0`, `-5`
        // are all masked to -inf while `12` (and `7`, `9`) remain finite!
        if history.last().copied() == Some(6) {
            verified_count_bounds = true;
            assert_eq!(logits[8], f32::NEG_INFINITY, "26 must be masked (> max 25)");
            assert_eq!(logits[9], f32::NEG_INFINITY, "0 must be masked (< min 1)");
            assert_eq!(logits[10], f32::NEG_INFINITY, "-5 must be masked (< min 1)");
            assert_eq!(logits[12], f32::NEG_INFINITY, "0.75 float must be masked for integer");
            assert_eq!(logits[25], f32::NEG_INFINITY, "not_a_num must be masked");
            assert!(logits[7].is_finite(), "12 must be allowed in [1, 25]");
        }

        let chosen = greedy_argmax(&logits);
        if chosen == eos_id {
            assert!(compiled.is_accept(state));
            break;
        }
        output.push_str(&vocab[chosen as usize]);
        history.push(chosen);
        state = compiled.advance(state, chosen).unwrap();
    }

    assert!(verified_count_bounds);
    assert!(compiled.is_accept(state));

    let doc = JsonValue::parse(&output).expect("decoded output must parse as valid JSON");
    assert_eq!(doc.get_str("mode"), Some("accurate"));
    assert_eq!(doc.get_str("tag"), Some("ok"));
    assert_eq!(doc.get("count").and_then(JsonValue::as_i64), Some(12));
    assert_eq!(doc.get_f64("ratio"), Some(0.75));
    assert_eq!(doc.get_bool("enabled"), Some(true));
    assert_eq!(doc.get("note"), Some(&JsonValue::Null));
    let scores = doc.get_array("scores").expect("missing scores array");
    assert!((1..=3).contains(&scores.len()));
    for s in scores {
        let v = s.as_i64().unwrap();
        assert!((0..=9).contains(&v));
    }
}

#[test]
fn test_3_discrete_7dof_action_chunk_fsm_and_unified_action_constraint_mode() {
    let vocab_size = 1024usize;
    let action_token_start = 512u32;
    let action_token_count = 256u32; // 256 discrete action bins: [512..768)
    let chunk_tokens = 7usize; // 7-DoF action chunk
    let eos_id = 2u32;

    let compiled = compile_action_chunk_fsm(
        vocab_size,
        action_token_start,
        action_token_count,
        chunk_tokens,
        &[eos_id],
    )
    .expect("action chunk FSM compilation must succeed");

    // Exact (chunk_tokens + 1) states: 0..7 emit action tokens, 7 is accepting (EOS only).
    assert_eq!(compiled.state_count(), 8);
    assert_eq!(compiled.vocab_size(), vocab_size as u32);
    assert_eq!(compiled.initial_state(), 0);

    let constraint = ActionConstraintMode::StructuredGrammar(Arc::new(compiled));
    let grammar = constraint.grammar().expect("must carry StructuredGrammar");
    assert!(!constraint.is_unconstrained());

    let chain = LogitProcessorChain::new();
    let params = SamplingParams::greedy(16);
    let seq_id = SeqId::new(3).unwrap();

    let mut state = grammar.initial_state();
    let mut history: Vec<u32> = Vec::new();
    let mut emitted_actions: Vec<u32> = Vec::new();

    // Steps 0..7: ALL text tokens (including EOS!) have huge raw logit +1000.0;
    // valid action tokens have much smaller logits around 1.0..2.0.
    for step in 0..chunk_tokens {
        assert!(!grammar.is_accept(state), "step {step} must not be accepting yet");
        assert_eq!(grammar.allowed_token_count(state).unwrap(), action_token_count);

        let mut logits = vec![1000.0f32; vocab_size];
        for bin in 0..action_token_count {
            logits[(action_token_start + bin) as usize] = 1.0;
        }
        // Pick a deterministic target bin per DoF inside the valid range.
        let expected_tok = action_token_start + (step as u32) * 31 + 7;
        logits[expected_tok as usize] = 2.5;

        chain
            .process_host_logits(
                seq_id,
                &history,
                &params,
                Some((grammar.fsm(), state)),
                &mut logits,
            )
            .unwrap();

        // Every invalid text token (< 512 or >= 768, including EOS=2) MUST be -inf!
        for t in 0..action_token_start as usize {
            assert_eq!(
                logits[t],
                f32::NEG_INFINITY,
                "invalid text token {t} leaked at step {step}"
            );
        }
        for t in (action_token_start + action_token_count) as usize..vocab_size {
            assert_eq!(
                logits[t],
                f32::NEG_INFINITY,
                "invalid upper token {t} leaked at step {step}"
            );
        }
        for t in action_token_start as usize..(action_token_start + action_token_count) as usize {
            assert!(logits[t].is_finite(), "valid action token {t} wrongly masked");
        }

        let chosen = greedy_argmax(&logits);
        assert_eq!(chosen, expected_tok);
        assert!(
            chosen >= action_token_start && chosen < action_token_start + action_token_count
        );
        emitted_actions.push(chosen);
        history.push(chosen);
        state = grammar.advance(state, chosen).unwrap();
        assert_eq!(state, (step + 1) as u32);
    }

    assert_eq!(emitted_actions.len(), 7);
    assert_eq!(state, 7);
    assert!(grammar.is_accept(state));
    assert_eq!(grammar.allowed_token_count(state).unwrap(), 1);

    // Step 7: ALL non-EOS tokens (including all 256 action bins!) have +1000.0 raw logit;
    // ONLY EOS token (with low logit +0.5) must survive!
    let mut final_logits = vec![1000.0f32; vocab_size];
    final_logits[eos_id as usize] = 0.5;
    let sampler = StatelessTokenSampler::new(PhiloxKey::from_u64(7, 0), LogitProcessorChain::new());
    let stop_eval = StopCriteriaEvaluator::new(&[eos_id], 16, 1);
    let outcome = sampler
        .sample_host_step(
            seq_id,
            7,
            7,
            0.0,
            &history,
            &params,
            Some((grammar.fsm(), state)),
            &stop_eval,
            &mut final_logits,
        )
        .unwrap();

    for t in 0..vocab_size {
        if t == eos_id as usize {
            assert!(final_logits[t].is_finite());
        } else {
            assert_eq!(final_logits[t], f32::NEG_INFINITY);
        }
    }
    assert_eq!(outcome.token_id, eos_id);
    assert_eq!(outcome.next_grammar_state, 7);
    assert_eq!(outcome.stop_reason(), StopReason::EosToken);

    // Verify ContinuousSafetyBounds variant of the SAME unified `ActionConstraintMode` enum!
    let bounds = ActionSafetyBounds::new(
        vec![-1.0, -1.0, -0.5],
        vec![1.0, 1.0, 0.5],
        Some(0.25),
    )
    .unwrap();
    let cont_mode = ActionConstraintMode::ContinuousSafetyBounds(bounds);
    assert!(cont_mode.safety_bounds().is_some());
    assert!(cont_mode.grammar().is_none());

    let ctx = ComputeContext::cpu(2).unwrap();
    let raw_chunk =
        DenseTensor::from_f32_slice(&ctx, &[2, 3], &[5.0, -2.0, 0.1, -5.0, 2.0, 1.0]).unwrap();
    let prev = [0.0f32, 0.0, 0.0];
    let safe_chunk = cont_mode
        .clamp_continuous_actions(&ctx, &raw_chunk, Some(&prev))
        .unwrap();
    let safe_vals = safe_chunk.to_f32_vec(&ctx).unwrap();
    // Step 0 clamped by max_abs_delta=0.25 around prev=[0,0,0]: [0.25, -0.25, 0.1]
    // Step 1 clamped by max_abs_delta=0.25 around step 0: [0.0, 0.0, 0.35]
    assert!((safe_vals[0] - 0.25).abs() < 1e-6);
    assert!((safe_vals[1] - (-0.25)).abs() < 1e-6);
    assert!((safe_vals[2] - 0.10).abs() < 1e-6);
    assert!((safe_vals[3] - 0.0).abs() < 1e-6);
    assert!((safe_vals[4] - 0.0).abs() < 1e-6);
    assert!((safe_vals[5] - 0.35).abs() < 1e-6);
}

#[test]
fn test_4_shared_prefix_tools_dead_state_pruning_and_exact_integer_bounds() {
    // 1. Shared prefix tool names (`get_weather` vs `get_time`) split mid-identifier across tokens!
    let schema = JsonSchemaNode::ToolCallDispatch {
        tools: vec![
            ToolSchemaDef {
                name: "get_weather".to_owned(),
                description: "weather".to_owned(),
                parameters: vec![JsonSchemaField {
                    name: "temp".to_owned(),
                    schema: JsonSchemaNode::Integer {
                        min: Some(-10),
                        max: Some(25),
                    },
                    required: true,
                }],
            },
            ToolSchemaDef {
                name: "get_time".to_owned(),
                description: "time".to_owned(),
                parameters: vec![JsonSchemaField {
                    name: "tz".to_owned(),
                    schema: JsonSchemaNode::StringEnum(vec!["UTC".to_owned(), "KST".to_owned()]),
                    required: true,
                }],
            },
        ],
    };

    // Include a dead-end trap token `{` (cannot continue because vocab has NO standalone `"` to form `{"name"`!).
    // Backward reachability pruning MUST mask out `{` at state 0 so decoding never deadlocks!
    let vocab: Vec<String> = vec![
        "<eos>",                     // 0
        "{",                         // 1 (DEAD-END TRAP: valid in char-DFA, dead in token-FSM!)
        "{\"name\": \"get_",         // 2 (shared prefix!)
        "weather\", \"arguments\": {\"temp\": ", // 3
        "time\", \"arguments\": {\"tz\": \"",    // 4
        "-10",                       // 5 (valid min)
        "-11",                       // 6 (invalid < min)
        "0",                         // 7 (valid)
        "00",                        // 8 (invalid leading zero)
        "25",                        // 9 (valid max)
        "26",                        // 10 (invalid > max)
        "UTC\"",                     // 11
        "KST\"",                     // 12
        "}}",                        // 13
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();

    let compiled = GrammarCompiler::compile_schema(&schema, &vocab, &[0]).unwrap();
    let s0 = compiled.initial_state();
    assert!(
        !compiled.is_token_allowed(s0, 1),
        "dead-end trap token `{{` must be pruned by backward reachability"
    );
    assert!(compiled.is_token_allowed(s0, 2));

    let s_after_prefix = compiled.advance(s0, 2).unwrap();
    assert!(compiled.is_token_allowed(s_after_prefix, 3));
    assert!(compiled.is_token_allowed(s_after_prefix, 4));

    // Verify exact integer range [-10, 25] on `get_weather` branch:
    let s_temp = compiled.advance(s_after_prefix, 3).unwrap();
    assert!(compiled.is_token_allowed(s_temp, 5), "-10 must be allowed");
    assert!(!compiled.is_token_allowed(s_temp, 6), "-11 must be disallowed");
    assert!(compiled.is_token_allowed(s_temp, 7), "0 must be allowed");
    assert!(!compiled.is_token_allowed(s_temp, 8), "00 must be disallowed");
    assert!(compiled.is_token_allowed(s_temp, 9), "25 must be allowed");
    assert!(!compiled.is_token_allowed(s_temp, 10), "26 must be disallowed");
    assert!(!compiled.is_token_allowed(s_temp, 11), "UTC\" must be disallowed in weather branch");

    let s_after_neg10 = compiled.advance(s_temp, 5).unwrap();
    let s_done = compiled.advance(s_after_neg10, 13).unwrap();
    assert!(compiled.is_accept(s_done));

    // Verify `get_time` branch disallows weather integers and allows only UTC/KST:
    let s_tz = compiled.advance(s_after_prefix, 4).unwrap();
    assert!(compiled.is_token_allowed(s_tz, 11));
    assert!(compiled.is_token_allowed(s_tz, 12));
    assert!(!compiled.is_token_allowed(s_tz, 5));
    let s_tz_done = compiled.advance(compiled.advance(s_tz, 12).unwrap(), 13).unwrap();
    assert!(compiled.is_accept(s_tz_done));

    // 2. Unexpressible vocab must cleanly return `ServeError::GrammarFsmInvalid`.
    let impossible_vocab = vec!["<eos>".to_owned(), "hello".to_owned(), "world".to_owned()];
    let err = GrammarCompiler::compile_schema(&schema, &impossible_vocab, &[0]).unwrap_err();
    assert!(matches!(err, ServeError::GrammarFsmInvalid(_)));
}

#[test]
fn test_5_utf8_escapes_optional_fields_and_unbounded_collections() {
    let schema = JsonSchemaNode::Object {
        fields: vec![
            JsonSchemaField {
                name: "opt_prefix".to_owned(),
                schema: JsonSchemaNode::Boolean,
                required: false,
            },
            JsonSchemaField {
                name: "text".to_owned(),
                schema: JsonSchemaNode::String {
                    min_len: 0,
                    max_len: usize::MAX,
                },
                required: true,
            },
            JsonSchemaField {
                name: "tags".to_owned(),
                schema: JsonSchemaNode::Array {
                    item: Box::new(JsonSchemaNode::String {
                        min_len: 1,
                        max_len: 16,
                    }),
                    min_items: 0,
                    max_items: usize::MAX,
                },
                required: false,
            },
        ],
    };

    let vocab: Vec<String> = vec![
        "<eos>",          // 0
        "{",              // 1
        "\"text\": \"",   // 2 (skipping optional `opt_prefix` -> no leading comma!)
        "서울\\n\\\"ok\\\"", // 3 (multi-byte UTF-8 + escaped newline & quotes)
        "\"",             // 4
        ", \"tags\": [",  // 5
        "\"a\"",          // 6
        ", ",             // 7
        "\"b\"",          // 8
        "]",              // 9
        "}",              // 10
        "\x01bad_ctrl",   // 11 (unescaped control byte < 0x20: MUST be rejected everywhere!)
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();

    let compiled = GrammarCompiler::compile_schema(&schema, &vocab, &[0]).unwrap();

    // Walk: `{"text": "서울\n\"ok\"", "tags": ["a", "b"]}`
    let mut s = compiled.initial_state();
    // Unescaped control char token must NEVER be allowed in any state.
    for st in 0..compiled.state_count() {
        assert!(
            !compiled.is_token_allowed(st, 11),
            "unescaped control byte token must be banned in state {st}"
        );
    }

    for &tok in &[1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10] {
        s = compiled
            .advance(s, tok)
            .unwrap_or_else(|| panic!("expected valid transition for token {tok} ({})", vocab[tok as usize]));
    }
    assert!(compiled.is_accept(s));
    assert!(compiled.is_token_allowed(s, 0));

    // Also verify omitting both optional fields (`{"text": ""}`) is accepted!
    let mut s2 = compiled.initial_state();
    for &tok in &[1u32, 2, 4, 10] {
        s2 = compiled.advance(s2, tok).unwrap();
    }
    assert!(compiled.is_accept(s2));
}
