//! CPU Verification Suite for HuggingFace `transformers 4.57` Logits Processors & Warpers
//! (`NoRepeatNGramLogitsProcessor`, `TypicalLogitsWarper`, `EtaLogitsWarper`, `EpsilonLogitsWarper`).

use synop_dtype::PhiloxKey;
use synop_serve::{
    EpsilonLogitsWarper, EtaLogitsWarper, LogitProcessorChain, NoRepeatNGramLogitsProcessor,
    SamplingParams, SeqId, StatelessTokenSampler, StopCriteriaEvaluator, TypicalLogitsWarper,
};

#[test]
fn hf_transformers_logits_processors_and_warpers_cpu() {
    // 1. NoRepeatNGramLogitsProcessor (ngram_size=3): history [1, 2, 5, 1, 2] must ban token 5!
    let mut chain = LogitProcessorChain::new();
    chain.push_stage(Box::new(NoRepeatNGramLogitsProcessor { ngram_size: 3 }));
    let mut logits = vec![1.0f32, 1.0, 1.0, 1.0, 1.0, 100.0];
    let params = SamplingParams::greedy(16);
    chain
        .process_host_logits(SeqId::new(1).unwrap(), &[1, 2, 5, 1, 2], &params, None, &mut logits)
        .unwrap();
    assert!(
        logits[5].is_infinite() && logits[5].is_sign_negative(),
        "NoRepeatNGram must ban token 5"
    );

    // 2. TypicalLogitsWarper: preserves at least `min_tokens_to_keep` and masks atypical outliers.
    let mut typ_chain = LogitProcessorChain::new();
    typ_chain.push_warper(Box::new(TypicalLogitsWarper {
        mass: 0.6,
        min_tokens_to_keep: 2,
    }));
    let mut t_logits = vec![5.0f32, 4.9, 4.8, 0.0, -5.0, -8.0];
    let sto_params = SamplingParams::stochastic(42, 1.0, 0, 1.0, 16);
    typ_chain
        .process_host_logits(SeqId::new(2).unwrap(), &[], &sto_params, None, &mut t_logits)
        .unwrap();
    let kept: usize = t_logits.iter().filter(|v| v.is_finite()).count();
    assert!(kept >= 2 && kept < t_logits.len(), "TypicalLogitsWarper kept={kept}");

    // 3. EtaLogitsWarper & EpsilonLogitsWarper inside StatelessTokenSampler
    let mut eta_chain = LogitProcessorChain::new();
    eta_chain.push_warper(Box::new(EtaLogitsWarper {
        epsilon: 0.05,
        min_tokens_to_keep: 1,
    }));
    eta_chain.push_warper(Box::new(EpsilonLogitsWarper {
        epsilon: 0.02,
        min_tokens_to_keep: 1,
    }));
    let sampler = StatelessTokenSampler::new(PhiloxKey::from_u64(77, 0), eta_chain);
    let stop = StopCriteriaEvaluator::new(&[], 16, 0);
    for step in 0..50u64 {
        let mut s_logits = vec![5.0f32, 4.5, -6.0, -7.0, -8.0];
        let out = sampler
            .sample_host_step(
                SeqId::new(3).unwrap(),
                step,
                step as u32,
                0.0,
                &[],
                &sto_params,
                None,
                &stop,
                &mut s_logits,
            )
            .unwrap();
        // Low-probability tail tokens {2, 3, 4} must be filtered out by Eta/Epsilon!
        assert!(
            out.token_id == 0 || out.token_id == 1,
            "Eta/Epsilon warper should filter out tail token {}",
            out.token_id
        );
    }
}
