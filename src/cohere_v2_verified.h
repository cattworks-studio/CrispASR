// cohere_v2_verified.h — Baseline-preserving verified precision decoder for Cohere Transcribe 2 / Nano.
//
// Native C++17 port of `src/catt_cohere/verified.py` + `src/catt_cohere/phonetics.py`:
//   1. Unconditioned greedy decode B is authoritative.
//   2. 3-channel candidate retrieval (Audio CTC spotter + Text-side phonetic/orthographic + CJK homophones).
//   3. Zero-hit / already-rendered fast exit returns B verbatim with zero extra decoding.
//   4. Targeted small-prompt decode P (<=8 terms) + strictly localized exact-case diff hunk extraction.
//   5. Unconditioned AED + local checked CTC + right-context grammaticality + confident-baseline shield
//      + apples-to-apples raw joint multi-edit check.
#pragma once

#include "cohere_v2_spotter.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace cohere_v2_verified {

struct WordStamp {
    std::string text;
    float t0 = 0.0f;
    float t1 = 0.0f;
};

enum class VerifiedPreset : int32_t {
    Strict   = 0,
    Balanced = 1,
    Legacy   = 2,
};

struct VerifiedConfig {
    VerifiedPreset preset = VerifiedPreset::Strict;
    int max_prompt_terms = 8;
    int max_prompt_tokens = 128;
    float time_overlap_pad_s = 0.45f;
    float max_right_context_drop = 1.2f;
    float max_right_context_drop_ortho = 2.5f;
    float confident_word_lp_floor = -0.10f;
    float min_aed_delta_confident = 0.0f;
    float confident_high_sim_threshold = 0.90f;
    float confident_near_exact_sim_threshold = 0.95f;
    float max_aed_drop_uncertain = 5.2f;
    float high_sim_threshold = 0.84f;
    float max_aed_drop_high_sim = 8.5f;
    float max_aed_drop_ortho = 12.0f;
    float min_ctc_delta_uncertain = -4.5f;
    float min_ctc_delta_confident = 0.05f;
    float min_sim_prompt_corroborated = 0.65f;
    float min_sim_direct_ctc = 0.72f;
    bool allow_text_phonetic_retrieval = true;
    float text_phonetic_min_sim = 0.72f;
    bool allow_direct_ctc_proposals = true;
    bool allow_exact_ortho_snap = true;
    bool allow_exact_cjk_homophone = true;
    int cjk_homophone_min_chars = 3;
    float cjk_homophone_max_aed_drop = 24.0f;
    bool verify_joint_edits = true;
    int max_proposals = 40;
};

struct AppliedEdit {
    size_t start_byte = 0;
    size_t end_byte = 0;
    std::string original;
    std::string replacement;
    std::string canonical;
    float delta_aed = 0.0f;
    float joint_score = 0.0f;
};

struct Callbacks {
    std::function<std::vector<int32_t>(const std::string&)> tokenize_aed;
    std::function<std::string(const std::string&)> run_prompted_decode;
    // Unconditioned AED teacher-forced scoring of `cand_ids` (including final EOS in out_sum_lp;
    // out_tok_lps has length cand_ids.size()).
    std::function<bool(const std::vector<int32_t>&, float& out_sum_lp, std::vector<float>& out_tok_lps)> score_aed;
    std::function<std::vector<int32_t>(const std::string&)> encode_ctc;
    // Optional fast path: suffix-only teacher-forced AED scoring reusing baseline KV slots
    // [0 .. P + prefix_len - 1) populated by greedy decode or an initial full baseline score_aed.
    std::function<bool(const std::vector<int32_t>& cand_ids, size_t prefix_len, const std::vector<float>& base_tok_lps,
                       float& out_sum_lp, std::vector<float>& out_tok_lps)>
        score_aed_suffix;
    // Optional fast path: reuse greedy baseline token log-probabilities when no prompted decode
    // invalidated self-KV and detok/tokenize round-trip matches `base_ids` exactly.
    const std::vector<int32_t>* greedy_base_ids = nullptr;
    const std::vector<float>* greedy_base_lps = nullptr;
    bool greedy_ended_eos = false;
    float greedy_eos_lp = 0.0f;
    bool greedy_kv_valid = false;
};

// Multilingual phonetic & orthographic similarity in [0.0, 1.0].
float multilingual_similarity(const std::string& a, const std::string& b, const std::string& language);

// High-frequency stopword guard (single word or multi-word all-stopword span).
bool is_common_stopword(const std::string& text, const std::string& language);

// Exact-reading CJK homophone check (Mandarin Pinyin / Japanese Kana+Kanji).
bool is_exact_cjk_reading_homophone(const std::string& a, const std::string& b, const std::string& language);

// Execute full baseline-preserving verified precision biasing for one chunk.
std::string run_verified_precision_chunk(
    const std::string& base_text,
    const std::vector<WordStamp>& base_words,
    const cohere_v2_spotter_impl::CompiledSpotter& spotter,
    const cohere_v2_spotter_result* spot_result,
    const std::string& language,
    const float* ctc_logits,
    int T_enc,
    int V_ctc,
    int blank_id,
    bool ctc_logits_are_log_probs,
    const VerifiedConfig& cfg,
    const Callbacks& cb,
    std::vector<AppliedEdit>* out_edits = nullptr);

} // namespace cohere_v2_verified
