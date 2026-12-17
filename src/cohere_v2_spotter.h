// cohere_v2_spotter.h — Layer-8 / Layer-18 CTC keyword spotter for Cohere Transcribe 2 / Nano.
//
// Scales CATT dictionary biasing to 10,000+ glossary terms in a single encoder pass by
// reusing Cohere Transcribe 2's CTC head (Layer-8 alignment CTC or Layer-12/18 Rec-CTC):
//   - Stage A: Max-over-time acoustic pooling across all pre-compiled CSR terms (<0.5 ms).
//   - Stage B: Exact subsequence CTC-WS Viterbi (legacy or duration-aware multi-occurrence)
//              against the local frame-wise greedy baseline (rel[t, v] = z[t, v] - max_u z[t, u] <= 0),
//              yielding length-normalized llr_per_label <= 0 and exact [start_frame, end_frame) spans.
//   - Precision-safe orthographic alias filtering & localized form mapping.
//   - Active term selection + `<|startofcontext|>` prompt builder matching CATT's 3-tier contract.
//
// Zero external dependencies beyond C++17 STL and CrispASR's `core/unicode_categ.h`.
#pragma once

#include "cohere_v2.h"
#include "cohere_v2_itn.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace cohere_v2_spotter_impl {

struct SpotterTermRecord {
    int32_t input_index = 0;
    std::string canonical;
    std::string canonical_cf;
    std::string surface;
    std::string surface_cf;
    int32_t tier = COHERE_V2_TIER_CORE;
    float weight = 1.0f;
    uint32_t flags = COHERE_V2_TERM_NONE;
};

struct CompiledSpotter {
    cohere_v2_spotter_params params{};
    int32_t blank_id = 14964;
    std::string language; // normalized language tag (e.g. "en", "vi", "ja", "auto")
    // All input terms (retained for Tier-1/Tier-2 core promotion and alias -> canonical lookup).
    std::vector<SpotterTermRecord> all_terms;
    // Canonical_cf -> localized display surface (when localized forms were supplied for this language).
    std::unordered_map<std::string, std::string> localized_for_lang;
    // Indexed subset (length-filtered & deduplicated by (canonical_cf, labels)) in CSR layout.
    std::vector<int32_t> indexed_to_all;                  // size N_idx -> index into all_terms
    std::vector<cohere_v2_itn::VariantKind> variant_kinds; // parallel to indexed_to_all
    std::vector<int32_t> label_offsets;                   // size N_idx + 1
    std::vector<int32_t> flat_labels;                     // concatenated CTC label IDs
    // Self-contained copy of the model's Unicode casefold table (optional, ~30 KB).
    std::unordered_map<uint32_t, std::string> casefold_table;
    // Cached pre-compiled VerifiedIndex (built lazily once per (spotter, language) in cohere_v2_verified.cpp).
    mutable std::mutex verified_index_mu;
    mutable std::shared_ptr<const void> verified_index;
    mutable std::string verified_index_lang;
};

// Lowercase / casefold UTF-8 string using optional model casefold table (ASCII fallback when NULL).
std::string casefold_utf8(const std::string& text,
                          const std::unordered_map<uint32_t, std::string>* casefold_table = nullptr);

// Fold Latin / European / Vietnamese diacritics and ligatures to lowercase ASCII (exact match with Python).
std::string ascii_fold_utf8(const std::string& text);

// Return true iff `surface` is a pure casing / apostrophe / hyphen / space / diacritic variant of `canonical`.
bool is_orthographic_or_diacritic_variant(const std::string& canonical, const std::string& surface);

bool has_cjk_or_kana_or_hangul(const std::string& text);
int content_char_count(const std::string& text);
bool passes_length_filter(const std::string& surface, const cohere_v2_spotter_params& params);

// Build compiled spotter from raw terms + caller-supplied label encoder callback.
CompiledSpotter* compile_from_encoder(
    const cohere_v2_spotter_term* terms,
    int n_terms,
    int blank_id,
    const cohere_v2_spotter_params& params,
    const std::function<std::vector<int32_t>(const std::string&)>& encode_fn,
    const std::unordered_map<uint32_t, std::string>* casefold_table = nullptr,
    const char* language = nullptr);

// Build compiled spotter from pre-tokenized CSR labels (ideal for model-free unit tests & custom vocabs).
CompiledSpotter* compile_pretokenized(
    const cohere_v2_spotter_term* terms,
    int n_terms,
    const int32_t* flat_labels,
    const int32_t* label_offsets,
    int blank_id,
    const cohere_v2_spotter_params& params);

// Run Stage-A pooling + Stage-B exact subsequence CTC-WS Viterbi over [T_enc x V_ctc] logits.
// wb_logits (optional) uses Cohere v2 channel-major layout [2][T_mel]: start[0..T_mel-1], end[T_mel..2*T_mel-1].
cohere_v2_spotter_result* spot_logits(
    const CompiledSpotter& spotter,
    const float* ctc_logits,
    int T_enc,
    int V_ctc,
    const float* wb_logits,
    int T_mel,
    int frame_offset,
    bool logits_are_log_probs,
    const char* prev_context,
    float chunk_offset_s = 0.0f);

// Format `<|startofcontext|>` prompt from Tier-1/Tier-2 core + spotted Tier-3 terms (matches engine.py).
std::string build_active_context_prompt(
    const CompiledSpotter& spotter,
    const std::vector<cohere_v2_spotted_term>& spotted,
    const char* prev_context);

// Checked exact marginal CTC forward log-likelihood over [start_frame, end_frame).
// Returns false whenever the window is too short to emit `labels` or yields a non-finite score.
bool score_ctc_window_checked(
    const float* ctc_logits,
    int T_enc,
    int V_ctc,
    const int32_t* labels,
    int n_labels,
    int start_frame,
    int end_frame,
    int blank_id,
    bool logits_are_log_probs,
    float& out_score);

// Checked unnormalized marginal CTC forward log-score over [start_frame, end_frame) using raw
// logits directly (omitting per-frame log-partition Z_t, which cancels identically when comparing
// two label sequences over the exact same window [start_frame, end_frame)).
bool score_ctc_window_relative_checked(
    const float* ctc_logits,
    int T_enc,
    int V_ctc,
    const int32_t* labels,
    int n_labels,
    int start_frame,
    int end_frame,
    int blank_id,
    float& out_score);

// Exact marginal CTC forward log-likelihood over [start_frame, end_frame) (sentinel -50*M on invalid).
float score_ctc_window(
    const float* ctc_logits,
    int T_enc,
    int V_ctc,
    const int32_t* labels,
    int n_labels,
    int start_frame,
    int end_frame,
    int blank_id,
    bool logits_are_log_probs);

// Merge spotted hits from multiple audio chunks (deduplicating by canonical, keeping max combined_score).
cohere_v2_spotter_result* merge_chunk_spot_results(
    const CompiledSpotter& spotter,
    const std::vector<cohere_v2_spotter_result*>& chunk_results,
    const char* prev_context,
    double total_spot_ms);

void free_result(cohere_v2_spotter_result* r);

} // namespace cohere_v2_spotter_impl
