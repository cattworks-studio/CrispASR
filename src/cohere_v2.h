// cohere_v2.h — Cohere Transcribe 2 / Transcribe 2 Nano (HF `cohere_asr_v2`).
//
// FastConformer encoder (RMSNorm, RoPE + QK-norm attention, SwiGLU macaron
// feed-forwards, conv module with BatchNorm) and a GQA transformer decoder with
// RoPE, QK-norm and cross-attention. GGUF arch `cohere-transcribe-v2`, written
// by models/convert-cohere-asr-v2-to-gguf.py. Separate from cohere.h so the
// 03-2026 runtime and its GGUFs are untouched.
//
// Stage entry points (mel / encoder / bridge / CTC / greedy decode) exist for
// crispasr-diff against tools/reference_backends/cohere_v2.py. All returned
// buffers are malloc'd; release them with free().
#pragma once

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// KIITA_CTC_SPOTTER_PATCH_V2
#ifndef COHERE_V2_API
#  if defined(_WIN32) && defined(COHERE_V2_BUILD)
#    define COHERE_V2_API __declspec(dllexport)
#  elif defined(__GNUC__) || defined(__clang__)
#    define COHERE_V2_API __attribute__((visibility("default")))
#  else
#    define COHERE_V2_API
#  endif
#endif

struct cohere_v2_context;

enum cohere_v2_timestamp_mode {
    COHERE_V2_TIMESTAMPS_BOUNDARY = 0, // CTC anchors refined by the word boundary head, 10 ms
    COHERE_V2_TIMESTAMPS_CTC = 1,      // the word timestamp (CTC) head alone, 80 ms frames
};

struct cohere_v2_context_params {
    int n_threads;
    int verbosity; // 0 silent, 1 load info, 2 per-chunk debug
    bool use_gpu;
    int max_new_tokens; // per chunk; 0 = the model's generation max_length
    bool word_timestamps;
    int timestamp_mode; // enum cohere_v2_timestamp_mode
    int beam_size;      // 1 = greedy (default, the reference's default); > 1 = beam search
};

struct cohere_v2_word {
    char* text; // as written in the transcript, punctuation included
    float t0;   // seconds from the start of the audio
    float t1;
};

struct cohere_v2_result {
    char* text;
    char language[16]; // the language requested ("auto" when detected; the model doesn't report it)
    int n_tokens;      // generated tokens across all chunks (no prompt, no EOS)
    int32_t* tokens;
    float* token_logprobs; // log-softmax of each generated token
    // Word timestamps (params.word_timestamps). Byte-fallback characters are
    // kept whole; punctuation without a CTC label is attached to a timed neighbor.
    int n_words;
    struct cohere_v2_word* words;
    char* align_error; // NULL, or why words are missing / timestamps failed
};

COHERE_V2_API struct cohere_v2_context_params cohere_v2_context_default_params(void);
COHERE_V2_API struct cohere_v2_context* cohere_v2_init_from_file(const char* path, struct cohere_v2_context_params params);
COHERE_V2_API void cohere_v2_free(struct cohere_v2_context* ctx);

// language: one of the supported codes, "auto" or NULL (= auto).
// mode: "verbatim" (default when NULL) or "clean".
COHERE_V2_API struct cohere_v2_result* cohere_v2_transcribe_ex(struct cohere_v2_context* ctx, const float* samples, int n_samples,
                                                 const char* language, const char* mode);
// Run with the context's timestamp setting, or suppress word timestamps for this call.
COHERE_V2_API struct cohere_v2_result* cohere_v2_transcribe_with_timestamps(struct cohere_v2_context* ctx, const float* samples,
                                                              int n_samples, const char* language, const char* mode,
                                                              bool word_timestamps);
COHERE_V2_API void cohere_v2_result_free(struct cohere_v2_result* r);
COHERE_V2_API char* cohere_v2_transcribe(struct cohere_v2_context* ctx, const float* samples, int n_samples, const char* language);

COHERE_V2_API void cohere_v2_set_beam_size(struct cohere_v2_context* ctx, int beam_size); // <= 1: greedy
// Greedy decoding: subtract `penalty` from a token's logit for each time it was already generated in the chunk.
// <= 0 (default): off. Beam search ignores it, including the beam-5 retry of a looping chunk. Counts run over the
// whole chunk, so it also pushes down commas and articles: 0.4 turned a correct 33 s transcript into nonsense (#672).
COHERE_V2_API void cohere_v2_set_frequency_penalty(struct cohere_v2_context* ctx, float penalty);
// Longest chunk the model decodes at once, in seconds; 0 (default) = the model's maximum (35), which is also the cap.
COHERE_V2_API void cohere_v2_set_chunk_seconds(struct cohere_v2_context* ctx, int seconds);
// Contextual biasing, with the same arguments as parakeet_set_hotwords: in greedy decoding `boost` (default 2)
// is added to a starting token with at least two Unicode letters or numbers. Each continuation gets 2 * boost,
// even after a weaker start. Each matching "word^weight" adds its weight once upon completion.
// Beam search ignores them. n_hotwords = 0 clears them.
COHERE_V2_API void cohere_v2_set_hotwords(struct cohere_v2_context* ctx, const char** hotwords, int n_hotwords, float boost);
// KIITA_CONTEXT_PROMPT_PATCH_V1
// Kiita Context-LoRA keyterm prompt: tokenize text (capped at max_tokens, <=0 => 280) and inject
// between <|startofcontext|> and <|startoftranscript|>. Pass NULL or "" to clear.
COHERE_V2_API void cohere_v2_set_context_prompt(struct cohere_v2_context* ctx, const char* context_text, int max_tokens);
// Pre-tokenized variant: inject exact token IDs right after <|startofcontext|>. Pass n_ids<=0 to clear.
COHERE_V2_API void cohere_v2_set_context_prompt_ids(struct cohere_v2_context* ctx, const int32_t* ids, int n_ids);
COHERE_V2_API bool cohere_v2_is_supported_language(struct cohere_v2_context* ctx, const char* language);
COHERE_V2_API int cohere_v2_n_enc_layers(struct cohere_v2_context* ctx);
COHERE_V2_API int cohere_v2_n_mels(struct cohere_v2_context* ctx);
COHERE_V2_API int cohere_v2_d_enc(struct cohere_v2_context* ctx);
COHERE_V2_API int cohere_v2_d_dec(struct cohere_v2_context* ctx);
COHERE_V2_API int cohere_v2_vocab_size(struct cohere_v2_context* ctx);
COHERE_V2_API const char* cohere_v2_token_text(struct cohere_v2_context* ctx, int id);

// ---- stages (crispasr-diff) ----
// Log-mel features, time-major (T, n_mels).
COHERE_V2_API float* cohere_v2_compute_mel(struct cohere_v2_context* ctx, const float* samples, int n_samples, int* out_T);
// Encoder on mel (T_mel, n_mels). Returns encoder_output (T_enc, d_enc), after the final RMSNorm.
// dumps (optional, each T_enc*d_enc floats): [0] pre-encode output, [1..4] layer-0 after ff1/attn/conv/ff2,
// [5 + i] after encoder layer i. Pass NULL entries to skip.
COHERE_V2_API float* cohere_v2_run_encoder(struct cohere_v2_context* ctx, const float* mel, int T_mel, int* out_T_enc, int* out_d,
                             float** dumps, int n_dumps);
// Encoder -> decoder bridge, (T_enc, d_dec).
COHERE_V2_API float* cohere_v2_bridge(struct cohere_v2_context* ctx, const float* enc, int T_enc);
// Raw auxiliary CTC head logits, (T_enc, V_ctc).
COHERE_V2_API float* cohere_v2_ctc_logits(struct cohere_v2_context* ctx, const float* enc, int T_enc, int* out_V);
// Decoder prompt for language/mode (see transcribe_ex). Returns the count, or -1 on an unknown language/mode.
COHERE_V2_API int cohere_v2_build_prompt(struct cohere_v2_context* ctx, const char* language, const char* mode, int32_t* out,
                           int cap);
// Greedy decode over an encoder output. Returns the generated ids (no prompt, no EOS);
// out_logits (optional) receives n_steps * vocab raw logits, one row per step (row 0 = after the prompt).
COHERE_V2_API int32_t* cohere_v2_decode_greedy(struct cohere_v2_context* ctx, const float* enc, int T_enc, const int32_t* prompt,
                                 int n_prompt, int max_new_tokens, int* out_n, float** out_logits, int* out_n_steps);


// ---- Layer-8 Bayes-risk CTC keyword spotter (Kiita / CATT 10,000+ terms) ----

enum cohere_v2_term_tier {
    COHERE_V2_TIER_ALWAYS_ON = 0, // Tier 1: always promoted into <|startofcontext|>
    COHERE_V2_TIER_CORE      = 1, // Tier 2: kept active up to max_always_active_core
    COHERE_V2_TIER_LIBRARY   = 2, // Tier 3: dynamically spotted via Layer-8 CTC
};

enum cohere_v2_term_flags {
    COHERE_V2_TERM_NONE             = 0,
    COHERE_V2_TERM_IS_ALIAS         = 1 << 0,
    COHERE_V2_TERM_IS_ORTHO_VARIANT = 1 << 1,
    COHERE_V2_TERM_IS_LOCALIZED     = 1 << 2,
};

struct cohere_v2_spotter_term {
    const char* canonical; // Canonical spelling for prompt (NULL => surface)
    const char* surface;   // Surface string matched acoustically via Layer-8 CTC
    int32_t tier;          // enum cohere_v2_term_tier
    float weight;          // Tie-break weight (<=0 => 1.0f)
    uint32_t flags;        // bitmask of enum cohere_v2_term_flags
};

struct cohere_v2_spotter_params {
    int32_t stage_a_top_k;               // default: 200
    float   stage_a_min_mean_logp;       // default: -7.5f
    int32_t stage_b_top_k;               // default: 30
    float   min_llr_per_label;           // default: -2.6f
    bool    use_boundary_head;           // default: true (no-op when wb.* absent)
    float   boundary_weight;             // default: 0.15f
    int32_t min_term_chars_latin;        // default: 3
    int32_t min_term_chars_cjk;          // default: 2
    bool    use_max_shifted_logits;      // default: false (exact log_softmax Stage A)
    bool    auto_prompt;                 // default: true (inject core + spotted into <|startofcontext|>)
    bool    keep_core_always_active;     // default: true
    int32_t max_always_active_core;      // default: 60
    int32_t max_prompt_terms;            // default: 60
    int32_t max_prompt_tokens;           // default: 280
    bool    include_aliases_in_prompt;   // default: false
    bool    include_localized_in_prompt; // default: true
    // KIITA_REC_CTC_PATCH_V3
    bool    index_lowercase_variant;     // default: true (boosts case-sensitive AED Rec-CTC recall)
    // KIITA_VERIFIED_PRECISION_PATCH_V4
    bool    index_non_orthographic_aliases; // default: true (legacy); false for precision-safe mode
    int32_t max_internal_blank_frames;      // default: 0 (legacy unbounded); 6 for duration-aware Viterbi
    float   max_span_frames_per_label;      // default: 0.0f (legacy unbounded); 4.0f for duration-aware
    int32_t max_occurrences_per_term;       // default: 1 (legacy); 3 for multi-occurrence spotting
    int32_t wb_window_mel_frames;           // default: 12 (+/-120ms for Rec-CTC emission delay)
    bool    verified_precision;             // default: false; true enables baseline-preserving verified biasing
    int32_t verified_max_prompt_terms;      // default: 8
    int32_t verified_max_prompt_tokens;     // default: 128
    float   verified_time_overlap_pad_s;    // default: 0.45f
};

struct cohere_v2_spotted_term {
    int32_t term_index;
    char*   canonical;
    char*   surface;
    int32_t tier;
    int32_t start_frame;
    int32_t end_frame;
    float   start_s;
    float   end_s;
    float   stage_a_score;
    float   llr_per_label;
    float   boundary_bonus;
    float   combined_score;
};

struct cohere_v2_spotter_result {
    int32_t n_spotted;
    struct cohere_v2_spotted_term* spotted;
    char*   context_prompt; // Formatted <|startofcontext|> string (may be NULL)
    double  spot_ms;
};

struct cohere_v2_spotter;

COHERE_V2_API void cohere_v2_free_buffer(void* ptr);
COHERE_V2_API int cohere_v2_ctc_blank_id(struct cohere_v2_context* ctx);
COHERE_V2_API int cohere_v2_ctc_vocab_size(struct cohere_v2_context* ctx);
COHERE_V2_API int cohere_v2_encode_ctc_labels(struct cohere_v2_context* ctx, const char* text, const char* language,
                                              int32_t* out, int cap);
COHERE_V2_API bool cohere_v2_has_rec_ctc(struct cohere_v2_context* ctx);
COHERE_V2_API int cohere_v2_spotter_blank_id(struct cohere_v2_context* ctx);
COHERE_V2_API int cohere_v2_spotter_vocab_size(struct cohere_v2_context* ctx);
COHERE_V2_API int cohere_v2_encode_spotter_labels(struct cohere_v2_context* ctx, const char* text,
                                                  const char* language, int32_t* out, int cap);
COHERE_V2_API float* cohere_v2_rec_ctc_logits(struct cohere_v2_context* ctx, const float* hidden, int T_enc,
                                              int* out_V);

COHERE_V2_API struct cohere_v2_spotter_params cohere_v2_spotter_default_params(void);
COHERE_V2_API struct cohere_v2_spotter* cohere_v2_spotter_create(struct cohere_v2_context* ctx,
                                                                 const struct cohere_v2_spotter_term* terms,
                                                                 int n_terms, const char* language,
                                                                 struct cohere_v2_spotter_params params);
COHERE_V2_API struct cohere_v2_spotter* cohere_v2_spotter_create_pretokenized(
    const struct cohere_v2_spotter_term* terms, int n_terms, const int32_t* flat_labels, const int32_t* label_offsets,
    int blank_id, struct cohere_v2_spotter_params params);
COHERE_V2_API void cohere_v2_spotter_free(struct cohere_v2_spotter* spotter);
COHERE_V2_API int cohere_v2_spotter_num_terms(const struct cohere_v2_spotter* spotter);
COHERE_V2_API int cohere_v2_spotter_num_indexed(const struct cohere_v2_spotter* spotter);

COHERE_V2_API struct cohere_v2_spotter_result* cohere_v2_spotter_spot_logits(
    const struct cohere_v2_spotter* spotter, const float* ctc_logits, int T_enc, int V_ctc, const float* wb_logits,
    int T_mel, int frame_offset, bool logits_are_log_probs, const char* prev_context);
COHERE_V2_API void cohere_v2_spotter_result_free(struct cohere_v2_spotter_result* r);
COHERE_V2_API float cohere_v2_ctc_score_window(const float* ctc_logits, int T_enc, int V_ctc, const int32_t* labels,
                                               int n_labels, int start_frame, int end_frame, int blank_id,
                                               bool logits_are_log_probs);

// Attach a pre-compiled spotter to a context (borrowed pointer; caller retains ownership).
// Pass NULL to detach. When params.auto_prompt is true, cohere_v2_transcribe* runs Layer-8 CTC
// spotting inside the single encoder pass and dynamically builds each chunk's <|startofcontext|> prompt.
COHERE_V2_API void cohere_v2_set_spotter(struct cohere_v2_context* ctx, const struct cohere_v2_spotter* spotter);
COHERE_V2_API void cohere_v2_set_previous_context(struct cohere_v2_context* ctx, const char* prev_text);
// Inspect spotted terms & formatted context prompt from the most recent transcribe call (owned by ctx).
COHERE_V2_API const struct cohere_v2_spotter_result* cohere_v2_get_last_spot_result(
    const struct cohere_v2_context* ctx);
// KIITA_VERIFIED_PRECISION_PATCH_V5
enum cohere_v2_verified_preset {
    COHERE_V2_VERIFIED_STRICT   = 0,
    COHERE_V2_VERIFIED_BALANCED = 1,
    COHERE_V2_VERIFIED_LEGACY   = 2,
};

COHERE_V2_API bool cohere_v2_set_verified_preset(struct cohere_v2_context* ctx, int32_t preset);
COHERE_V2_API float cohere_v2_verified_similarity(const char* a, const char* b, const char* language);
COHERE_V2_API bool cohere_v2_is_ortho_variant(const char* canonical, const char* surface);

// KIITA_GATED_LORA_PATCH_V6
COHERE_V2_API bool cohere_v2_has_embedded_lora(const struct cohere_v2_context* ctx);
COHERE_V2_API int cohere_v2_embedded_lora_rank(const struct cohere_v2_context* ctx);
COHERE_V2_API float cohere_v2_embedded_lora_scale(const struct cohere_v2_context* ctx);

#ifdef __cplusplus
}
#endif
