// crispasr_backend_cohere_v2.cpp — CLI adapter for Cohere Transcribe 2 / Nano.
//
// -l takes one of the model's 14 languages, or "auto" / none for the model's
// own language detection (it doesn't report the language it picked).
// --transcript-mode verbatim (default, keeps fillers and repetitions) or clean.
// Decoding is greedy (--beam-size N for beam search); long audio is split
// inside the runtime below the model's 35 s clip limit. --hotwords biases
// greedy decoding toward the listed words.

#include "crispasr_backend.h"
#include "crispasr_backend_utils.h"
#include "whisper_params.h"

#include "cohere_v2.h"
#include "core/asr_context_bias.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream> // KIITA_CTC_SPOTTER_PATCH_V2
#include <sstream>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

bool wants_word_timestamps(const whisper_params& p) {
    return !p.no_timestamps || p.output_wts || p.output_jsn || p.output_jsn_full || p.output_srt || p.output_vtt ||
           p.output_lrc || p.output_csv || p.max_len > 0 || p.split_on_punct || p.diarize;
}

class CohereV2Backend : public CrispasrBackend {
public:
    CohereV2Backend() = default;
    ~CohereV2Backend() override { CohereV2Backend::shutdown(); }

    const char* name() const override { return "cohere_v2"; }

    uint32_t capabilities() const override {
        return CAP_TIMESTAMPS_NATIVE | CAP_WORD_TIMESTAMPS | CAP_LANGUAGE_DETECT | CAP_TOKEN_CONFIDENCE |
               CAP_PUNCTUATION_NATIVE | CAP_INTERNAL_CHUNKING | CAP_BEAM_SEARCH;
    }

    bool init(const whisper_params& p) override {
        cohere_v2_context_params cp = cohere_v2_context_default_params();
        cp.n_threads = p.n_threads;
        cp.verbosity = p.no_prints ? 0 : 1;
        cp.use_gpu = crispasr_backend_should_use_gpu(p);
        // Word timestamps from the model's own heads: the CTC alignment refined by the word
        // boundary head (10 ms), or CRISPASR_COHERE_V2_TIMESTAMPS=ctc for the CTC head alone (80 ms).
        // Only when an output uses times: the two heads are ~12% of the encoder plus the alignment,
        // wasted on plain-text runs (-nt with txt / no file output).
        cp.word_timestamps = wants_word_timestamps(p);
        if (p.beam_size > 1)
            cp.beam_size = p.beam_size;
        const char* ts = std::getenv("CRISPASR_COHERE_V2_TIMESTAMPS");
        cp.timestamp_mode = (ts && std::string(ts) == "ctc") ? COHERE_V2_TIMESTAMPS_CTC : COHERE_V2_TIMESTAMPS_BOUNDARY;
        ctx_ = cohere_v2_init_from_file(p.model.c_str(), cp);
        if (!ctx_) {
            fprintf(stderr, "crispasr[cohere_v2]: failed to load model '%s'\n", p.model.c_str());
            return false;
        }
        // KIITA_CONTEXT_PROMPT_PATCH_V1
        if (!p.context.empty()) {
            cohere_v2_set_context_prompt(ctx_, p.context.c_str(), 280);
        }
        if (const char* gp = std::getenv("CRISPASR_COHERE_V2_GLOSSARY"); gp && *gp) {
            std::ifstream gf(gp);
            if (gf.is_open()) {
                std::vector<std::string> canons, surfs;
                std::vector<int32_t> tiers;
                std::vector<uint32_t> flags;
                std::string line;
                while (std::getline(gf, line)) {
                    while (!line.empty() && (line.back() == '\r' || line.back() == '\n'))
                        line.pop_back();
                    if (line.empty() || line[0] == '#')
                        continue;
                    std::string c_col, s_col, t_col, f_col;
                    std::istringstream iss(line);
                    std::getline(iss, c_col, '\t');
                    if (!std::getline(iss, s_col, '\t') || s_col.empty())
                        s_col = c_col;
                    int32_t tier = COHERE_V2_TIER_LIBRARY;
                    if (std::getline(iss, t_col, '\t') && !t_col.empty()) {
                        if (t_col == "always_on" || t_col == "0") tier = COHERE_V2_TIER_ALWAYS_ON;
                        else if (t_col == "core" || t_col == "1") tier = COHERE_V2_TIER_CORE;
                        else tier = COHERE_V2_TIER_LIBRARY;
                    }
                    uint32_t fl = COHERE_V2_TERM_NONE;
                    if (std::getline(iss, f_col, '\t') && !f_col.empty())
                        fl = (uint32_t)std::strtoul(f_col.c_str(), nullptr, 10);
                    canons.push_back(std::move(c_col));
                    surfs.push_back(std::move(s_col));
                    tiers.push_back(tier);
                    flags.push_back(fl);
                }
                std::vector<cohere_v2_spotter_term> cterms(canons.size());
                for (size_t i = 0; i < canons.size(); ++i) {
                    cterms[i].canonical = canons[i].c_str();
                    cterms[i].surface = surfs[i].c_str();
                    cterms[i].tier = tiers[i];
                    cterms[i].weight = 1.0f;
                    cterms[i].flags = flags[i];
                }
                cohere_v2_spotter_params sp = cohere_v2_spotter_default_params();
                bool use_verified = false;
                if (cohere_v2_has_rec_ctc(ctx_)) {
                    use_verified = true;
                    if (const char* v = std::getenv("CRISPASR_COHERE_V2_VERIFIED"); v && *v)
                        use_verified = (std::strcmp(v, "0") != 0);
                    sp.stage_a_min_mean_logp = -9.0f;
                    sp.stage_a_top_k = 250;
                    if (use_verified) {
                        // Kiita Nano v1.6.0 vp5 verified precision defaults (preset controlled via
                        // CRISPASR_COHERE_V2_VERIFIED_PRESET=strict|balanced|legacy, default strict)
                        sp.use_max_shifted_logits = false;
                        sp.min_llr_per_label = -3.6f;
                        sp.stage_b_top_k = 16;
                        sp.use_boundary_head = true;
                        sp.boundary_weight = 0.05f;
                        sp.auto_prompt = true;
                        sp.keep_core_always_active = false;
                        sp.max_always_active_core = 0;
                        sp.max_prompt_terms = 8;
                        sp.max_prompt_tokens = 128;
                        sp.include_aliases_in_prompt = false;
                        sp.include_localized_in_prompt = true;
                        sp.index_lowercase_variant = true;
                        sp.index_non_orthographic_aliases = false;
                        sp.max_internal_blank_frames = 6;
                        sp.max_span_frames_per_label = 4.0f;
                        sp.max_occurrences_per_term = 3;
                        sp.wb_window_mel_frames = 12;
                        sp.verified_precision = true;
                        sp.verified_max_prompt_terms = 8;
                        sp.verified_max_prompt_tokens = 128;
                        sp.verified_time_overlap_pad_s = 0.45f;
                    } else {
                        sp.min_llr_per_label = -4.2f;
                        sp.use_max_shifted_logits = true;
                    }
                }
                if (const char* v = std::getenv("CRISPASR_COHERE_V2_SPOT_MIN_LLR"); v && *v)
                    sp.min_llr_per_label = std::strtof(v, nullptr);
                if (const char* v = std::getenv("CRISPASR_COHERE_V2_SPOT_MAX_SHIFTED"); v && *v)
                    sp.use_max_shifted_logits = (std::strcmp(v, "0") != 0);
                const char* glang = (p.language.empty() || p.language == "auto") ? nullptr : p.language.c_str();
                spotter_ = cohere_v2_spotter_create(ctx_, cterms.data(), (int)cterms.size(), glang, sp);
                if (spotter_) {
                    cohere_v2_set_spotter(ctx_, spotter_);
                    if (!p.no_prints) {
                        const char* preset_env = std::getenv("CRISPASR_COHERE_V2_VERIFIED_PRESET");
                        const char* preset_lbl = (preset_env && *preset_env) ? preset_env : "strict";
                        if (use_verified)
                            fprintf(stderr, "crispasr[cohere_v2]: compiled vp5 (%s) verified CTC spotter (%d indexed / %d terms) from '%s'\n",
                                    preset_lbl, cohere_v2_spotter_num_indexed(spotter_), cohere_v2_spotter_num_terms(spotter_), gp);
                        else
                            fprintf(stderr, "crispasr[cohere_v2]: compiled CTC spotter (%d indexed / %d terms) from '%s'\n",
                                    cohere_v2_spotter_num_indexed(spotter_), cohere_v2_spotter_num_terms(spotter_), gp);
                    }
                }
            }
        }
        if (!p.hotwords.empty()) {
            const auto hw = core_context_bias::parse_hotwords(p.hotwords);
            std::vector<const char*> ptrs;
            for (const auto& s : hw)
                ptrs.push_back(s.c_str());
            cohere_v2_set_hotwords(ctx_, ptrs.data(), (int)ptrs.size(), p.hotwords_boost);
            if (p.beam_size > 1 && !p.no_prints)
                fprintf(stderr,
                        "crispasr[cohere_v2]: --hotwords applies to greedy decoding; ignored with --beam-size\n");
        }
        return true;
    }

    std::vector<crispasr_segment> transcribe(const float* samples, int n_samples, int64_t t_offset_cs,
                                             const whisper_params& params) override {
        std::vector<crispasr_segment> out;
        if (!ctx_)
            return out;
        const char* lang = (params.language.empty() || params.language == "auto") ? nullptr : params.language.c_str();
        if (lang && !cohere_v2_is_supported_language(ctx_, lang)) {
            fprintf(stderr, "crispasr[cohere_v2]: language '%s' is not supported by this model\n", lang);
            return out;
        }
        cohere_v2_set_frequency_penalty(ctx_, params.frequency_penalty);
        cohere_v2_set_chunk_seconds(ctx_, params.chunk_seconds_explicit ? params.chunk_seconds : 0);
        const char* mode = params.transcript_mode.empty() ? nullptr : params.transcript_mode.c_str();
        cohere_v2_result* r =
            cohere_v2_transcribe_with_timestamps(ctx_, samples, n_samples, lang, mode, wants_word_timestamps(params));
        if (!r)
            return out;
        crispasr_segment seg;
        seg.t0 = t_offset_cs;
        seg.t1 = t_offset_cs + (int64_t)n_samples * 100 / 16000;
        seg.text = r->text;
        for (int i = 0; i < r->n_tokens; i++) {
            crispasr_token tok;
            tok.id = r->tokens[i];
            tok.text = cohere_v2_token_text(ctx_, tok.id);
            tok.confidence = std::exp(r->token_logprobs[i]);
            seg.tokens.push_back(std::move(tok));
        }
        for (int i = 0; i < r->n_words; i++) {
            crispasr_word w;
            w.text = r->words[i].text;
            w.t0 = t_offset_cs + (int64_t)std::lround(r->words[i].t0 * 100.0f);
            w.t1 = t_offset_cs + (int64_t)std::lround(r->words[i].t1 * 100.0f);
            seg.words.push_back(std::move(w));
        }
        if (!seg.words.empty()) {
            seg.t0 = seg.words.front().t0;
            seg.t1 = seg.words.back().t1;
        }
        if (r->align_error && !params.no_prints)
            fprintf(stderr, "crispasr[cohere_v2]: word timestamps: %s\n", r->align_error);
        if (spotter_ && std::getenv("CRISPASR_COHERE_V2_SPOT_PRINT") && !params.no_prints) {
            if (const auto* sr = cohere_v2_get_last_spot_result(ctx_)) {
                fprintf(stderr, "crispasr[cohere_v2]: ctc_spot %.2f ms, %d hits:", sr->spot_ms, sr->n_spotted);
                for (int i = 0; i < sr->n_spotted && i < 12; ++i)
                    fprintf(stderr, " %s(%.2f@%.2f-%.2fs)", sr->spotted[i].canonical, sr->spotted[i].llr_per_label, sr->spotted[i].start_s, sr->spotted[i].end_s);
                fprintf(stderr, "\n");
            }
        }
        out.push_back(std::move(seg));
        cohere_v2_result_free(r);
        return out;
    }

    void shutdown() override {
        if (ctx_) {
            cohere_v2_set_spotter(ctx_, nullptr);
            cohere_v2_free(ctx_);
            ctx_ = nullptr;
        }
        if (spotter_) {
            cohere_v2_spotter_free(spotter_);
            spotter_ = nullptr;
        }
    }

private:
    cohere_v2_context* ctx_ = nullptr;
    cohere_v2_spotter* spotter_ = nullptr;
};

} // namespace

std::unique_ptr<CrispasrBackend> crispasr_make_cohere_v2_backend() {
    return std::unique_ptr<CrispasrBackend>(new CohereV2Backend());
}
