// cohere_v2_spotter.cpp — Layer-8 / Layer-18 CTC keyword spotter implementation.
#include "cohere_v2_spotter.h"
#include "cohere_v2_unicode_tables.inc"

#include "core/unicode_categ.h"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <unordered_set>

namespace cohere_v2_spotter_impl {

namespace {

constexpr float kEncoderFrameS = 0.08f;
constexpr int kMelSubsampleFactor = 8;
constexpr float kNegInf = -1e30f;

char* dup_str(const std::string& s) {
    char* p = (char*)std::malloc(s.size() + 1);
    if (p) {
        std::memcpy(p, s.data(), s.size());
        p[s.size()] = '\0';
    }
    return p;
}

std::string trim_copy(const char* s) {
    if (!s)
        return {};
    size_t len = std::strlen(s);
    size_t a = 0;
    while (a < len && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n'))
        ++a;
    while (len > a && (s[len - 1] == ' ' || s[len - 1] == '\t' || s[len - 1] == '\r' || s[len - 1] == '\n'))
        --len;
    return std::string(s + a, len - a);
}

void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back((char)cp);
    } else if (cp < 0x800) {
        out.push_back((char)(0xC0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back((char)(0xE0 | (cp >> 12)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        out.push_back((char)(0xF0 | (cp >> 18)));
        out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    }
}

inline float fast_logsigmoid(float x) {
    // Numerically stable log(1 / (1 + exp(-x))) = -log(1 + exp(-x))
    return x >= 0.0f ? -std::log1p(std::exp(-x)) : x - std::log1p(std::exp(x));
}

inline double logaddexp_d(double a, double b) {
    if (a == -std::numeric_limits<double>::infinity())
        return b;
    if (b == -std::numeric_limits<double>::infinity())
        return a;
    const double hi = a > b ? a : b;
    const double lo = a > b ? b : a;
    return hi + std::log1p(std::exp(lo - hi));
}

bool contains_special_delim(const std::string& s) {
    return s.find("<|") != std::string::npos || s.find("|>") != std::string::npos;
}

const cohere_v2_unicode_tables::LatinFoldEntry* find_latin_fold(uint32_t cp) {
    const auto* beg = cohere_v2_unicode_tables::kLatinFoldTable;
    const auto* end = beg + cohere_v2_unicode_tables::kLatinFoldCount;
    const auto* it = std::lower_bound(
        beg, end, cp, [](const cohere_v2_unicode_tables::LatinFoldEntry& e, uint32_t v) { return e.cp < v; });
    return (it != end && it->cp == cp) ? it : nullptr;
}

bool is_ortho_strip_cp(uint32_t cp) {
    if (cp == '\'' || cp == 0x2019 || cp == 0x2018 || cp == '`' ||
        cp == '-' || cp == 0x2013 || cp == 0x2014 || cp == '_' ||
        cp == ':' || cp == '.' || cp == ',' || cp == '!' || cp == '?' ||
        cp == 0x00B7 || cp == 0x30FB || cp == 0xFF65) {
        return true;
    }
    return cp == ' ' || (cp >= 0x09 && cp <= 0x0D) || core_unicode::category(cp) == core_unicode::CAT_WS;
}

bool is_combining_mark_cp(uint32_t cp) {
    return (cp >= 0x0300 && cp <= 0x036F) || (cp >= 0x1AB0 && cp <= 0x1AFF) ||
           (cp >= 0x1DC0 && cp <= 0x1DFF) || (cp >= 0xFE20 && cp <= 0xFE2F);
}

std::string fold_diacritics_and_punct(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    size_t i = 0;
    while (i < text.size()) {
        const uint32_t cp = core_unicode::utf8_next(text.data(), text.size(), i);
        if (is_combining_mark_cp(cp) || is_ortho_strip_cp(cp))
            continue;
        if (cp >= 'A' && cp <= 'Z') {
            out.push_back((char)(cp + 32));
        } else if (cp < 0x80) {
            out.push_back((char)cp);
        } else if (const auto* fe = find_latin_fold(cp)) {
            out += fe->ascii_fold;
        } else {
            append_utf8(out, cp);
        }
    }
    return out;
}

bool should_skip_non_ortho_alias(const SpotterTermRecord& rec, const cohere_v2_spotter_params& params) {
    if (params.index_non_orthographic_aliases)
        return false;
    if ((rec.flags & COHERE_V2_TERM_IS_ALIAS) == 0)
        return false;
    if ((rec.flags & COHERE_V2_TERM_IS_ORTHO_VARIANT) != 0)
        return false;
    return !is_orthographic_or_diacritic_variant(rec.canonical, rec.surface);
}

struct DedupKey {
    std::string canon_cf;
    std::vector<int32_t> labels;
    bool operator==(const DedupKey& o) const {
        return canon_cf == o.canon_cf && labels == o.labels;
    }
};

struct DedupKeyHash {
    size_t operator()(const DedupKey& k) const noexcept {
        size_t h = std::hash<std::string>{}(k.canon_cf);
        for (int32_t v : k.labels)
            h ^= (size_t)v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

struct PairKey {
    std::string a;
    std::string b;
    bool operator==(const PairKey& o) const { return a == o.a && b == o.b; }
};

struct PairKeyHash {
    size_t operator()(const PairKey& p) const noexcept {
        size_t h = std::hash<std::string>{}(p.a);
        h ^= std::hash<std::string>{}(p.b) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

struct ViterbiSpan {
    float llr;
    int32_t start;
    int32_t end;
};

// Exact subsequence CTC-WS Viterbi for one candidate (matches Python _viterbi_kernel line-for-line).
// rel_sub has shape [T_enc x U] row-major, values <= 0.
void viterbi_single_candidate(
    const float* rel_sub,
    int T_enc,
    int U,
    const int32_t* remapped_labels,
    int M,
    int32_t remapped_blank,
    std::vector<int32_t>& state_tok,
    std::vector<uint8_t>& can_skip,
    std::vector<float>& dp,
    std::vector<float>& nxt,
    std::vector<int32_t>& st,
    std::vector<int32_t>& nxt_st,
    float& out_llr_per_label,
    int32_t& out_start,
    int32_t& out_end) {

    const int fs = 2 * M - 1;
    const int n_states = fs + 1;
    state_tok.assign((size_t)n_states, remapped_blank);
    can_skip.assign((size_t)n_states, 0);
    for (int i = 0; i < M; ++i) {
        const int s = 2 * i + 1;
        state_tok[s] = remapped_labels[i];
        if (i > 0 && remapped_labels[i] != remapped_labels[i - 1])
            can_skip[s] = 1;
    }

    dp.assign((size_t)n_states, kNegInf);
    nxt.resize((size_t)n_states);
    st.assign((size_t)n_states, 0);
    nxt_st.resize((size_t)n_states);

    float b_sc = kNegInf;
    int32_t b_s = 0;
    int32_t b_e = 1;
    const int32_t tok1 = state_tok[1];

    for (int t = 0; t < T_enc; ++t) {
        const float* row = rel_sub + (size_t)t * U;

        // State 0: free wildcard blank entry at frame t
        nxt[0] = 0.0f;
        nxt_st[0] = t;

        // State 1 (first non-blank label y_0): stay vs fresh wildcard entry at frame t
        const float stay1 = dp[1];
        const float e1 = row[tok1];
        if (stay1 >= 0.0f) {
            nxt[1] = stay1 + e1;
            nxt_st[1] = st[1];
        } else {
            nxt[1] = e1;
            nxt_st[1] = t;
        }

        // States s = 2 .. fs
        for (int s = 2; s <= fs; ++s) {
            float bp = dp[s];
            int32_t bs = st[s];
            const float adv = dp[s - 1];
            if (adv > bp) {
                bp = adv;
                bs = st[s - 1];
            }
            if (s > 2 && can_skip[s]) {
                const float sk = dp[s - 2];
                if (sk > bp) {
                    bp = sk;
                    bs = st[s - 2];
                }
            }
            nxt[s] = bp + row[state_tok[s]];
            nxt_st[s] = bs;
        }

        dp.swap(nxt);
        st.swap(nxt_st);

        const float cs = dp[fs];
        const int32_t cst = st[fs];
        if (cs > b_sc) {
            b_sc = cs;
            b_s = cst;
            b_e = t + 1;
        } else if (cs == b_sc && cst == b_s) {
            // Extend span across tied repeated final label frames
            b_e = t + 1;
        }
    }

    out_llr_per_label = b_sc / (float)M;
    out_start = b_s;
    out_end = b_e;
}

// Duration-aware subsequence CTC Viterbi returning top non-overlapping spans per candidate.
// Exact C++ port of Python `_stage_b_viterbi_duration_aware_np`.
void viterbi_duration_aware_candidate(
    const float* rel_sub,
    int T_enc,
    int U,
    const int32_t* remapped_labels,
    int M,
    int32_t remapped_blank,
    int max_internal_blank_frames,
    float max_span_frames_per_label,
    int max_occurrences,
    float min_llr_per_label,
    std::vector<int32_t>& state_tok,
    std::vector<uint8_t>& can_skip,
    std::vector<float>& dp,
    std::vector<float>& nxt,
    std::vector<int32_t>& st,
    std::vector<int32_t>& nxt_st,
    std::vector<int32_t>& blank_run,
    std::vector<int32_t>& nxt_br,
    std::vector<ViterbiSpan>& out_spans) {

    out_spans.clear();
    if (M <= 0 || T_enc <= 0)
        return;

    const int fs = 2 * M - 1;
    const int n_states = fs + 1;
    state_tok.assign((size_t)n_states, remapped_blank);
    can_skip.assign((size_t)n_states, 0);
    for (int i = 0; i < M; ++i) {
        const int s = 2 * i + 1;
        state_tok[s] = remapped_labels[i];
        if (i > 0 && remapped_labels[i] != remapped_labels[i - 1])
            can_skip[s] = 1;
    }

    const int max_gap = std::max(0, max_internal_blank_frames);
    const int max_occ = std::max(1, max_occurrences);
    const int max_span = (max_span_frames_per_label > 0.0f)
                             ? std::max(8, (int)std::ceil((float)M * max_span_frames_per_label + 4.0f))
                             : (T_enc + 1);

    dp.assign((size_t)n_states, kNegInf);
    nxt.resize((size_t)n_states);
    st.assign((size_t)n_states, 0);
    nxt_st.resize((size_t)n_states);
    blank_run.assign((size_t)n_states, 0);
    nxt_br.resize((size_t)n_states);

    const int32_t tok1 = state_tok[1];
    std::vector<ViterbiSpan> frame_hits;
    frame_hits.reserve(32);

    for (int t = 0; t < T_enc; ++t) {
        const float* row = rel_sub + (size_t)t * U;
        std::fill(nxt.begin(), nxt.end(), kNegInf);
        std::fill(nxt_st.begin(), nxt_st.end(), 0);
        std::fill(nxt_br.begin(), nxt_br.end(), 0);

        nxt[0] = 0.0f;
        nxt_st[0] = t;
        nxt_br[0] = 0;

        const float stay1 = dp[1];
        const float e1 = row[tok1];
        if (stay1 >= 0.0f && (t + 1 - st[1]) <= max_span) {
            nxt[1] = stay1 + e1;
            nxt_st[1] = st[1];
        } else {
            nxt[1] = e1;
            nxt_st[1] = t;
        }
        nxt_br[1] = 0;

        for (int s = 2; s <= fs; ++s) {
            const bool is_internal_blank = (s % 2) == 0;
            float bp = kNegInf;
            int32_t bs = t;
            int32_t bbr = 0;

            if (dp[s] > kNegInf * 0.5f && (t + 1 - st[s]) <= max_span) {
                if (!is_internal_blank || max_gap == 0 || blank_run[s] < max_gap) {
                    bp = dp[s];
                    bs = st[s];
                    bbr = is_internal_blank ? (blank_run[s] + 1) : 0;
                }
            }

            const float adv = dp[s - 1];
            if (adv > bp && adv > kNegInf * 0.5f && (t + 1 - st[s - 1]) <= max_span) {
                bp = adv;
                bs = st[s - 1];
                bbr = is_internal_blank ? 1 : 0;
            }

            if (s > 2 && can_skip[s]) {
                const float sk = dp[s - 2];
                if (sk > bp && sk > kNegInf * 0.5f && (t + 1 - st[s - 2]) <= max_span) {
                    bp = sk;
                    bs = st[s - 2];
                    bbr = 0;
                }
            }

            if (bp > kNegInf * 0.5f) {
                nxt[s] = bp + row[state_tok[s]];
                nxt_st[s] = bs;
                nxt_br[s] = bbr;
            }
        }

        dp.swap(nxt);
        st.swap(nxt_st);
        blank_run.swap(nxt_br);

        const float cs = dp[fs];
        if (cs > kNegInf * 0.5f) {
            const float llr = cs / (float)M;
            if (llr >= min_llr_per_label && (t + 1 - st[fs]) <= max_span)
                frame_hits.push_back({llr, st[fs], t + 1});
        }
    }

    if (frame_hits.empty())
        return;

    // Collapse identical start_frame keeping best llr (tiebreak widest end_frame), then non-overlapping NMS
    std::unordered_map<int32_t, ViterbiSpan> by_start;
    by_start.reserve(frame_hits.size());
    for (const auto& h : frame_hits) {
        auto it = by_start.find(h.start);
        if (it == by_start.end() || h.llr > it->second.llr ||
            (h.llr == it->second.llr && h.end > it->second.end)) {
            by_start[h.start] = h;
        }
    }

    std::vector<ViterbiSpan> ordered;
    ordered.reserve(by_start.size());
    for (const auto& kv : by_start)
        ordered.push_back(kv.second);
    std::sort(ordered.begin(), ordered.end(), [](const ViterbiSpan& a, const ViterbiSpan& b) {
        if (a.llr != b.llr)
            return a.llr > b.llr;
        const int dur_a = a.end - a.start;
        const int dur_b = b.end - b.start;
        if (dur_a != dur_b)
            return dur_a < dur_b;
        return a.start < b.start;
    });

    for (const auto& cand : ordered) {
        bool overlap = false;
        for (const auto& prev : out_spans) {
            if (!(cand.end <= prev.start || cand.start >= prev.end)) {
                overlap = true;
                break;
            }
        }
        if (overlap)
            continue;
        out_spans.push_back(cand);
        if ((int)out_spans.size() >= max_occ)
            break;
    }
}

std::string normalize_lang_tag(const char* language) {
    if (!language || !*language)
        return "auto";
    std::string s;
    for (const char* p = language; *p && *p != '-' && *p != '_'; ++p) {
        char ch = *p;
        if (ch >= 'A' && ch <= 'Z')
            ch = (char)(ch + 32);
        s.push_back(ch);
    }
    return s.empty() ? std::string("auto") : s;
}

} // namespace

std::string casefold_utf8(const std::string& text,
                          const std::unordered_map<uint32_t, std::string>* casefold_table) {
    std::string out;
    out.reserve(text.size());
    size_t i = 0;
    while (i < text.size()) {
        const uint32_t cp = core_unicode::utf8_next(text.data(), text.size(), i);
        if (cp >= 'A' && cp <= 'Z') {
            out.push_back((char)(cp + 32));
        } else if (casefold_table) {
            auto it = casefold_table->find(cp);
            if (it != casefold_table->end())
                out += it->second;
            else
                append_utf8(out, cp);
        } else {
            append_utf8(out, cp);
        }
    }
    return out;
}

std::string ascii_fold_utf8(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    size_t i = 0;
    while (i < text.size()) {
        const uint32_t cp = core_unicode::utf8_next(text.data(), text.size(), i);
        if (is_combining_mark_cp(cp))
            continue;
        if (cp >= 'A' && cp <= 'Z') {
            out.push_back((char)(cp + 32));
        } else if (cp < 0x80) {
            out.push_back((char)cp);
        } else if (const auto* fe = find_latin_fold(cp)) {
            out += fe->ascii_fold;
        } else {
            append_utf8(out, cp);
        }
    }
    return out;
}

bool is_orthographic_or_diacritic_variant(const std::string& canonical, const std::string& surface) {
    const std::string fa = fold_diacritics_and_punct(canonical);
    const std::string fb = fold_diacritics_and_punct(surface);
    return !fa.empty() && fa == fb;
}

bool has_cjk_or_kana_or_hangul(const std::string& text) {
    size_t i = 0;
    while (i < text.size()) {
        const uint32_t cp = core_unicode::utf8_next(text.data(), text.size(), i);
        if ((cp >= 0x3040 && cp <= 0x30FF) || // Hiragana + Katakana
            (cp >= 0x3400 && cp <= 0x4DBF) || // CJK Ext A
            (cp >= 0x4E00 && cp <= 0x9FFF) || // CJK Unified
            (cp >= 0xAC00 && cp <= 0xD7AF) || // Hangul Syllables
            (cp >= 0xF900 && cp <= 0xFAFF)) { // CJK Compat
            return true;
        }
    }
    return false;
}

int content_char_count(const std::string& text) {
    int count = 0;
    size_t i = 0;
    while (i < text.size()) {
        const uint32_t cp = core_unicode::utf8_next(text.data(), text.size(), i);
        const auto cat = core_unicode::category(cp);
        if (cat != core_unicode::CAT_WS && cat != core_unicode::CAT_P && cat != core_unicode::CAT_C)
            ++count;
    }
    return count;
}

bool passes_length_filter(const std::string& surface, const cohere_v2_spotter_params& params) {
    const int count = content_char_count(surface);
    if (has_cjk_or_kana_or_hangul(surface))
        return count >= params.min_term_chars_cjk;
    return count >= params.min_term_chars_latin;
}

CompiledSpotter* compile_from_encoder(
    const cohere_v2_spotter_term* terms,
    int n_terms,
    int blank_id,
    const cohere_v2_spotter_params& params,
    const std::function<std::vector<int32_t>(const std::string&)>& encode_fn,
    const std::unordered_map<uint32_t, std::string>* casefold_table,
    const char* language) {

    auto* sp = new CompiledSpotter();
    sp->params = params;
    sp->blank_id = blank_id;
    sp->language = normalize_lang_tag(language);
    if (casefold_table)
        sp->casefold_table = *casefold_table;
    sp->label_offsets.push_back(0);
    if (!terms || n_terms <= 0)
        return sp;

    sp->all_terms.reserve((size_t)n_terms);
    std::unordered_set<DedupKey, DedupKeyHash> seen_surface_labels;
    seen_surface_labels.reserve((size_t)n_terms);

    for (int i = 0; i < n_terms; ++i) {
        const std::string surf = trim_copy(terms[i].surface);
        if (surf.empty())
            continue;
        std::string canon = trim_copy(terms[i].canonical);
        if (canon.empty())
            canon = surf;

        SpotterTermRecord rec;
        rec.input_index = i;
        rec.canonical = canon;
        rec.canonical_cf = casefold_utf8(canon, casefold_table);
        rec.surface = surf;
        rec.surface_cf = casefold_utf8(surf, casefold_table);
        rec.tier = terms[i].tier;
        rec.weight = terms[i].weight > 0.0f ? terms[i].weight : 1.0f;
        rec.flags = terms[i].flags;

        if ((rec.flags & COHERE_V2_TERM_IS_LOCALIZED) != 0 && !rec.surface.empty()) {
            sp->localized_for_lang.emplace(rec.canonical_cf, rec.surface);
        }

        const int32_t all_idx = (int32_t)sp->all_terms.size();
        sp->all_terms.push_back(std::move(rec));

        const auto& stored = sp->all_terms[(size_t)all_idx];
        if (should_skip_non_ortho_alias(stored, params))
            continue;
        if (!passes_length_filter(stored.surface, params))
            continue;

        auto try_index_surface = [&](const std::string& surf_variant, cohere_v2_itn::VariantKind vkind) {
            std::vector<int32_t> labels = encode_fn(surf_variant);
            labels.erase(std::remove_if(labels.begin(), labels.end(),
                                        [blank_id](int32_t v) { return v < 0 || v == blank_id; }),
                         labels.end());
            if (labels.empty())
                return;
            if (vkind != cohere_v2_itn::VariantKind::Literal && labels.size() > 64)
                return;
            DedupKey dk{stored.canonical_cf, labels};
            if (!seen_surface_labels.insert(std::move(dk)).second)
                return;
            sp->indexed_to_all.push_back(all_idx);
            sp->variant_kinds.push_back(vkind);
            sp->flat_labels.insert(sp->flat_labels.end(), labels.begin(), labels.end());
            sp->label_offsets.push_back((int32_t)sp->flat_labels.size());
        };

        if (params.index_lowercase_variant) {
            const auto variants = cohere_v2_itn::generate_surface_variants(
                stored.surface, stored.surface_cf, sp->language, 6);
            for (const auto& v : variants)
                try_index_surface(v.text, v.kind);
        } else {
            try_index_surface(stored.surface, cohere_v2_itn::VariantKind::Literal);
        }
    }
    return sp;
}

CompiledSpotter* compile_pretokenized(
    const cohere_v2_spotter_term* terms,
    int n_terms,
    const int32_t* flat_labels,
    const int32_t* label_offsets,
    int blank_id,
    const cohere_v2_spotter_params& params) {

    auto* sp = new CompiledSpotter();
    sp->params = params;
    sp->blank_id = blank_id;
    sp->language = "auto";
    sp->label_offsets.push_back(0);
    if (!terms || n_terms <= 0 || !flat_labels || !label_offsets)
        return sp;

    sp->all_terms.reserve((size_t)n_terms);
    std::unordered_set<DedupKey, DedupKeyHash> seen_surface_labels;
    seen_surface_labels.reserve((size_t)n_terms);

    for (int i = 0; i < n_terms; ++i) {
        const std::string surf = trim_copy(terms[i].surface);
        if (surf.empty())
            continue;
        std::string canon = trim_copy(terms[i].canonical);
        if (canon.empty())
            canon = surf;

        SpotterTermRecord rec;
        rec.input_index = i;
        rec.canonical = canon;
        rec.canonical_cf = casefold_utf8(canon, nullptr);
        rec.surface = surf;
        rec.surface_cf = casefold_utf8(surf, nullptr);
        rec.tier = terms[i].tier;
        rec.weight = terms[i].weight > 0.0f ? terms[i].weight : 1.0f;
        rec.flags = terms[i].flags;

        if ((rec.flags & COHERE_V2_TERM_IS_LOCALIZED) != 0 && !rec.surface.empty()) {
            sp->localized_for_lang.emplace(rec.canonical_cf, rec.surface);
        }

        const int32_t all_idx = (int32_t)sp->all_terms.size();
        sp->all_terms.push_back(std::move(rec));

        const auto& stored = sp->all_terms[(size_t)all_idx];
        if (should_skip_non_ortho_alias(stored, params))
            continue;
        if (!passes_length_filter(stored.surface, params))
            continue;

        const int32_t off0 = label_offsets[i];
        const int32_t off1 = label_offsets[i + 1];
        if (off1 <= off0)
            continue;
        std::vector<int32_t> labels;
        labels.reserve((size_t)(off1 - off0));
        for (int32_t j = off0; j < off1; ++j) {
            const int32_t v = flat_labels[j];
            if (v >= 0 && v != blank_id)
                labels.push_back(v);
        }
        if (labels.empty())
            continue;

        DedupKey dk{stored.canonical_cf, labels};
        if (!seen_surface_labels.insert(std::move(dk)).second)
            continue;

        sp->indexed_to_all.push_back(all_idx);
        sp->variant_kinds.push_back(cohere_v2_itn::VariantKind::Literal);
        sp->flat_labels.insert(sp->flat_labels.end(), labels.begin(), labels.end());
        sp->label_offsets.push_back((int32_t)sp->flat_labels.size());
    }
    return sp;
}

std::string build_active_context_prompt(
    const CompiledSpotter& spotter,
    const std::vector<cohere_v2_spotted_term>& spotted,
    const char* prev_context) {

    const auto& cfg = spotter.params;
    std::vector<const SpotterTermRecord*> selected;
    std::unordered_set<PairKey, PairKeyHash> seen_pairs;

    auto add_term = [&](const SpotterTermRecord* rec) {
        PairKey pk{rec->canonical_cf, rec->surface_cf};
        if (seen_pairs.insert(std::move(pk)).second)
            selected.push_back(rec);
    };

    // 1. Keep Tier-1 (ALWAYS_ON) then Tier-2 (CORE) up to max_always_active_core
    if (cfg.keep_core_always_active && cfg.max_always_active_core > 0) {
        for (int tier : {COHERE_V2_TIER_ALWAYS_ON, COHERE_V2_TIER_CORE}) {
            for (const auto& rec : spotter.all_terms) {
                if ((int)selected.size() >= cfg.max_always_active_core)
                    break;
                if (should_skip_non_ortho_alias(rec, cfg))
                    continue;
                if (rec.tier == tier)
                    add_term(&rec);
            }
            if ((int)selected.size() >= cfg.max_always_active_core)
                break;
        }
    }

    // 2. Promote all terms whose canonical or surface matches a spotted hit
    const auto* cf_tbl = spotter.casefold_table.empty() ? nullptr : &spotter.casefold_table;
    auto find_by_input_idx = [&](int32_t input_idx) -> const SpotterTermRecord* {
        auto it = std::lower_bound(
            spotter.all_terms.begin(), spotter.all_terms.end(), input_idx,
            [](const SpotterTermRecord& r, int32_t idx) { return r.input_index < idx; });
        if (it != spotter.all_terms.end() && it->input_index == input_idx)
            return &(*it);
        return nullptr;
    };
    if (!spotted.empty()) {
        std::unordered_map<std::string, int> spotted_rank;
        spotted_rank.reserve(spotted.size() * 2);
        for (size_t idx = 0; idx < spotted.size(); ++idx) {
            std::string ck, sk;
            if (const auto* rec = find_by_input_idx(spotted[idx].term_index)) {
                ck = rec->canonical_cf;
                sk = rec->surface_cf;
            }
            if (ck.empty() && spotted[idx].canonical)
                ck = casefold_utf8(spotted[idx].canonical, cf_tbl);
            if (sk.empty() && spotted[idx].surface)
                sk = casefold_utf8(spotted[idx].surface, cf_tbl);
            if (!ck.empty() && spotted_rank.find(ck) == spotted_rank.end())
                spotted_rank.emplace(ck, (int)idx);
            if (!sk.empty() && spotted_rank.find(sk) == spotted_rank.end())
                spotted_rank.emplace(sk, (int)idx);
        }

        struct PromotedItem {
            const SpotterTermRecord* rec;
            int rank;
            bool is_alias;
            float weight;
            size_t order;
        };
        std::vector<PromotedItem> promoted;
        for (size_t i = 0; i < spotter.all_terms.size(); ++i) {
            const auto& rec = spotter.all_terms[i];
            int best_r = std::numeric_limits<int>::max();
            auto it_c = spotted_rank.find(rec.canonical_cf);
            if (it_c != spotted_rank.end())
                best_r = std::min(best_r, it_c->second);
            auto it_s = spotted_rank.find(rec.surface_cf);
            if (it_s != spotted_rank.end())
                best_r = std::min(best_r, it_s->second);
            if (best_r < std::numeric_limits<int>::max()) {
                promoted.push_back({&rec, best_r, (rec.flags & COHERE_V2_TERM_IS_ALIAS) != 0, rec.weight, i});
            }
        }
        std::stable_sort(promoted.begin(), promoted.end(), [](const PromotedItem& a, const PromotedItem& b) {
            if (a.rank != b.rank)
                return a.rank < b.rank;
            if (a.is_alias != b.is_alias)
                return !a.is_alias && b.is_alias;
            if (a.weight != b.weight)
                return a.weight > b.weight;
            return a.order < b.order;
        });
        for (const auto& p : promoted)
            add_term(p.rec);
    }

    // 3. Format space-separated prompt string (matches engine._format_context_prompt)
    std::vector<std::string> prompt_terms;
    std::unordered_set<std::string> seen_surf;
    const int max_terms = cfg.max_prompt_terms > 0 ? cfg.max_prompt_terms : 60;

    for (const auto* rec : selected) {
        if (rec->flags & COHERE_V2_TERM_IS_ORTHO_VARIANT)
            continue;
        if ((rec->flags & COHERE_V2_TERM_IS_ALIAS) && !cfg.include_aliases_in_prompt)
            continue;
        if ((rec->flags & COHERE_V2_TERM_IS_LOCALIZED) && !cfg.include_localized_in_prompt)
            continue;
        if (rec->surface.empty() || contains_special_delim(rec->surface))
            continue;
        if (seen_surf.insert(rec->surface_cf).second) {
            prompt_terms.push_back(rec->surface);
            if ((int)prompt_terms.size() >= max_terms)
                break;
        }
    }

    // Fallback: if a spotted term only existed as an alias (no separate canonical entry in all_terms),
    // still surface its canonical spelling in the prompt!
    if ((int)prompt_terms.size() < max_terms) {
        for (const auto& sp : spotted) {
            if (!sp.canonical || !*sp.canonical)
                continue;
            const std::string c_str(sp.canonical);
            if (contains_special_delim(c_str))
                continue;
            const std::string c_cf = casefold_utf8(c_str, cf_tbl);
            if (seen_surf.insert(c_cf).second) {
                prompt_terms.push_back(c_str);
                if ((int)prompt_terms.size() >= max_terms)
                    break;
            }
        }
    }

    // Precision safety: never leak prev_context into <|startofcontext|> on zero-hit chunks
    // when core terms are not unconditionally active (prevents conditioning unrelated speech!).
    if (prompt_terms.empty() && spotted.empty() && !cfg.keep_core_always_active)
        return {};

    std::string combined;
    const std::string prev = trim_copy(prev_context);
    if (!prev.empty() && !contains_special_delim(prev))
        combined = prev;

    for (const auto& term : prompt_terms) {
        if (!combined.empty())
            combined.push_back(' ');
        combined += term;
    }
    return combined;
}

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
    float chunk_offset_s) {

    using clk = std::chrono::steady_clock;
    const auto t0 = clk::now();

    auto* res = (cohere_v2_spotter_result*)std::calloc(1, sizeof(cohere_v2_spotter_result));
    const int N_idx = (int)spotter.indexed_to_all.size();
    const auto& cfg = spotter.params;

    if (!ctc_logits || T_enc <= 0 || V_ctc <= 0 || N_idx == 0) {
        const std::string prompt = build_active_context_prompt(spotter, {}, prev_context);
        res->context_prompt = prompt.empty() ? nullptr : dup_str(prompt);
        res->spot_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        return res;
    }

    // --- Stage A: single cache-friendly sweep over [T_enc x V_ctc] ---
    std::vector<float> frame_max((size_t)T_enc);
    std::vector<float> max_tok_score((size_t)V_ctc, -FLT_MAX);

    for (int t = 0; t < T_enc; ++t) {
        const float* row = ctc_logits + (size_t)t * V_ctc;
        float m = -FLT_MAX;
        for (int v = 0; v < V_ctc; ++v) {
            if (row[v] > m)
                m = row[v];
        }
        frame_max[t] = m;

        if (logits_are_log_probs) {
            for (int v = 0; v < V_ctc; ++v) {
                if (row[v] > max_tok_score[v])
                    max_tok_score[v] = row[v];
            }
        } else if (cfg.use_max_shifted_logits) {
            for (int v = 0; v < V_ctc; ++v) {
                const float r = row[v] - m;
                if (r > max_tok_score[v])
                    max_tok_score[v] = r;
            }
        } else {
            double sum_exp = 0.0;
            for (int v = 0; v < V_ctc; ++v)
                sum_exp += (double)std::exp(row[v] - m);
            const float log_z = m + (float)std::log(sum_exp);
            for (int v = 0; v < V_ctc; ++v) {
                const float lp = row[v] - log_z;
                if (lp > max_tok_score[v])
                    max_tok_score[v] = lp;
            }
        }
    }

    struct StageACand {
        float mean_logp;
        int32_t idx;
    };
    std::vector<StageACand> survivors;
    survivors.reserve((size_t)std::min(N_idx, std::max(cfg.stage_a_top_k * 2, 256)));

    for (int i = 0; i < N_idx; ++i) {
        const int32_t o0 = spotter.label_offsets[i];
        const int32_t o1 = spotter.label_offsets[i + 1];
        const int len = o1 - o0;
        if (len <= 0)
            continue;
        float sum = 0.0f;
        for (int32_t j = o0; j < o1; ++j) {
            int32_t tok = spotter.flat_labels[j];
            if (tok < 0)
                tok = 0;
            else if (tok >= V_ctc)
                tok = V_ctc - 1;
            sum += max_tok_score[(size_t)tok];
        }
        const float mean_lp = sum / (float)len;
        if (mean_lp >= cfg.stage_a_min_mean_logp)
            survivors.push_back({mean_lp, i});
    }

    if (survivors.empty()) {
        const std::string prompt = build_active_context_prompt(spotter, {}, prev_context);
        res->context_prompt = prompt.empty() ? nullptr : dup_str(prompt);
        res->spot_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        return res;
    }

    auto cmp_stage_a = [](const StageACand& a, const StageACand& b) {
        if (a.mean_logp != b.mean_logp)
            return a.mean_logp > b.mean_logp;
        return a.idx < b.idx;
    };
    const int canon_budget = std::max(1, cfg.stage_a_top_k);
    const int extra_var_budget = std::max(1, canon_budget / 4);
    std::sort(survivors.begin(), survivors.end(), cmp_stage_a);
    if ((int)survivors.size() > canon_budget) {
        // Canonical-first Stage-A shortlist: rank best variant per canonical first so
        // multi-variant terms never crowd out other dictionary entries, then allocate
        // up to +25% extra Stage-B budget for competitive runner-up variants.
        std::vector<StageACand> selected;
        std::vector<StageACand> runner_ups;
        selected.reserve((size_t)(canon_budget + extra_var_budget));
        runner_ups.reserve((size_t)extra_var_budget);
        std::unordered_set<std::string> seen_canons;
        seen_canons.reserve((size_t)canon_budget * 2);
        for (const auto& sc : survivors) {
            const int32_t aidx = spotter.indexed_to_all[(size_t)sc.idx];
            const std::string& ccf = spotter.all_terms[(size_t)aidx].canonical_cf;
            if (seen_canons.insert(ccf).second) {
                selected.push_back(sc);
                if ((int)selected.size() >= canon_budget)
                    break;
            } else if ((int)runner_ups.size() < extra_var_budget) {
                runner_ups.push_back(sc);
            }
        }
        for (const auto& ru : runner_ups)
            selected.push_back(ru);
        survivors.swap(selected);
    }
    const int k_keep = (int)survivors.size();

    // --- Gather compact relative emission table [T_enc x U] for Stage-A survivor tokens ONLY ---
    const int32_t clamped_blank = std::max(0, std::min(spotter.blank_id, V_ctc - 1));
    std::vector<int32_t> unique_toks;
    unique_toks.reserve((size_t)k_keep * 4 + 1);
    unique_toks.push_back(clamped_blank);
    for (int k = 0; k < k_keep; ++k) {
        const int32_t idx = survivors[k].idx;
        for (int32_t j = spotter.label_offsets[idx]; j < spotter.label_offsets[idx + 1]; ++j) {
            int32_t tok = std::max(0, std::min(spotter.flat_labels[j], V_ctc - 1));
            unique_toks.push_back(tok);
        }
    }
    std::sort(unique_toks.begin(), unique_toks.end());
    unique_toks.erase(std::unique(unique_toks.begin(), unique_toks.end()), unique_toks.end());
    const int U = (int)unique_toks.size();

    std::vector<int32_t> tok_to_col((size_t)V_ctc, -1);
    for (int u = 0; u < U; ++u)
        tok_to_col[(size_t)unique_toks[u]] = u;
    const int32_t remapped_blank = tok_to_col[(size_t)clamped_blank];

    std::vector<float> rel_sub((size_t)T_enc * U);
    for (int t = 0; t < T_enc; ++t) {
        const float* row = ctc_logits + (size_t)t * V_ctc;
        const float fm = frame_max[t];
        float* dst = rel_sub.data() + (size_t)t * U;
        for (int u = 0; u < U; ++u)
            dst[u] = row[unique_toks[u]] - fm;
    }

    const bool use_wb = cfg.use_boundary_head && wb_logits != nullptr && T_mel > 0 && cfg.boundary_weight > 0.0f;
    const int wb_pad = cfg.wb_window_mel_frames > 0 ? cfg.wb_window_mel_frames : 12;
    std::vector<float> wb_start_ls, wb_end_ls;
    if (use_wb) {
        wb_start_ls.resize((size_t)T_mel);
        wb_end_ls.resize((size_t)T_mel);
        for (int t = 0; t < T_mel; ++t) {
            wb_start_ls[t] = fast_logsigmoid(wb_logits[t]);
            wb_end_ls[t] = fast_logsigmoid(wb_logits[(size_t)T_mel + t]);
        }
    }

    // --- Stage B: exact subsequence CTC-WS Viterbi across k_keep survivors ---
    const bool use_dur = (cfg.max_internal_blank_frames > 0) || (cfg.max_span_frames_per_label > 0.0f) ||
                         (cfg.max_occurrences_per_term > 1);
    const int max_occ = std::max(1, cfg.max_occurrences_per_term);

    std::vector<int32_t> remapped_labels;
    std::vector<int32_t> state_tok;
    std::vector<uint8_t> can_skip;
    std::vector<float> dp, nxt;
    std::vector<int32_t> st, nxt_st, blank_run, nxt_br;
    std::vector<ViterbiSpan> spans_buf;

    struct InternalHit {
        int32_t all_idx;
        int32_t abs_sf;
        int32_t abs_ef;
        float start_s;
        float end_s;
        float stage_a_score;
        float llr_per_label;
        float boundary_bonus;
        float combined_score;
    };
    std::unordered_map<std::string, std::vector<InternalHit>> hits_by_canon;
    hits_by_canon.reserve((size_t)std::min(k_keep, 128));

    auto record_span = [&](int32_t idx, float stage_a_sc, float llr, int32_t sf, int32_t ef) {
        if (!std::isfinite(llr) || llr < cfg.min_llr_per_label)
            return;
        float b_bonus = 0.0f;
        if (use_wb) {
            const int sc = sf * kMelSubsampleFactor;
            const int ec = ef * kMelSubsampleFactor;
            const int s_lo = std::max(0, sc - wb_pad);
            const int s_hi = std::min(T_mel, sc + wb_pad + 1);
            const int e_lo = std::max(0, ec - wb_pad);
            const int e_hi = std::min(T_mel, ec + wb_pad + 1);
            float sb = 0.0f;
            if (s_hi > s_lo) {
                sb = wb_start_ls[s_lo];
                for (int j = s_lo + 1; j < s_hi; ++j)
                    if (wb_start_ls[j] > sb)
                        sb = wb_start_ls[j];
            }
            float eb = 0.0f;
            if (e_hi > e_lo) {
                eb = wb_end_ls[e_lo];
                for (int j = e_lo + 1; j < e_hi; ++j)
                    if (wb_end_ls[j] > eb)
                        eb = wb_end_ls[j];
            }
            b_bonus = cfg.boundary_weight * (sb + eb);
        }

        const float combined = llr + b_bonus;
        const int32_t all_idx = spotter.indexed_to_all[(size_t)idx];
        const auto& rec = spotter.all_terms[(size_t)all_idx];
        const int32_t abs_sf = sf + frame_offset;
        const int32_t abs_ef = ef + frame_offset;
        const float start_s = chunk_offset_s == 0.0f
                                  ? std::round((float)abs_sf * kEncoderFrameS * 10000.0f) / 10000.0f
                                  : chunk_offset_s + std::round((float)sf * kEncoderFrameS * 10000.0f) / 10000.0f;
        const float end_s = chunk_offset_s == 0.0f
                                ? std::round((float)abs_ef * kEncoderFrameS * 10000.0f) / 10000.0f
                                : chunk_offset_s + std::round((float)ef * kEncoderFrameS * 10000.0f) / 10000.0f;
        InternalHit cand{all_idx, abs_sf, abs_ef, start_s, end_s, stage_a_sc, llr, b_bonus, combined};
        auto& vec = hits_by_canon[rec.canonical_cf];
        if (max_occ == 1) {
            if (vec.empty() || combined > vec[0].combined_score) {
                vec.assign(1, cand);
            }
            return;
        }
        // Multi-occurrence: merge overlapping spans for the same canonical keeping best combined_score
        for (auto& ex : vec) {
            if (!(cand.abs_ef <= ex.abs_sf || cand.abs_sf >= ex.abs_ef)) {
                if (cand.combined_score > ex.combined_score)
                    ex = cand;
                return;
            }
        }
        vec.push_back(cand);
    };

    for (int k = 0; k < k_keep; ++k) {
        const int32_t idx = survivors[k].idx;
        const int32_t o0 = spotter.label_offsets[idx];
        const int32_t o1 = spotter.label_offsets[idx + 1];
        const int M = o1 - o0;
        remapped_labels.resize((size_t)M);
        for (int j = 0; j < M; ++j) {
            const int32_t tok = std::max(0, std::min(spotter.flat_labels[o0 + j], V_ctc - 1));
            remapped_labels[j] = tok_to_col[(size_t)tok];
        }

        if (use_dur) {
            const int eff_gap =
                (cfg.max_internal_blank_frames > 0 && M >= 10)
                    ? std::min(12, cfg.max_internal_blank_frames + 4)
                    : cfg.max_internal_blank_frames;
            viterbi_duration_aware_candidate(
                rel_sub.data(), T_enc, U,
                remapped_labels.data(), M, remapped_blank,
                eff_gap, cfg.max_span_frames_per_label,
                max_occ, cfg.min_llr_per_label,
                state_tok, can_skip, dp, nxt, st, nxt_st, blank_run, nxt_br, spans_buf);
            for (const auto& spn : spans_buf)
                record_span(idx, survivors[k].mean_logp, spn.llr, spn.start, spn.end);
        } else {
            float llr = kNegInf;
            int32_t sf = 0, ef = 1;
            viterbi_single_candidate(
                rel_sub.data(), T_enc, U,
                remapped_labels.data(), M, remapped_blank,
                state_tok, can_skip, dp, nxt, st, nxt_st,
                llr, sf, ef);
            record_span(idx, survivors[k].mean_logp, llr, sf, ef);
        }
    }

    // Rank canonicals by best occurrence score, keeping top stage_b_top_k canonicals (up to max_occ spans each)
    struct CanonGroup {
        float best_score;
        int32_t best_input_idx;
        std::vector<InternalHit> hits;
    };
    std::vector<CanonGroup> groups;
    groups.reserve(hits_by_canon.size());
    for (auto& kv : hits_by_canon) {
        auto& hv = kv.second;
        std::sort(hv.begin(), hv.end(), [&](const InternalHit& a, const InternalHit& b) {
            if (a.combined_score != b.combined_score)
                return a.combined_score > b.combined_score;
            return a.abs_sf < b.abs_sf;
        });
        if ((int)hv.size() > max_occ)
            hv.resize((size_t)max_occ);
        groups.push_back({hv[0].combined_score, spotter.all_terms[(size_t)hv[0].all_idx].input_index, std::move(hv)});
    }
    std::sort(groups.begin(), groups.end(), [](const CanonGroup& a, const CanonGroup& b) {
        if (a.best_score != b.best_score)
            return a.best_score > b.best_score;
        return a.best_input_idx < b.best_input_idx;
    });
    const int top_b = std::max(1, cfg.stage_b_top_k);
    if ((int)groups.size() > top_b)
        groups.resize((size_t)top_b);

    std::vector<InternalHit> ranked;
    for (auto& gr : groups)
        for (auto& h : gr.hits)
            ranked.push_back(h);

    std::vector<cohere_v2_spotted_term> tmp_spotted;
    tmp_spotted.reserve(ranked.size());
    if (!ranked.empty()) {
        res->n_spotted = (int32_t)ranked.size();
        res->spotted = (cohere_v2_spotted_term*)std::calloc(ranked.size(), sizeof(cohere_v2_spotted_term));
        for (size_t i = 0; i < ranked.size(); ++i) {
            const auto& h = ranked[i];
            const auto& rec = spotter.all_terms[(size_t)h.all_idx];
            auto& dst = res->spotted[i];
            dst.term_index = rec.input_index;
            dst.canonical = dup_str(rec.canonical);
            dst.surface = dup_str(rec.surface);
            dst.tier = rec.tier;
            dst.start_frame = h.abs_sf;
            dst.end_frame = h.abs_ef;
            dst.start_s = h.start_s;
            dst.end_s = h.end_s;
            dst.stage_a_score = h.stage_a_score;
            dst.llr_per_label = h.llr_per_label;
            dst.boundary_bonus = h.boundary_bonus;
            dst.combined_score = h.combined_score;
            tmp_spotted.push_back(dst);
        }
    }

    const std::string prompt = build_active_context_prompt(spotter, tmp_spotted, prev_context);
    res->context_prompt = prompt.empty() ? nullptr : dup_str(prompt);
    res->spot_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    return res;
}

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
    float& out_score) {

    if (!labels || n_labels <= 0) {
        out_score = 0.0f;
        return true;
    }
    if (!ctc_logits || T_enc <= 0 || V_ctc <= 0)
        return false;

    const int s = std::max(0, start_frame);
    const int e = std::min(T_enc, end_frame);
    const int W = e - s;
    int min_frames = n_labels;
    for (int i = 1; i < n_labels; ++i)
        if (labels[i] == labels[i - 1])
            ++min_frames;
    if (W < min_frames)
        return false;

    const int s_len = 2 * n_labels + 1;
    std::vector<int32_t> state_tok((size_t)s_len, std::max(0, std::min(blank_id, V_ctc - 1)));
    std::vector<uint8_t> can_skip((size_t)s_len, 0);
    for (int i = 0; i < n_labels; ++i) {
        state_tok[2 * i + 1] = std::max(0, std::min(labels[i], V_ctc - 1));
        if (i > 0 && labels[i] != labels[i - 1])
            can_skip[2 * i + 1] = 1;
    }

    auto frame_log_z = [&](int frame_idx) -> double {
        if (logits_are_log_probs)
            return 0.0;
        const float* row = ctc_logits + (size_t)frame_idx * V_ctc;
        float m = -FLT_MAX;
        for (int v = 0; v < V_ctc; ++v)
            if (row[v] > m)
                m = row[v];
        double se = 0.0;
        for (int v = 0; v < V_ctc; ++v)
            se += std::exp((double)(row[v] - m));
        return (double)m + std::log(se);
    };

    const double neg_inf = -std::numeric_limits<double>::infinity();
    std::vector<double> alpha((size_t)s_len, neg_inf);
    std::vector<double> nxt((size_t)s_len, neg_inf);

    {
        const double lz0 = frame_log_z(s);
        const float* r0 = ctc_logits + (size_t)s * V_ctc;
        alpha[0] = (double)r0[state_tok[0]] - lz0;
        alpha[1] = (double)r0[state_tok[1]] - lz0;
    }

    for (int t = 1; t < W; ++t) {
        const int fi = s + t;
        const double lz = frame_log_z(fi);
        const float* row = ctc_logits + (size_t)fi * V_ctc;
        nxt[0] = alpha[0] + ((double)row[state_tok[0]] - lz);
        for (int st = 1; st < s_len; ++st) {
            double v = logaddexp_d(alpha[st], alpha[st - 1]);
            if (st >= 2 && can_skip[st])
                v = logaddexp_d(v, alpha[st - 2]);
            nxt[st] = v + ((double)row[state_tok[st]] - lz);
        }
        alpha.swap(nxt);
    }

    const double total = logaddexp_d(alpha[(size_t)(s_len - 1)], alpha[(size_t)(s_len - 2)]);
    if (!std::isfinite(total))
        return false;
    out_score = (float)total;
    return true;
}

bool score_ctc_window_relative_checked(
    const float* ctc_logits,
    int T_enc,
    int V_ctc,
    const int32_t* labels,
    int n_labels,
    int start_frame,
    int end_frame,
    int blank_id,
    float& out_score) {

    if (!labels || n_labels <= 0) {
        out_score = 0.0f;
        return true;
    }
    if (!ctc_logits || T_enc <= 0 || V_ctc <= 0 || blank_id < 0 || blank_id >= V_ctc)
        return false;

    const int s = std::max(0, start_frame);
    const int e = std::min(T_enc, end_frame);
    const int W = e - s;
    int min_frames = n_labels;
    for (int i = 0; i < n_labels; ++i) {
        if (labels[i] < 0 || labels[i] >= V_ctc || labels[i] == blank_id)
            return false;
        if (i > 0 && labels[i] == labels[i - 1])
            ++min_frames;
    }
    if (W < min_frames)
        return false;

    const int s_len = 2 * n_labels + 1;
    std::vector<int32_t> state_tok((size_t)s_len, blank_id);
    std::vector<uint8_t> can_skip((size_t)s_len, 0);
    for (int i = 0; i < n_labels; ++i) {
        state_tok[2 * i + 1] = labels[i];
        if (i > 0 && labels[i] != labels[i - 1])
            can_skip[2 * i + 1] = 1;
    }

    const double neg_inf = -std::numeric_limits<double>::infinity();
    std::vector<double> alpha((size_t)s_len, neg_inf);
    std::vector<double> nxt((size_t)s_len, neg_inf);

    {
        const float* r0 = ctc_logits + (size_t)s * (size_t)V_ctc;
        alpha[0] = (double)r0[state_tok[0]];
        alpha[1] = (double)r0[state_tok[1]];
    }

    for (int t = 1; t < W; ++t) {
        const float* row = ctc_logits + (size_t)(s + t) * (size_t)V_ctc;
        nxt[0] = alpha[0] + (double)row[state_tok[0]];
        for (int st = 1; st < s_len; ++st) {
            double v = logaddexp_d(alpha[st], alpha[st - 1]);
            if (st >= 2 && can_skip[st])
                v = logaddexp_d(v, alpha[st - 2]);
            nxt[st] = v + (double)row[state_tok[st]];
        }
        alpha.swap(nxt);
    }

    const double total = logaddexp_d(alpha[(size_t)(s_len - 1)], alpha[(size_t)(s_len - 2)]);
    if (!std::isfinite(total))
        return false;
    out_score = (float)total;
    return true;
}

float score_ctc_window(
    const float* ctc_logits,
    int T_enc,
    int V_ctc,
    const int32_t* labels,
    int n_labels,
    int start_frame,
    int end_frame,
    int blank_id,
    bool logits_are_log_probs) {

    float val = 0.0f;
    if (!score_ctc_window_checked(ctc_logits, T_enc, V_ctc, labels, n_labels, start_frame, end_frame, blank_id,
                                  logits_are_log_probs, val)) {
        return -50.0f * (float)std::max(0, n_labels);
    }
    return val;
}

cohere_v2_spotter_result* merge_chunk_spot_results(
    const CompiledSpotter& spotter,
    const std::vector<cohere_v2_spotter_result*>& chunk_results,
    const char* prev_context,
    double total_spot_ms) {

    auto* out = (cohere_v2_spotter_result*)std::calloc(1, sizeof(cohere_v2_spotter_result));
    out->spot_ms = total_spot_ms;

    const auto* cf_tbl = spotter.casefold_table.empty() ? nullptr : &spotter.casefold_table;
    std::unordered_map<std::string, cohere_v2_spotted_term> best;
    for (const auto* cr : chunk_results) {
        if (!cr || cr->n_spotted <= 0 || !cr->spotted)
            continue;
        for (int i = 0; i < cr->n_spotted; ++i) {
            const auto& h = cr->spotted[i];
            const std::string key = h.canonical ? casefold_utf8(h.canonical, cf_tbl) : "";
            auto it = best.find(key);
            if (it == best.end() || h.combined_score > it->second.combined_score)
                best[key] = h;
        }
    }

    std::vector<cohere_v2_spotted_term> ranked;
    ranked.reserve(best.size());
    for (const auto& kv : best)
        ranked.push_back(kv.second);
    std::sort(ranked.begin(), ranked.end(), [](const cohere_v2_spotted_term& a, const cohere_v2_spotted_term& b) {
        if (a.combined_score != b.combined_score)
            return a.combined_score > b.combined_score;
        return a.term_index < b.term_index;
    });
    const int cap = std::max(1, spotter.params.stage_b_top_k);
    if ((int)ranked.size() > cap)
        ranked.resize((size_t)cap);

    if (!ranked.empty()) {
        out->n_spotted = (int32_t)ranked.size();
        out->spotted = (cohere_v2_spotted_term*)std::calloc(ranked.size(), sizeof(cohere_v2_spotted_term));
        for (size_t i = 0; i < ranked.size(); ++i) {
            out->spotted[i] = ranked[i];
            out->spotted[i].canonical = ranked[i].canonical ? dup_str(ranked[i].canonical) : nullptr;
            out->spotted[i].surface = ranked[i].surface ? dup_str(ranked[i].surface) : nullptr;
        }
    }

    std::vector<cohere_v2_spotted_term> view(out->spotted, out->spotted + out->n_spotted);
    const std::string prompt = build_active_context_prompt(spotter, view, prev_context);
    out->context_prompt = prompt.empty() ? nullptr : dup_str(prompt);
    return out;
}

void free_result(cohere_v2_spotter_result* r) {
    if (!r)
        return;
    for (int i = 0; i < r->n_spotted; ++i) {
        std::free(r->spotted[i].canonical);
        std::free(r->spotted[i].surface);
    }
    std::free(r->spotted);
    std::free(r->context_prompt);
    std::free(r);
}

} // namespace cohere_v2_spotter_impl
