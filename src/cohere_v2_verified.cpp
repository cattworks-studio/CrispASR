// cohere_v2_verified.cpp — Baseline-preserving verified precision decoder (C++17).
#include "cohere_v2_verified.h"
#include "cohere_v2_itn.h"
#include "cohere_v2_unicode_tables.inc"

#include "core/unicode_categ.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <set>
#include <unordered_map>
#include <unordered_set>

namespace cohere_v2_verified {

namespace {

constexpr float kEncoderFrameS = 0.08f;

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

struct CpSpan {
    uint32_t cp;
    size_t b0;
    size_t b1;
};

std::vector<CpSpan> decode_utf8_spans(const std::string& s) {
    std::vector<CpSpan> out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        const size_t b0 = i;
        const uint32_t cp = core_unicode::utf8_next(s.data(), s.size(), i);
        out.push_back({cp, b0, i});
    }
    return out;
}

std::vector<uint32_t> decode_utf8_cps(const std::string& s) {
    std::vector<uint32_t> out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size())
        out.push_back(core_unicode::utf8_next(s.data(), s.size(), i));
    return out;
}

bool is_ascii_str(const std::string& s) {
    for (unsigned char ch : s)
        if (ch >= 0x80)
            return false;
    return true;
}

bool is_kana_cp(uint32_t cp) {
    return (cp >= 0x3040 && cp <= 0x309F) || (cp >= 0x30A0 && cp <= 0x30FF) || (cp >= 0xFF66 && cp <= 0xFF9F);
}

bool is_han_cp(uint32_t cp) {
    return (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF) || (cp >= 0xF900 && cp <= 0xFAFF);
}

bool is_hangul_cp(uint32_t cp) {
    return (cp >= 0xAC00 && cp <= 0xD7AF) || (cp >= 0x1100 && cp <= 0x11FF) || (cp >= 0x3130 && cp <= 0x318F);
}

bool is_latin_cp(uint32_t cp) {
    return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z') ||
           (cp >= 0x00C0 && cp <= 0x024F) || (cp >= 0x1E00 && cp <= 0x1EFF);
}

bool is_cjk_or_kana_cp(uint32_t cp) {
    return is_kana_cp(cp) || is_han_cp(cp);
}

bool is_cjk_or_kana_string(const std::string& s) {
    int cjk = 0, total = 0;
    size_t i = 0;
    while (i < s.size()) {
        const uint32_t cp = core_unicode::utf8_next(s.data(), s.size(), i);
        if (cp == ' ' || (cp >= 0x09 && cp <= 0x0D) || core_unicode::category(cp) == core_unicode::CAT_WS)
            continue;
        ++total;
        if (is_cjk_or_kana_cp(cp))
            ++cjk;
    }
    return cjk > 0 && cjk * 2 >= total;
}

bool has_kana(const std::string& s) {
    size_t i = 0;
    while (i < s.size())
        if (is_kana_cp(core_unicode::utf8_next(s.data(), s.size(), i)))
            return true;
    return false;
}

bool has_han(const std::string& s) {
    size_t i = 0;
    while (i < s.size())
        if (is_han_cp(core_unicode::utf8_next(s.data(), s.size(), i)))
            return true;
    return false;
}

bool has_hangul(const std::string& s) {
    size_t i = 0;
    while (i < s.size())
        if (is_hangul_cp(core_unicode::utf8_next(s.data(), s.size(), i)))
            return true;
    return false;
}

bool has_latin(const std::string& s) {
    size_t i = 0;
    while (i < s.size())
        if (is_latin_cp(core_unicode::utf8_next(s.data(), s.size(), i)))
            return true;
    return false;
}

bool is_no_space_lang(const std::string& lang, const std::string& text) {
    if (lang == "ja" || lang == "zh")
        return true;
    if (!lang.empty() && lang != "auto")
        return false;
    return is_cjk_or_kana_string(text);
}

bool has_vietnamese_markers(const std::string& s) {
    size_t i = 0;
    while (i < s.size()) {
        const uint32_t cp = core_unicode::utf8_next(s.data(), s.size(), i);
        if ((cp >= 0x1EA0 && cp <= 0x1EF9) || cp == 0x01A1 || cp == 0x01A0 ||
            cp == 0x01B0 || cp == 0x01AF || cp == 0x0111 || cp == 0x0110) {
            return true;
        }
    }
    return false;
}

const cohere_v2_unicode_tables::LatinFoldEntry* find_latin_fold(uint32_t cp) {
    const auto* beg = cohere_v2_unicode_tables::kLatinFoldTable;
    const auto* end = beg + cohere_v2_unicode_tables::kLatinFoldCount;
    const auto* it = std::lower_bound(
        beg, end, cp, [](const cohere_v2_unicode_tables::LatinFoldEntry& e, uint32_t v) { return e.cp < v; });
    return (it != end && it->cp == cp) ? it : nullptr;
}

const char* find_ja_kanji_readings(uint32_t cp) {
    const auto* beg = cohere_v2_unicode_tables::kJaKanjiTable;
    const auto* end = beg + cohere_v2_unicode_tables::kJaKanjiCount;
    const auto* it = std::lower_bound(
        beg, end, cp, [](const cohere_v2_unicode_tables::JaKanjiEntry& e, uint32_t v) { return e.cp < v; });
    return (it != end && it->cp == cp) ? it->readings : nullptr;
}

std::string normalize_lang(const std::string& lang) {
    std::string out;
    for (char ch : lang) {
        if (ch == '-' || ch == '_')
            break;
        if (ch >= 'A' && ch <= 'Z')
            ch = (char)(ch + 32);
        out.push_back(ch);
    }
    return out;
}

std::string collapse_spaces(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    bool in_ws = true;
    size_t i = 0;
    while (i < s.size()) {
        const size_t b0 = i;
        const uint32_t cp = core_unicode::utf8_next(s.data(), s.size(), i);
        const bool ws = (cp == ' ' || (cp >= 0x09 && cp <= 0x0D) ||
                         core_unicode::category(cp) == core_unicode::CAT_WS);
        if (ws) {
            if (!in_ws) {
                out.push_back(' ');
                in_ws = true;
            }
        } else {
            out.append(s, b0, i - b0);
            in_ws = false;
        }
    }
    if (!out.empty() && out.back() == ' ')
        out.pop_back();
    return out;
}

// ---------------------------------------------------------------------------
// Section 1: Multilingual Phonetic Similarity (100% parity with phonetics.py)
// ---------------------------------------------------------------------------

template <typename Seq>
float levenshtein_ratio_seq(const Seq& a, const Seq& b) {
    const size_t la = a.size();
    const size_t lb = b.size();
    if (la == 0 && lb == 0)
        return 1.0f;
    if (la == 0 || lb == 0)
        return 0.0f;
    if (la == lb && std::equal(a.begin(), a.end(), b.begin()))
        return 1.0f;
    std::vector<int> prev(lb + 1), curr(lb + 1);
    for (size_t j = 0; j <= lb; ++j)
        prev[j] = (int)j;
    for (size_t i = 1; i <= la; ++i) {
        curr[0] = (int)i;
        for (size_t j = 1; j <= lb; ++j) {
            const int ins = curr[j - 1] + 1;
            const int del = prev[j] + 1;
            const int sub = prev[j - 1] + (a[i - 1] == b[j - 1] ? 0 : 1);
            curr[j] = std::min({ins, del, sub});
        }
        prev.swap(curr);
    }
    return std::max(0.0f, 1.0f - (float)prev[lb] / (float)std::max(la, lb));
}

float levenshtein_ratio_utf8(const std::string& a, const std::string& b) {
    if (a == b)
        return 1.0f;
    if (is_ascii_str(a) && is_ascii_str(b))
        return levenshtein_ratio_seq(a, b);
    return levenshtein_ratio_seq(decode_utf8_cps(a), decode_utf8_cps(b));
}

std::string phonetic_word_latin(const std::string& word, bool hard_gy = false) {
    if (word.empty())
        return {};
    bool all_digits = true;
    for (char ch : word)
        if (ch < '0' || ch > '9') {
            all_digits = false;
            break;
        }
    if (all_digits)
        return word;

    std::string w = word;
    auto sw = [&](const char* p) {
        const size_t l = std::strlen(p);
        return w.size() >= l && w.compare(0, l, p) == 0;
    };
    if (sw("kn") || sw("gn") || sw("pn") || sw("wr") || sw("ps") || sw("pt"))
        w.erase(0, 1);
    else if (sw("wh"))
        w = "w" + w.substr(2);
    else if (sw("x"))
        w = "s" + w.substr(1);
    else if (sw("ae"))
        w = "e" + w.substr(2);

    std::string raw;
    raw.reserve(w.size());
    const size_t n = w.size();
    auto at_sw = [&](size_t i, const char* p) {
        const size_t l = std::strlen(p);
        return i + l <= n && w.compare(i, l, p) == 0;
    };
    auto is_vowel = [](char c) { return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u' || c == 'y'; };

    for (size_t i = 0; i < n;) {
        const char ch = w[i];
        const char nxt = (i + 1 < n) ? w[i + 1] : '\0';
        const char nxt2 = (i + 2 < n) ? w[i + 2] : '\0';
        const char prev = (i > 0) ? w[i - 1] : '\0';

        if (at_sw(i, "sch")) {
            raw.push_back('S');
            i += 3;
        } else if (at_sw(i, "tch")) {
            raw.push_back('C');
            i += 3;
        } else if (at_sw(i, "dge") || at_sw(i, "dgi") || at_sw(i, "dgy")) {
            raw.push_back('j');
            i += 2;
        } else if (at_sw(i, "ph")) {
            raw.push_back('f');
            i += 2;
        } else if (at_sw(i, "sh")) {
            raw.push_back('S');
            i += 2;
        } else if (at_sw(i, "ch")) {
            raw.push_back('C');
            i += 2;
        } else if (at_sw(i, "zh")) {
            raw.push_back('j');
            i += 2;
        } else if (at_sw(i, "ck")) {
            raw.push_back('k');
            i += 2;
        } else if (at_sw(i, "gh")) {
            if (i == 0 || !prev || !is_vowel(prev))
                raw.push_back('g');
            i += 2;
        } else if (at_sw(i, "kh") || at_sw(i, "rh") || at_sw(i, "dh") || at_sw(i, "bh")) {
            raw.push_back(ch);
            i += 2;
        } else if (at_sw(i, "qu")) {
            raw += "kw";
            i += 2;
        } else if (ch == 'q') {
            raw.push_back('k');
            ++i;
        } else if (ch == 'x') {
            raw += "ks";
            ++i;
        } else if (ch == 'c') {
            raw.push_back((nxt == 'e' || nxt == 'i' || nxt == 'y') ? 's' : 'k');
            ++i;
        } else if (ch == 'w' && prev == 'o' && i == n - 1) {
            ++i;
        } else if (ch == 'h' && prev && is_vowel(prev) && (i == n - 1 || (nxt && !is_vowel(nxt)))) {
            ++i;
        } else if (ch == 'o' && nxt == 'o') {
            raw.push_back('u');
            i += 2;
        } else if (ch == 'e' || ch == 'i' || ch == 'y') {
            raw.push_back('i');
            ++i;
        } else if (ch == 'g' && (nxt == 'e' || nxt == 'i' || (!hard_gy && nxt == 'y')) && nxt2 != '\0') {
            raw.push_back('j');
            ++i;
        } else {
            raw.push_back(ch);
            ++i;
        }
    }

    std::string collapsed;
    collapsed.reserve(raw.size());
    for (char c : raw) {
        if (collapsed.empty() || collapsed.back() != c)
            collapsed.push_back(c);
    }
    for (char& c : collapsed)
        if (c >= 'A' && c <= 'Z')
            c = (char)(c + 32);
    return collapsed;
}

std::string strip_apos_ascii_fold(const std::string& text) {
    const std::string folded = cohere_v2_spotter_impl::ascii_fold_utf8(text);
    std::string out;
    out.reserve(folded.size());
    size_t i = 0;
    while (i < folded.size()) {
        const size_t b0 = i;
        const uint32_t cp = core_unicode::utf8_next(folded.data(), folded.size(), i);
        if (cp == '\'' || cp == 0x2019 || cp == '`')
            continue;
        out.append(folded, b0, i - b0);
    }
    return out;
}

std::string latin_phonetic_key(const std::string& text, bool hard_gy = false) {
    const std::string folded = strip_apos_ascii_fold(text);
    std::string joined;
    std::string cur;
    auto flush = [&]() {
        if (!cur.empty()) {
            joined += phonetic_word_latin(cur, hard_gy);
            cur.clear();
        }
    };
    for (char c : folded) {
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9'))
            cur.push_back(c);
        else
            flush();
    }
    flush();
    std::string dedup;
    dedup.reserve(joined.size());
    for (char c : joined)
        if (dedup.empty() || dedup.back() != c || (c >= '0' && c <= '9'))
            dedup.push_back(c);
    return dedup;
}

bool is_soft_phoneme_pair(char a, char b) {
    if (a > b)
        std::swap(a, b);
    return (a == 'a' && b == 'o') || (a == 'j' && b == 'z') || (a == 's' && b == 'z') ||
           (a == 'f' && b == 'v') || (a == 'd' && b == 't') || (a == 'b' && b == 'p') ||
           (a == 'g' && b == 'k');
}

float phonetic_key_ratio(const std::string& a, const std::string& b) {
    if (a == b)
        return 1.0f;
    const size_t la = a.size(), lb = b.size();
    if (la == 0 || lb == 0)
        return 0.0f;
    std::vector<float> prev(lb + 1), curr(lb + 1);
    for (size_t j = 0; j <= lb; ++j)
        prev[j] = (float)j;
    for (size_t i = 1; i <= la; ++i) {
        curr[0] = (float)i;
        for (size_t j = 1; j <= lb; ++j) {
            const float sc = (a[i - 1] == b[j - 1]) ? 0.0f : (is_soft_phoneme_pair(a[i - 1], b[j - 1]) ? 0.45f : 1.0f);
            curr[j] = std::min({curr[j - 1] + 1.0f, prev[j] + 1.0f, prev[j - 1] + sc});
        }
        prev.swap(curr);
    }
    return std::max(0.0f, 1.0f - prev[lb] / (float)std::max(la, lb));
}

float latin_similarity_pair(const std::string& a, const std::string& b) {
    auto compact_alnum = [](const std::string& s) {
        const std::string f = strip_apos_ascii_fold(s);
        std::string r;
        r.reserve(f.size());
        for (char c : f)
            if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9'))
                r.push_back(c);
        return r;
    };
    const std::string ca = compact_alnum(a);
    const std::string cb = compact_alnum(b);
    if (ca.empty() || cb.empty())
        return levenshtein_ratio_utf8(cohere_v2_spotter_impl::casefold_utf8(a), cohere_v2_spotter_impl::casefold_utf8(b));
    if (ca == cb)
        return 1.0f;
    const float ortho = levenshtein_ratio_seq(ca, cb);
    const std::string ka = latin_phonetic_key(a, false);
    const std::string kb = latin_phonetic_key(b, false);
    float phon = phonetic_key_ratio(ka, kb);
    if (ca.find("gy") != std::string::npos || cb.find("gy") != std::string::npos) {
        const std::string ka2 = latin_phonetic_key(a, true);
        const std::string kb2 = latin_phonetic_key(b, true);
        phon = std::max(phon, phonetic_key_ratio(ka2, kb2) - 0.02f);
    }
    if (ka == kb)
        return 0.85f + 0.15f * ortho;
    return 0.72f * phon + 0.28f * ortho;
}

bool strip_trailing_possessive_s(const std::string& s, std::string& out_stem, std::string& out_suf) {
    if (s.size() >= 2 && (s.compare(s.size() - 2, 2, "'s") == 0 || s.compare(s.size() - 2, 2, "'S") == 0)) {
        out_stem = s.substr(0, s.size() - 2);
        out_suf = s.substr(s.size() - 2);
        return true;
    }
    // UTF-8 right single quote U+2019 = \xE2\x80\x99
    if (s.size() >= 4 && s.compare(s.size() - 4, 3, "\xE2\x80\x99") == 0 &&
        (s.back() == 's' || s.back() == 'S')) {
        out_stem = s.substr(0, s.size() - 4);
        out_suf = s.substr(s.size() - 4);
        return true;
    }
    return false;
}

float latin_similarity(const std::string& a, const std::string& b) {
    float best = latin_similarity_pair(a, b);
    std::string at, asuf, bt, bsuf;
    const bool ha = strip_trailing_possessive_s(a, at, asuf);
    const bool hb = strip_trailing_possessive_s(b, bt, bsuf);
    if (!ha)
        at = a;
    if (!hb)
        bt = b;
    if ((ha != hb) && !at.empty() && !bt.empty())
        best = std::max(best, std::max(0.0f, latin_similarity_pair(at, bt) - 0.02f));
    return std::max(0.0f, std::min(1.0f, best));
}

// --- Vietnamese phonetics ---
std::pair<std::string, int> vi_base_and_tone(const std::string& syl) {
    std::string base;
    int tone = 0;
    size_t i = 0;
    while (i < syl.size()) {
        const uint32_t cp = core_unicode::utf8_next(syl.data(), syl.size(), i);
        if (cp >= 'A' && cp <= 'Z') {
            base.push_back((char)(cp + 32));
        } else if (cp < 0x80) {
            base.push_back((char)cp);
        } else if (cp == 0x0300) {
            tone = 1;
        } else if (cp == 0x0301) {
            tone = 2;
        } else if (cp == 0x0309) {
            tone = 3;
        } else if (cp == 0x0303) {
            tone = 4;
        } else if (cp == 0x0323) {
            tone = 5;
        } else if (const auto* fe = find_latin_fold(cp)) {
            base += fe->vi_base;
            if (fe->vi_tone != 0)
                tone = (int)fe->vi_tone;
        } else {
            append_utf8(base, cp);
        }
    }
    return {base, tone};
}

std::string vi_syllable_phonetic_key(const std::string& syl) {
    std::string clean;
    size_t i = 0;
    while (i < syl.size()) {
        const uint32_t cp = core_unicode::utf8_next(syl.data(), syl.size(), i);
        if (cp == 0x0111 || cp == 0x0110) { // đ/Đ
            clean.push_back('\x01');
        } else if (cp >= 'A' && cp <= 'Z') {
            clean.push_back((char)(cp + 32));
        } else if ((cp >= 'a' && cp <= 'z') || (cp >= '0' && cp <= '9')) {
            clean.push_back((char)cp);
        } else if (const auto* fe = find_latin_fold(cp)) {
            for (const char* p = fe->ascii_fold; *p; ++p)
                if ((*p >= 'a' && *p <= 'z') || (*p >= '0' && *p <= '9'))
                    clean.push_back(*p);
        }
    }
    if (clean.empty())
        return {};
    auto sw = [&](const char* p) {
        const size_t l = std::strlen(p);
        return clean.size() >= l && clean.compare(0, l, p) == 0;
    };
    std::string onset, rest;
    if (clean[0] == '\x01') {
        onset = "d";
        rest = clean.substr(1);
    } else if (sw("ngh")) {
        onset = "ng";
        rest = clean.substr(3);
    } else if (sw("ng")) {
        onset = "ng";
        rest = clean.substr(2);
    } else if (sw("nh")) {
        onset = "nh";
        rest = clean.substr(2);
    } else if (sw("gh")) {
        onset = "g";
        rest = clean.substr(2);
    } else if (sw("gi")) {
        const std::string ra = clean.substr(2);
        onset = "z";
        rest = ra.empty() ? "i" : ra;
    } else if (sw("tr") || sw("ch")) {
        onset = "c";
        rest = clean.substr(2);
    } else if (sw("ph")) {
        onset = "f";
        rest = clean.substr(2);
    } else if (sw("th")) {
        onset = "th";
        rest = clean.substr(2);
    } else if (sw("kh")) {
        onset = "kh";
        rest = clean.substr(2);
    } else if (sw("qu")) {
        onset = "kw";
        rest = clean.substr(2);
    } else if (clean[0] == 'd' || clean[0] == 'r') {
        onset = "z";
        rest = clean.substr(1);
    } else if (clean[0] == 's' || clean[0] == 'x') {
        onset = "s";
        rest = clean.substr(1);
    } else if (clean[0] == 'c' || clean[0] == 'k' || clean[0] == 'q') {
        onset = "k";
        rest = clean.substr(1);
    } else if (clean[0] != 'a' && clean[0] != 'e' && clean[0] != 'i' && clean[0] != 'o' &&
               clean[0] != 'u' && clean[0] != 'y') {
        onset.assign(1, clean[0]);
        rest = clean.substr(1);
    } else {
        rest = clean;
    }
    for (char& c : rest)
        if (c == 'y')
            c = 'i';
    auto ew = [&](const char* p) {
        const size_t l = std::strlen(p);
        return rest.size() >= l && rest.compare(rest.size() - l, l, p) == 0;
    };
    if (rest.size() > 2 && (ew("ng") || ew("nh")))
        rest = rest.substr(0, rest.size() - 2) + "n";
    else if (rest.size() > 2 && ew("ch"))
        rest = rest.substr(0, rest.size() - 2) + "t";
    else if (rest.size() > 1 && rest.back() == 'c')
        rest.back() = 't';
    return onset + rest;
}

std::vector<std::string> split_vi_tokens(const std::string& s) {
    std::vector<std::string> out;
    std::string cur;
    size_t i = 0;
    while (i < s.size()) {
        const size_t b0 = i;
        const uint32_t cp = core_unicode::utf8_next(s.data(), s.size(), i);
        const bool sep = (cp == ' ' || (cp >= 0x09 && cp <= 0x0D) || cp == '-' || cp == '_' ||
                          cp == '.' || cp == ',' || cp == '!' || cp == '?' || cp == ';' || cp == ':' ||
                          cp == '\'' || cp == 0x2019 || cp == '"' || cp == '(' || cp == ')' ||
                          core_unicode::category(cp) == core_unicode::CAT_WS);
        if (sep) {
            if (!cur.empty()) {
                out.push_back(std::move(cur));
                cur.clear();
            }
        } else {
            cur.append(s, b0, i - b0);
        }
    }
    if (!cur.empty())
        out.push_back(std::move(cur));
    return out;
}

float vietnamese_similarity(const std::string& a, const std::string& b) {
    auto ta = split_vi_tokens(a);
    auto tb = split_vi_tokens(b);
    if (ta.empty() || tb.empty())
        return 0.0f;
    std::string ka_join, kb_join;
    for (const auto& t : ta)
        ka_join += vi_syllable_phonetic_key(t);
    for (const auto& t : tb)
        kb_join += vi_syllable_phonetic_key(t);
    const float key_ratio = levenshtein_ratio_seq(ka_join, kb_join);
    const float strip_ratio = levenshtein_ratio_utf8(
        cohere_v2_spotter_impl::ascii_fold_utf8(a), cohere_v2_spotter_impl::ascii_fold_utf8(b));

    if (ta.size() == tb.size()) {
        float sum = 0.0f;
        for (size_t i = 0; i < ta.size(); ++i) {
            auto [ba, tone_a] = vi_base_and_tone(ta[i]);
            auto [bb, tone_b] = vi_base_and_tone(tb[i]);
            const float pen = (tone_a == tone_b) ? 0.0f
                              : ((tone_a == 3 && tone_b == 4) || (tone_a == 4 && tone_b == 3)) ? 0.04f
                                                                                                : 0.10f;
            if (ba == bb) {
                sum += std::max(0.0f, 1.0f - pen);
                continue;
            }
            const std::string ka = vi_syllable_phonetic_key(ta[i]);
            const std::string kb = vi_syllable_phonetic_key(tb[i]);
            if (!ka.empty() && ka == kb) {
                sum += std::max(0.0f, 0.94f - pen);
                continue;
            }
            if (ka.size() > 1 && kb.size() > 1 &&
                ((ka[0] == 'v' && kb[0] == 'z') || (ka[0] == 'z' && kb[0] == 'v')) &&
                ka.substr(1) == kb.substr(1)) {
                sum += std::max(0.0f, 0.88f - pen);
                continue;
            }
            const float rk = levenshtein_ratio_seq(ka, kb);
            const float rb = levenshtein_ratio_utf8(ba, bb);
            sum += std::max(0.0f, (0.65f * rk + 0.35f * rb) - pen * 0.5f);
        }
        return std::max(0.0f, std::min(1.0f, sum / (float)ta.size()));
    }
    return std::max(0.0f, std::min(1.0f, 0.65f * key_ratio + 0.35f * strip_ratio));
}

// --- Korean Hangul Jamo decomposition & romanization ---
std::vector<uint32_t> hangul_to_jamo(const std::string& s, bool fold_lenition) {
    static constexpr int kLFold[19] = {0, 0, 2, 3, 3, 5, 6, 7, 7, 9, 9, 11, 12, 12, 12, 0, 3, 7, 18};
    static constexpr int kVFold[21] = {0, 5, 2, 7, 4, 5, 6, 7, 8, 9, 15, 15, 12, 13, 14, 15, 16, 17, 18, 19, 20};
    static constexpr int kTFold[28] = {0, 1, 1, 1, 4, 4, 4, 7, 8, 8, 8, 8, 8, 8, 8, 8, 16, 17, 17, 7, 7, 21, 7, 7, 1, 7, 17, 7};
    std::vector<uint32_t> out;
    size_t i = 0;
    while (i < s.size()) {
        const uint32_t cp = core_unicode::utf8_next(s.data(), s.size(), i);
        if (cp >= 0xAC00 && cp <= 0xD7A3) {
            const uint32_t idx = cp - 0xAC00;
            int l = (int)(idx / 588);
            int v = (int)((idx % 588) / 28);
            int t = (int)(idx % 28);
            if (fold_lenition) {
                l = kLFold[l];
                v = kVFold[v];
                t = kTFold[t];
            }
            out.push_back(0x1100u + (uint32_t)l);
            out.push_back(0x1161u + (uint32_t)v);
            if (t > 0)
                out.push_back(0x11A7u + (uint32_t)t);
        } else if (cp >= 'A' && cp <= 'Z') {
            out.push_back(cp + 32);
        } else if (cp != ' ') {
            out.push_back(cp);
        }
    }
    return out;
}

std::string hangul_to_romaji(const std::string& s) {
    static const char* const kL[19] = {"g","kk","n","d","tt","r","m","b","pp","s","ss","","j","jj","ch","k","t","p","h"};
    static const char* const kV[21] = {"a","ae","ya","yae","eo","e","yeo","ye","o","wa","wae","oe","yo","u","wo","we","wi","yu","eu","ui","i"};
    static const char* const kT[28] = {"","k","k","k","n","n","n","t","l","l","l","l","l","l","l","l","m","p","p","t","t","ng","t","t","k","t","p","t"};
    std::string out;
    size_t i = 0;
    while (i < s.size()) {
        const uint32_t cp = core_unicode::utf8_next(s.data(), s.size(), i);
        if (cp >= 0xAC00 && cp <= 0xD7A3) {
            const uint32_t idx = cp - 0xAC00;
            out += kL[idx / 588];
            out += kV[(idx % 588) / 28];
            out += kT[idx % 28];
        } else if (cp >= 'A' && cp <= 'Z') {
            out.push_back((char)(cp + 32));
        } else if ((cp >= 'a' && cp <= 'z') || (cp >= '0' && cp <= '9')) {
            out.push_back((char)cp);
        }
    }
    return out;
}

// --- Chinese Mandarin Pinyin ---
std::string chinese_to_pinyin(const std::string& s, bool with_tones) {
    std::string out;
    size_t i = 0;
    while (i < s.size()) {
        const uint32_t cp = core_unicode::utf8_next(s.data(), s.size(), i);
        if (cp >= cohere_v2_unicode_tables::kZhPinyinStart && cp < cohere_v2_unicode_tables::kZhPinyinEnd) {
            const uint16_t packed = cohere_v2_unicode_tables::kZhPinyinPacked[cp - cohere_v2_unicode_tables::kZhPinyinStart];
            const int sid = (int)(packed >> 3);
            const int tone = (int)(packed & 0x7);
            if (sid > 0 && sid < cohere_v2_unicode_tables::kZhPinyinSylCount) {
                out += cohere_v2_unicode_tables::kZhPinyinSyls[sid];
                if (with_tones && tone > 0)
                    out.push_back((char)('0' + tone));
                continue;
            }
        }
        if (cp >= 'A' && cp <= 'Z')
            out.push_back((char)(cp + 32));
        else if ((cp >= 'a' && cp <= 'z') || (cp >= '0' && cp <= '9'))
            out.push_back((char)cp);
    }
    return out;
}

// --- Japanese Katakana->Hiragana, Romaji, and Kanji Multi-Reading Matcher ---
std::vector<uint32_t> to_hiragana_cps(const std::string& s, bool drop_prolonged = true) {
    std::vector<uint32_t> out;
    size_t i = 0;
    while (i < s.size()) {
        uint32_t cp = core_unicode::utf8_next(s.data(), s.size(), i);
        if (cp >= 0x30A1 && cp <= 0x30F6)
            cp -= 0x60; // Katakana -> Hiragana
        if (drop_prolonged && (cp == 0x30FC || cp == 0x30FB || cp == 0xFF65))
            continue;
        out.push_back(cp);
    }
    return out;
}

std::string hira_to_romaji(const std::vector<uint32_t>& cps) {
    static const std::unordered_map<uint32_t, const char*> kMono = {
        {0x3041,"a"},{0x3042,"a"},{0x3043,"i"},{0x3044,"i"},{0x3045,"u"},{0x3046,"u"},{0x3047,"e"},{0x3048,"e"},{0x3049,"o"},{0x304A,"o"},
        {0x304B,"ka"},{0x304C,"ga"},{0x304D,"ki"},{0x304E,"gi"},{0x304F,"ku"},{0x3050,"gu"},{0x3051,"ke"},{0x3052,"ge"},{0x3053,"ko"},{0x3054,"go"},
        {0x3055,"sa"},{0x3056,"za"},{0x3057,"shi"},{0x3058,"ji"},{0x3059,"su"},{0x305A,"zu"},{0x305B,"se"},{0x305C,"ze"},{0x305D,"so"},{0x305E,"zo"},
        {0x305F,"ta"},{0x3060,"da"},{0x3061,"chi"},{0x3062,"ji"},{0x3064,"tsu"},{0x3065,"zu"},{0x3066,"te"},{0x3067,"de"},{0x3068,"to"},{0x3069,"do"},
        {0x306A,"na"},{0x306B,"ni"},{0x306C,"nu"},{0x306D,"ne"},{0x306E,"no"},
        {0x306F,"ha"},{0x3070,"ba"},{0x3071,"pa"},{0x3072,"hi"},{0x3073,"bi"},{0x3074,"pi"},{0x3075,"fu"},{0x3076,"bu"},{0x3077,"pu"},{0x3078,"he"},{0x3079,"be"},{0x307A,"pe"},{0x307B,"ho"},{0x307C,"bo"},{0x307D,"po"},
        {0x307E,"ma"},{0x307F,"mi"},{0x3080,"mu"},{0x3081,"me"},{0x3082,"mo"},
        {0x3083,"ya"},{0x3084,"ya"},{0x3085,"yu"},{0x3086,"yu"},{0x3087,"yo"},{0x3088,"yo"},
        {0x3089,"ra"},{0x308A,"ri"},{0x308B,"ru"},{0x308C,"re"},{0x308D,"ro"},
        {0x308E,"wa"},{0x308F,"wa"},{0x3092,"o"},{0x3093,"n"},{0x3094,"vu"},
    };
    std::string out;
    for (size_t i = 0; i < cps.size(); ++i) {
        const uint32_t c = cps[i];
        const uint32_t nx = (i + 1 < cps.size()) ? cps[i + 1] : 0;
        if (c == 0x3063 && nx != 0) { // small tsu gemination
            auto it = kMono.find(nx);
            if (it != kMono.end() && it->second[0] != '\0')
                out.push_back(it->second[0]);
            continue;
        }
        // Handle yoon (digraphs with small ya/yu/yo/a/i/e/o)
        if (nx == 0x3083 || nx == 0x3085 || nx == 0x3087) {
            const char* v = (nx == 0x3083) ? "a" : (nx == 0x3085 ? "u" : "o");
            const char* cons = nullptr;
            switch (c) {
            case 0x304D: cons = "ky"; break;
            case 0x304E: cons = "gy"; break;
            case 0x3057: cons = "sh"; break;
            case 0x3058: cons = "j"; break;
            case 0x3061: cons = "ch"; break;
            case 0x306B: cons = "ny"; break;
            case 0x3072: cons = "hy"; break;
            case 0x3073: cons = "by"; break;
            case 0x3074: cons = "py"; break;
            case 0x307F: cons = "my"; break;
            case 0x308A: cons = "ry"; break;
            default: break;
            }
            if (cons) {
                out += cons;
                out += v;
                ++i;
                continue;
            }
        }
        if (c == 0x3075 && (nx == 0x3041 || nx == 0x3043 || nx == 0x3047 || nx == 0x3049)) {
            out += "f";
            out.push_back(nx == 0x3041 ? 'a' : (nx == 0x3043 ? 'i' : (nx == 0x3047 ? 'e' : 'o')));
            ++i;
            continue;
        }
        auto it = kMono.find(c);
        if (it != kMono.end()) {
            out += it->second;
        } else if (c >= 'A' && c <= 'Z') {
            out.push_back((char)(c + 32));
        } else if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
            out.push_back((char)c);
        }
    }
    return out;
}

// Common Japanese 2-kanji jukujikun / irregular compound readings (zero-dependency supplement to per-kanji table).
const char* find_ja_compound2_readings(uint32_t c0, uint32_t c1) {
    struct Entry { uint32_t a, b; const char* readings; };
    static const Entry kComp2[] = {
        {0x5439, 0x96EA, "\xe3\x81\xb5\xe3\x81\xb6\xe3\x81\x8d"},                                         // 吹雪 -> ふぶき
        {0x6642, 0x8A08, "\xe3\x81\xa8\xe3\x81\x91\xe3\x81\x84|\xe3\x81\xa9\xe3\x81\x91\xe3\x81\x84"},     // 時計 -> とけい|どけい
        {0x514E, 0x7530, "\xe3\x81\x86\xe3\x81\x95\xe3\x81\xa0"},                                         // 兎田 -> うさだ
        {0x4ECA, 0x65E5, "\xe3\x81\x8d\xe3\x82\x87\xe3\x81\x86|\xe3\x81\x93\xe3\x82\x93\xe3\x81\xab\xe3\x81\xa1"}, // 今日
        {0x660E, 0x65E5, "\xe3\x81\x82\xe3\x81\x97\xe3\x81\x9f|\xe3\x81\x82\xe3\x81\x99"},                 // 明日
        {0x5927, 0x4EBA, "\xe3\x81\x8a\xe3\x81\xa8\xe3\x81\xaa"},                                         // 大人 -> おとな
        {0x90E8, 0x5C4B, "\xe3\x81\xb8\xe3\x82\x84"},                                                     // 部屋 -> へや
        {0x7D05, 0x8449, "\xe3\x82\x82\xe3\x81\xbf\xe3\x81\x98|\xe3\x81\x93\xe3\x81\x86\xe3\x82\x88\xe3\x81\x86"}, // 紅葉
        {0x773C, 0x93E1, "\xe3\x82\x81\xe3\x81\x8c\xe3\x81\xad"},                                         // 眼鏡 -> めがね
        {0x571F, 0x7523, "\xe3\x81\xbf\xe3\x82\x84\xe3\x81\x92"},                                         // 土産 -> みやげ
        {0x6642, 0x96E8, "\xe3\x81\x97\xe3\x81\x90\xe3\x82\x8c"},                                         // 時雨 -> しぐれ
        {0x96EA, 0x5D29, "\xe3\x81\xaa\xe3\x81\xa0\xe3\x82\x8c"},                                         // 雪崩 -> なだれ
        {0x98DB, 0x9CE5, "\xe3\x81\x82\xe3\x81\x99\xe3\x81\x8b"},                                         // 飛鳥 -> あすか
        {0x5927, 0x548C, "\xe3\x82\x84\xe3\x81\xbe\xe3\x81\xa8"},                                         // 大和 -> やまと
        {0x6E05, 0x6C34, "\xe3\x81\x97\xe3\x81\xbf\xe3\x81\x9a"},                                         // 清水 -> しみず
        {0x65E5, 0x5411, "\xe3\x81\xb2\xe3\x81\xaa\xe3\x81\x9f"},                                         // 日向 -> ひなた
        {0x4F0A, 0x5439, "\xe3\x81\x84\xe3\x81\xb6\xe3\x81\x8d"},                                         // 伊吹 -> いぶき
        {0x4E03, 0x5915, "\xe3\x81\x9f\xe3\x81\xaa\xe3\x81\xb0\xe3\x81\x9f"},                             // 七夕 -> たなばた
        {0x967D, 0x708E, "\xe3\x81\x8b\xe3\x81\x92\xe3\x82\x8d\xe3\x81\x86"},                             // 陽炎 -> かげろう
        {0x76F8, 0x64B2, "\xe3\x81\x99\xe3\x82\x82\xe3\x81\x86"},                                         // 相撲 -> すもう
    };
    for (const auto& e : kComp2) {
        if (e.a == c0 && e.b == c1)
            return e.readings;
    }
    return nullptr;
}

// Primary hiragana reading of a Japanese string (first kanji reading per kanji char / jukujikun).
std::vector<uint32_t> ja_primary_hira(const std::string& s) {
    const auto cps = to_hiragana_cps(s, true);
    std::vector<uint32_t> out;
    for (size_t i = 0; i < cps.size(); ++i) {
        if (i + 1 < cps.size() && is_han_cp(cps[i]) && is_han_cp(cps[i + 1])) {
            if (const char* rd = find_ja_compound2_readings(cps[i], cps[i + 1])) {
                const char* bar = std::strchr(rd, '|');
                const std::string first(rd, bar ? (size_t)(bar - rd) : std::strlen(rd));
                auto r_cps = to_hiragana_cps(first, true);
                out.insert(out.end(), r_cps.begin(), r_cps.end());
                ++i;
                continue;
            }
        }
        const uint32_t cp = cps[i];
        if (is_han_cp(cp)) {
            if (const char* rd = find_ja_kanji_readings(cp)) {
                const char* bar = std::strchr(rd, '|');
                const std::string first(rd, bar ? (size_t)(bar - rd) : std::strlen(rd));
                auto r_cps = to_hiragana_cps(first, true);
                out.insert(out.end(), r_cps.begin(), r_cps.end());
                continue;
            }
        }
        out.push_back(cp);
    }
    return out;
}

// Per-character reading options for a short Japanese string (<= 16 chars).
using JaCharOpts = std::vector<std::vector<std::vector<uint32_t>>>;

JaCharOpts build_ja_char_opts(const std::string& s) {
    const auto cps = to_hiragana_cps(s, true);
    JaCharOpts opts;
    for (size_t i = 0; i < cps.size(); ++i) {
        std::vector<std::vector<uint32_t>> alts;
        if (i + 1 < cps.size() && is_han_cp(cps[i]) && is_han_cp(cps[i + 1])) {
            if (const char* rd = find_ja_compound2_readings(cps[i], cps[i + 1])) {
                const char* p = rd;
                while (*p) {
                    const char* bar = std::strchr(p, '|');
                    const std::string tok(p, bar ? (size_t)(bar - p) : std::strlen(p));
                    auto r_cps = to_hiragana_cps(tok, true);
                    if (!r_cps.empty())
                        alts.push_back(std::move(r_cps));
                    if (!bar)
                        break;
                    p = bar + 1;
                }
                if (!alts.empty()) {
                    opts.push_back(std::move(alts));
                    ++i;
                    continue;
                }
            }
        }
        const uint32_t cp = cps[i];
        if (is_han_cp(cp)) {
            if (const char* rd = find_ja_kanji_readings(cp)) {
                const char* p = rd;
                while (*p) {
                    const char* bar = std::strchr(p, '|');
                    const std::string tok(p, bar ? (size_t)(bar - p) : std::strlen(p));
                    auto r_cps = to_hiragana_cps(tok, true);
                    if (!r_cps.empty())
                        alts.push_back(std::move(r_cps));
                    if (!bar)
                        break;
                    p = bar + 1;
                }
            }
        }
        if (alts.empty())
            alts.push_back({cp});
        opts.push_back(std::move(alts));
    }
    return opts;
}

// Check whether two short Japanese strings share an exact full-string hiragana reading (length >= 3).
// Prunes immediately at any mismatched character; takes < 1 microsecond for <= 12-char names.
bool ja_dfs_match(
    const JaCharOpts& A, size_t ia, size_t oa, const std::vector<uint32_t>* cur_a,
    const JaCharOpts& B, size_t ib, size_t ob, const std::vector<uint32_t>* cur_b,
    int matched_len, int& budget) {

    if (--budget <= 0)
        return false;

    while (true) {
        if (cur_a && oa == cur_a->size()) {
            cur_a = nullptr;
            oa = 0;
        }
        if (cur_b && ob == cur_b->size()) {
            cur_b = nullptr;
            ob = 0;
        }
        if (!cur_a && !cur_b) {
            if (ia == A.size() && ib == B.size())
                return matched_len >= 3;
            if (ia == A.size() || ib == B.size())
                return false;
            for (const auto& alt_a : A[ia]) {
                for (const auto& alt_b : B[ib]) {
                    if (alt_a[0] == alt_b[0]) {
                        if (ja_dfs_match(A, ia + 1, 1, &alt_a, B, ib + 1, 1, &alt_b, matched_len + 1, budget))
                            return true;
                    }
                }
            }
            return false;
        }
        if (!cur_a) {
            if (ia == A.size())
                return false;
            const uint32_t need = (*cur_b)[ob];
            for (const auto& alt_a : A[ia]) {
                if (alt_a[0] == need) {
                    if (ja_dfs_match(A, ia + 1, 1, &alt_a, B, ib, ob + 1, cur_b, matched_len + 1, budget))
                        return true;
                }
            }
            return false;
        }
        if (!cur_b) {
            if (ib == B.size())
                return false;
            const uint32_t need = (*cur_a)[oa];
            for (const auto& alt_b : B[ib]) {
                if (alt_b[0] == need) {
                    if (ja_dfs_match(A, ia, oa + 1, cur_a, B, ib + 1, 1, &alt_b, matched_len + 1, budget))
                        return true;
                }
            }
            return false;
        }
        // Both cur_a and cur_b active: advance in lockstep
        if ((*cur_a)[oa] != (*cur_b)[ob])
            return false;
        ++oa;
        ++ob;
        ++matched_len;
    }
}

bool is_ja_exact_reading_match(const std::string& a, const std::string& b) {
    auto oa = build_ja_char_opts(a);
    auto ob = build_ja_char_opts(b);
    if (oa.empty() || ob.empty() || oa.size() > 16 || ob.size() > 16)
        return false;
    int budget = 512;
    return ja_dfs_match(oa, 0, 0, nullptr, ob, 0, 0, nullptr, 0, budget);
}

// --- Stopwords (all 8 languages, exact match with phonetics.py) ---
const std::unordered_set<std::string>& stopwords_for_lang(const std::string& lang) {
    static const std::unordered_map<std::string, std::unordered_set<std::string>> kMap = {
        {"en", {"a","an","the","and","or","but","if","in","on","at","to","for","of","with","by","from","up","out","off","as","is","am","are","was","were","be","been","being","have","has","had","do","does","did","will","would","can","could","should","may","might","i","you","he","she","it","we","they","me","him","her","us","them","my","your","his","its","our","their","this","that","these","those","not","no","yes","so","too","very","just","now","then","here","there","when","where","what","who","why","how","all","some","any","one","two","get","got","go","going","like","know","about","into","over","after","more","also","well","ok","okay","yeah","oh","um","uh"}},
        {"vi", {"và","là","của","có","không","được","trong","cho","với","một","những","các","này","đó","tôi","bạn","anh","em","chị","nó","họ","mình","ta","rồi","đã","đang","sẽ","cũng","rất","quá","thì","mà","nhưng","vì","nên","nếu","khi","lúc","từ","đến","về","lên","xuống","ra","vào","lại","đi","làm","nói","biết","ở","như","hay","hoặc","nhé","nha","ạ","ơi","ừ","vâng"}},
        {"de", {"der","die","das","den","dem","des","ein","eine","einen","einem","einer","und","oder","aber","nicht","ich","du","er","sie","es","wir","ihr","ist","sind","war","hat","haben","mit","auf","für","von","zu","in","im","an","am","aus","bei","nach","wie","was","ja","nein","auch","noch","nur","schon","mal","so","da","hier"}},
        {"fr", {"le","la","les","un","une","des","du","de","d","et","ou","mais","pas","ne","je","tu","il","elle","on","nous","vous","ils","elles","est","sont","été","avoir","être","dans","sur","sous","avec","pour","par","sans","en","à","au","aux","ce","ça","cette","ces","qui","que","quoi","oui","non","très","bien","plus","tout","aussi","si"}},
        {"es", {"el","la","los","las","un","una","unos","unas","y","o","pero","no","sí","yo","tú","él","ella","nos","ellos","es","son","ser","está","de","del","en","a","al","por","para","con","sin","sobre","que","qué","como","cómo","este","esta","eso","ese","muy","más","ya","todo","bien","aquí","hay","me","te","se","lo","le","su"}},
        {"ja", {"の","に","は","を","た","が","で","て","と","し","れ","さ","ある","いる","する","から","な","こと","として","い","や","も","これ","それ","あれ","この","その","あの","ここ","そこ","はい","いいえ","です","ます","だ","ね","よ","か","けど","でも","また"}},
        {"ko", {"이","그","저","것","수","등","들","및","에","에서","의","을","를","은","는","가","와","과","도","로","으로","하고","하다","있다","없다","되다","나","너","우리","저희","네","예","아니","좀","잘","더","다","또","그냥","정말","진짜","너무"}},
        {"zh", {"的","了","和","是","就","都","而","及","与","着","在","有","我","你","他","她","它","们","这","那","个","不","也","很","到","说","要","去","会","好","吗","呢","吧","啊","哦","嗯","把","被","让","给","对","为","上","下","来","没有","什么"}},
    };
    static const std::unordered_set<std::string> kAll = []() {
        std::unordered_set<std::string> u;
        for (const auto& kv : kMap)
            u.insert(kv.second.begin(), kv.second.end());
        return u;
    }();
    auto it = kMap.find(lang);
    return it != kMap.end() ? it->second : kAll;
}

// ---------------------------------------------------------------------------
// Section 2: Localized Span Proposal & Safety Guards
// ---------------------------------------------------------------------------

bool is_cjk_edge_particle(uint32_t cp) {
    static const std::unordered_set<uint32_t> kP = []() {
        std::unordered_set<uint32_t> s;
        for (uint32_t c : decode_utf8_cps("のはがをにでともへや、。・的和与在了一也就，！？：；「」『』（）"))
            s.insert(c);
        return s;
    }();
    return kP.count(cp) > 0;
}

bool has_nospace_skip_char(const std::string& s) {
    static const std::unordered_set<uint32_t> kSkip = []() {
        std::unordered_set<uint32_t> u;
        for (uint32_t c : decode_utf8_cps("。、！？；：「」『』（）【】《》,.!?;:\"'()[]{}-—–…"))
            u.insert(c);
        return u;
    }();
    size_t i = 0;
    while (i < s.size()) {
        const uint32_t cp = core_unicode::utf8_next(s.data(), s.size(), i);
        if (cp == ' ' || (cp >= 0x09 && cp <= 0x0D) || core_unicode::category(cp) == core_unicode::CAT_WS || kSkip.count(cp))
            return true;
    }
    return false;
}

bool is_lead_punct(uint32_t cp) {
    return cp == '"' || cp == '\'' || cp == '(' || cp == '[' || cp == '{' ||
           cp == 0x00AB || cp == 0x201C || cp == 0x2018 || cp == 0x00BF || cp == 0x00A1 ||
           cp == '.' || cp == ',' || cp == ';' || cp == ':' || cp == '!' || cp == '?' ||
           cp == 0x2014 || cp == 0x2013 || cp == '-' || cp == 0x2026 || cp == '/' || cp == '\\' || cp == '|';
}

bool is_trail_punct(uint32_t cp) {
    return cp == '"' || cp == ')' || cp == ']' || cp == '}' || cp == 0x00BB || cp == 0x201D ||
           cp == '.' || cp == ',' || cp == ';' || cp == ':' || cp == '!' || cp == '?' ||
           cp == 0x2014 || cp == 0x2013 || cp == '-' || cp == 0x2026 || cp == '/' || cp == '\\' || cp == '|';
}

void strip_span_punctuation(const std::string& raw, size_t base_byte, size_t& out_s, size_t& out_e, std::string& out_core,
                            const std::string* full_text = nullptr) {
    auto sp = decode_utf8_spans(raw);
    size_t l = 0, r = sp.size();
    while (l < r && is_lead_punct(sp[l].cp)) {
        // Preserve leading '(' for phone numbers like "(386) 555-0129" when matched by an internal ')'
        if (sp[l].cp == '(' && l + 4 < r) {
            bool has_inner_rparen = false;
            for (size_t k = l + 1; k + 1 < r; ++k) {
                if (sp[k].cp == ')') {
                    has_inner_rparen = true;
                    break;
                }
            }
            if (has_inner_rparen)
                break;
        }
        ++l;
    }
    while (r > l && is_trail_punct(sp[r - 1].cp)) {
        // Preserve trailing '.' inside "a.m." / "p.m." when followed by mid-sentence continuation
        // so "November 3rd at 3 p.m. is" replaces cleanly as "November 3 at 3 PM is" without a stray '.'!
        if (sp[r - 1].cp == '.' && r - l >= 4) {
            const uint32_t c1 = sp[r - 2].cp;
            const uint32_t c2 = sp[r - 3].cp;
            const uint32_t c3 = sp[r - 4].cp;
            const bool is_m = (c1 == 'm' || c1 == 'M');
            const bool is_dot = (c2 == '.');
            const bool is_ap = (c3 == 'a' || c3 == 'A' || c3 == 'p' || c3 == 'P');
            if (is_m && is_dot && is_ap) {
                bool sentence_end = false;
                if (full_text != nullptr) {
                    size_t nxt = base_byte + sp[r - 1].b1;
                    while (nxt < full_text->size() &&
                           ((*full_text)[nxt] == ' ' || (*full_text)[nxt] == '\t' || (*full_text)[nxt] == '\n'))
                        ++nxt;
                    if (nxt >= full_text->size()) {
                        sentence_end = true;
                    } else {
                        const unsigned char ch = (unsigned char)(*full_text)[nxt];
                        if (ch >= 'A' && ch <= 'Z')
                            sentence_end = true;
                    }
                }
                if (!sentence_end)
                    break;
            }
        }
        --r;
    }
    if (r > l && (sp[r - 1].cp == '\'' || sp[r - 1].cp == 0x2019)) {
        const bool had_lq = l > 0 && ((sp[l - 1].cp == '\'' && sp[r - 1].cp == '\'') ||
                                      ((sp[l - 1].cp == 0x2018 || sp[l - 1].cp == 0x2019) && sp[r - 1].cp == 0x2019));
        if (had_lq || (r - l >= 2 && (sp[r - 2].cp == '\'' || sp[r - 2].cp == 0x2019)))
            --r;
    }
    if (l >= r) {
        out_s = base_byte;
        out_e = base_byte;
        out_core.clear();
        return;
    }
    const size_t lb = sp[l].b0;
    const size_t rb = sp[r - 1].b1;
    out_s = base_byte + lb;
    out_e = base_byte + rb;
    out_core = raw.substr(lb, rb - lb);
}

struct WsTok {
    size_t b0;
    size_t b1;
    std::string raw;
};

std::vector<WsTok> split_ws_tokens(const std::string& text) {
    std::vector<WsTok> out;
    size_t i = 0;
    while (i < text.size()) {
        while (i < text.size()) {
            const size_t p = i;
            const uint32_t cp = core_unicode::utf8_next(text.data(), text.size(), i);
            if (!(cp == ' ' || (cp >= 0x09 && cp <= 0x0D) || core_unicode::category(cp) == core_unicode::CAT_WS)) {
                i = p;
                break;
            }
        }
        if (i >= text.size())
            break;
        const size_t b0 = i;
        while (i < text.size()) {
            const size_t p = i;
            const uint32_t cp = core_unicode::utf8_next(text.data(), text.size(), i);
            if (cp == ' ' || (cp >= 0x09 && cp <= 0x0D) || core_unicode::category(cp) == core_unicode::CAT_WS) {
                i = p;
                break;
            }
        }
        out.push_back({b0, i, text.substr(b0, i - b0)});
    }
    return out;
}

std::string norm_word_alnum(const std::string& s, const std::unordered_map<uint32_t, std::string>* cf_tbl) {
    std::string out;
    size_t i = 0;
    while (i < s.size()) {
        const size_t b0 = i;
        const uint32_t cp = core_unicode::utf8_next(s.data(), s.size(), i);
        const auto cat = core_unicode::category(cp);
        if (core_unicode::is_letter(cat) || cat == core_unicode::CAT_N)
            out.append(s, b0, i - b0);
    }
    return cohere_v2_spotter_impl::casefold_utf8(out, cf_tbl);
}

std::string norm_word_alnum_apos(const std::string& s, const std::unordered_map<uint32_t, std::string>* cf_tbl) {
    std::string out;
    size_t i = 0;
    while (i < s.size()) {
        const size_t b0 = i;
        const uint32_t cp = core_unicode::utf8_next(s.data(), s.size(), i);
        const auto cat = core_unicode::category(cp);
        if (core_unicode::is_letter(cat) || cat == core_unicode::CAT_N || cp == '\'')
            out.append(s, b0, i - b0);
    }
    return cohere_v2_spotter_impl::casefold_utf8(out, cf_tbl);
}

std::vector<const WordStamp*> align_tokens_to_words(
    const std::vector<WsTok>& toks,
    const std::vector<WordStamp>& words,
    const std::unordered_map<uint32_t, std::string>* cf_tbl) {

    const size_t nt = toks.size(), nw = words.size();
    std::vector<const WordStamp*> mapped(nt, nullptr);
    if (nt == 0 || nw == 0)
        return mapped;
    if (nt == nw) {
        for (size_t i = 0; i < nt; ++i)
            mapped[i] = &words[i];
        return mapped;
    }
    size_t cursor = 0;
    for (size_t i = 0; i < nt; ++i) {
        const std::string nw_t = norm_word_alnum(toks[i].raw, cf_tbl);
        if (nw_t.empty())
            continue;
        const size_t search_end = std::min(nw, cursor + 8);
        for (size_t j = cursor; j < search_end; ++j) {
            const std::string ww = norm_word_alnum(words[j].text, cf_tbl);
            if (!ww.empty() && (ww == nw_t || ww.find(nw_t) != std::string::npos || nw_t.find(ww) != std::string::npos)) {
                mapped[i] = &words[j];
                cursor = j + 1;
                break;
            }
        }
    }
    return mapped;
}

struct NospaceWordSpan {
    size_t b0;
    size_t b1;
    const WordStamp* wt;
};

std::vector<NospaceWordSpan> build_nospace_word_spans(const std::string& text, const std::vector<WordStamp>& words) {
    std::vector<NospaceWordSpan> out;
    size_t cursor = 0;
    for (const auto& w : words) {
        std::string wt = collapse_spaces(w.text);
        if (wt.empty())
            continue;
        const size_t pos = text.find(wt, cursor);
        if (pos != std::string::npos) {
            out.push_back({pos, pos + wt.size(), &w});
            cursor = pos + wt.size();
        }
    }
    return out;
}

void strip_optional_suffix(const std::string& text, const std::string& eff_lang, std::string& stem, std::string& suffix) {
    if (strip_trailing_possessive_s(text, stem, suffix))
        return;
    if (eff_lang == "ko") {
        static const char* const kKoSuf[] = {
            "에서는","에서도","으로는","으로도","한테서","에게는","에게도",
            "에서","으로","이랑","하고","한테","에게","부터","까지","처럼","보다","마다","밖에",
            "가","이","은","는","을","를","의","와","과","랑","에","로","도","만","께"
        };
        const auto cps = decode_utf8_cps(text);
        for (const char* suf : kKoSuf) {
            const size_t sl = std::strlen(suf);
            if (text.size() > sl && text.compare(text.size() - sl, sl, suf) == 0) {
                const std::string st = text.substr(0, text.size() - sl);
                if (decode_utf8_cps(st).size() >= 2) {
                    stem = st;
                    suffix = suf;
                    return;
                }
            }
        }
    }
    stem = text;
    suffix.clear();
}

bool is_distinctive_orthography(const std::string& orig, const std::string& repl) {
    auto count_words = [](const std::string& s) { return (int)split_ws_tokens(s).size(); };
    if (count_words(repl) >= 2 || count_words(orig) != count_words(repl))
        return true;
    for (char c : repl) {
        if (c == '\'' || c == '-' || c == '_' || c == '.' || c == '/' || (c >= '0' && c <= '9'))
            return true;
    }
    if (repl.find("\xE2\x80\x99") != std::string::npos) // right curly apostrophe
        return true;
    if (!is_ascii_str(repl) &&
        cohere_v2_spotter_impl::casefold_utf8(orig) != cohere_v2_spotter_impl::casefold_utf8(repl)) {
        return true;
    }
    // Internal uppercase (CamelCase / mixed case like vLLM, gRPC, ClickHouse)
    auto r_cps = decode_utf8_cps(repl);
    for (size_t i = 1; i < r_cps.size(); ++i)
        if (r_cps[i] >= 'A' && r_cps[i] <= 'Z')
            return true;
    // ALL-CAPS baseline normalized to lowercase brand (e.g. UV -> uv)
    auto o_cps = decode_utf8_cps(orig);
    bool orig_all_upper = o_cps.size() >= 2;
    for (uint32_t cp : o_cps)
        if (!(cp >= 'A' && cp <= 'Z')) {
            orig_all_upper = false;
            break;
        }
    bool repl_all_lower = !r_cps.empty();
    for (uint32_t cp : r_cps)
        if (!(cp >= 'a' && cp <= 'z')) {
            repl_all_lower = false;
            break;
        }
    if (orig_all_upper && repl_all_lower)
        return true;
    // Baseline was already capitalized (not plain lowercase prose word)
    if (!o_cps.empty() && o_cps[0] >= 'A' && o_cps[0] <= 'Z' && orig != repl)
        return true;
    return false;
}

bool creates_dup_neighbor(const std::string& text, size_t s_byte, size_t e_byte, const std::string& repl) {
    std::vector<std::string> parts;
    std::string cur;
    for (char c : repl) {
        if (c == ' ' || c == '-' || c == '_' || c == ':' || c == '\t') {
            if (!cur.empty()) {
                parts.push_back(cohere_v2_spotter_impl::casefold_utf8(cur));
                cur.clear();
            }
        } else {
            cur.push_back(c);
        }
    }
    if (!cur.empty())
        parts.push_back(cohere_v2_spotter_impl::casefold_utf8(cur));
    if (parts.size() < 2)
        return false;
    // Word immediately after e_byte
    size_t a = e_byte;
    while (a < text.size() && (text[a] == ' ' || text[a] == '\t'))
        ++a;
    size_t ae = a;
    while (ae < text.size()) {
        const size_t p = ae;
        const uint32_t cp = core_unicode::utf8_next(text.data(), text.size(), ae);
        const auto cat = core_unicode::category(cp);
        if (!core_unicode::is_letter(cat) && cat != core_unicode::CAT_N) {
            ae = p;
            break;
        }
    }
    if (ae > a && cohere_v2_spotter_impl::casefold_utf8(text.substr(a, ae - a)) == parts.back())
        return true;
    // Word immediately before s_byte
    size_t b = s_byte;
    while (b > 0 && (text[b - 1] == ' ' || text[b - 1] == '\t'))
        --b;
    auto b_spans = decode_utf8_spans(text.substr(0, b));
    size_t bs_idx = b_spans.size();
    while (bs_idx > 0) {
        const auto cat = core_unicode::category(b_spans[bs_idx - 1].cp);
        if (!core_unicode::is_letter(cat) && cat != core_unicode::CAT_N)
            break;
        --bs_idx;
    }
    if (bs_idx < b_spans.size()) {
        const std::string bw = text.substr(b_spans[bs_idx].b0, b - b_spans[bs_idx].b0);
        if (cohere_v2_spotter_impl::casefold_utf8(bw) == parts.front())
            return true;
    }
    return false;
}

bool dangling_cjk_edge(const std::string& text, size_t s_byte, size_t e_byte, const std::string& orig, const std::string& repl) {
    auto o_cps = decode_utf8_cps(orig);
    auto r_cps = decode_utf8_cps(repl);
    if (o_cps.empty() || r_cps.empty())
        return false;
    if (e_byte < text.size()) {
        size_t p = e_byte;
        const uint32_t nxt = core_unicode::utf8_next(text.data(), text.size(), p);
        if (nxt == r_cps.back() && nxt != o_cps.back() && !is_cjk_edge_particle(nxt))
            return true;
    }
    if (s_byte > 0) {
        auto pre = decode_utf8_cps(text.substr(0, s_byte));
        if (!pre.empty()) {
            const uint32_t prv = pre.back();
            if (prv == r_cps.front() && prv != o_cps.front() && !is_cjk_edge_particle(prv))
                return true;
        }
    }
    return false;
}

struct HitInfo {
    std::string canonical;
    std::string surface;
    int32_t tier = COHERE_V2_TIER_CORE;
    int32_t start_frame = 0;
    int32_t end_frame = 0;
    float start_s = 0.0f;
    float end_s = 0.0f;
    float combined_score = -100.0f;
};

struct ActiveCand {
    std::string repl;
    std::string canonical;
    int32_t tier = COHERE_V2_TIER_CORE;
    std::vector<HitInfo> hits;
};

struct VerifiedProposal {
    size_t start_byte = 0;
    size_t end_byte = 0;
    std::string original;
    std::string replacement;
    std::string canonical;
    int32_t tier = COHERE_V2_TIER_CORE;
    float phonetic_sim = 0.0f;
    int start_frame = -1;
    int end_frame = -1;
    bool from_prompted_decode = false;
    bool is_ctc_spotted = false;
    bool is_exact_ortho = false;
    bool is_exact_cjk_homo = false;
    float spot_score = -1e9f;
    bool has_spot_score = false;
    bool is_equiv_itn = false;
    bool is_anchored_struct = false;
    int matched_anchors = 0;
};

bool is_script_compatible_rescore(const std::string& repl, const std::string& eff_lang) {
    if ((eff_lang == "zh" || eff_lang == "ko") && has_kana(repl))
        return false;
    return true;
}

const HitInfo* span_overlaps_hit(bool has_time, float t0, float t1, const std::vector<HitInfo>& hits, float pad_s) {
    if (hits.empty())
        return nullptr;
    const HitInfo* best = nullptr;
    for (const auto& h : hits) {
        if (!has_time || ((h.end_s + pad_s) >= t0 && (h.start_s - pad_s) <= t1)) {
            if (!best || h.combined_score > best->combined_score)
                best = &h;
        }
    }
    return best;
}

bool is_already_rendered_at_hit(
    const std::string& base_text,
    const std::vector<WordStamp>& base_words,
    const std::string& repl,
    const HitInfo& hit,
    float pad_s,
    bool no_space,
    const std::unordered_map<uint32_t, std::string>* cf_tbl) {

    if (base_text.find(repl) == std::string::npos)
        return false;
    if (base_words.empty())
        return true;

    if (no_space) {
        auto wspans = build_nospace_word_spans(base_text, base_words);
        size_t start = 0;
        while (true) {
            const size_t pos = base_text.find(repl, start);
            if (pos == std::string::npos)
                return false;
            const size_t end = pos + repl.size();
            // Word-boundary guard for ASCII-alnum tokens so "OK" never matches inside "BOOK"
            auto is_alnum_byte = [](unsigned char c) {
                return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
            };
            if (!repl.empty() && is_alnum_byte((unsigned char)repl.front()) && pos > 0 &&
                is_alnum_byte((unsigned char)base_text[pos - 1])) {
                start = pos + 1;
                continue;
            }
            if (!repl.empty() && is_alnum_byte((unsigned char)repl.back()) && end < base_text.size() &&
                is_alnum_byte((unsigned char)base_text[end])) {
                start = pos + 1;
                continue;
            }
            bool any = false;
            float t0 = 1e9f, t1 = -1e9f;
            for (const auto& ws : wspans) {
                if (ws.b1 > pos && ws.b0 < end) {
                    any = true;
                    t0 = std::min(t0, ws.wt->t0);
                    t1 = std::max(t1, ws.wt->t1);
                }
            }
            if (!any)
                return true;
            if ((hit.end_s + pad_s) >= t0 && (hit.start_s - pad_s) <= t1)
                return true;
            start = pos + 1;
        }
    } else {
        auto toks = split_ws_tokens(base_text);
        auto aligned = align_tokens_to_words(toks, base_words, cf_tbl);
        size_t start = 0;
        while (true) {
            const size_t pos = base_text.find(repl, start);
            if (pos == std::string::npos)
                return false;
            const size_t end = pos + repl.size();
            // Word-boundary guard for ASCII-alnum tokens so "OK" never matches inside "BOOK"
            auto is_alnum_byte = [](unsigned char c) {
                return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
            };
            if (!repl.empty() && is_alnum_byte((unsigned char)repl.front()) && pos > 0 &&
                is_alnum_byte((unsigned char)base_text[pos - 1])) {
                start = pos + 1;
                continue;
            }
            if (!repl.empty() && is_alnum_byte((unsigned char)repl.back()) && end < base_text.size() &&
                is_alnum_byte((unsigned char)base_text[end])) {
                start = pos + 1;
                continue;
            }
            bool any = false;
            float t0 = 1e9f, t1 = -1e9f;
            for (size_t i = 0; i < toks.size(); ++i) {
                if (toks[i].b1 > pos && toks[i].b0 < end && aligned[i] != nullptr) {
                    any = true;
                    t0 = std::min(t0, aligned[i]->t0);
                    t1 = std::max(t1, aligned[i]->t1);
                }
            }
            if (!any)
                return true;
            if ((hit.end_s + pad_s) >= t0 && (hit.start_s - pad_s) <= t1)
                return true;
            start = pos + 1;
        }
    }
}

struct ProtectedRange {
    size_t b0;
    size_t b1;
    std::string val;
};

std::vector<ProtectedRange> find_exact_protected_ranges(const std::string& text, const std::unordered_set<std::string>& prot) {
    std::vector<ProtectedRange> out;
    for (const auto& p : prot) {
        if (p.size() < 2)
            continue;
        size_t pos = 0;
        while ((pos = text.find(p, pos)) != std::string::npos) {
            out.push_back({pos, pos + p.size(), p});
            pos += 1;
        }
    }
    return out;
}

// Minimum-edit token/char alignment ops (0=equal, 1=sub, 2=del, 3=ins) matching metrics._align_tokens.
struct AlignOp {
    uint8_t kind;
    int r; // -1 if none
    int h; // -1 if none
};

template <typename T>
std::vector<AlignOp> align_seq(const std::vector<T>& ref, const std::vector<T>& hyp) {
    const int n = (int)ref.size(), m = (int)hyp.size();
    std::vector<int> dp((size_t)(n + 1) * (m + 1), 0);
    std::vector<uint8_t> bt((size_t)(n + 1) * (m + 1), 0);
    const int W = m + 1;
    for (int i = 1; i <= n; ++i) {
        dp[(size_t)i * W] = i;
        bt[(size_t)i * W] = 2;
    }
    for (int j = 1; j <= m; ++j) {
        dp[(size_t)j] = j;
        bt[(size_t)j] = 3;
    }
    for (int i = 1; i <= n; ++i) {
        for (int j = 1; j <= m; ++j) {
            const bool eq = (ref[(size_t)(i - 1)] == hyp[(size_t)(j - 1)]);
            int best = dp[(size_t)(i - 1) * W + (j - 1)] + (eq ? 0 : 1);
            uint8_t op = eq ? 0 : 1;
            const int del_c = dp[(size_t)(i - 1) * W + j] + 1;
            if (del_c < best) {
                best = del_c;
                op = 2;
            }
            const int ins_c = dp[(size_t)i * W + (j - 1)] + 1;
            if (ins_c < best) {
                best = ins_c;
                op = 3;
            }
            dp[(size_t)i * W + j] = best;
            bt[(size_t)i * W + j] = op;
        }
    }
    std::vector<AlignOp> ops;
    int i = n, j = m;
    while (i > 0 || j > 0) {
        const uint8_t op = bt[(size_t)i * W + j];
        if (op == 0 || op == 1) {
            ops.push_back({op, i - 1, j - 1});
            --i;
            --j;
        } else if (op == 2) {
            ops.push_back({2, i - 1, -1});
            --i;
        } else {
            ops.push_back({3, -1, j - 1});
            --j;
        }
    }
    std::reverse(ops.begin(), ops.end());
    return ops;
}

void span_frames_from_words(const std::vector<const WordStamp*>& ws, int& out_sf, int& out_ef, float& out_t0, float& out_t1, bool& has_time) {
    has_time = false;
    out_sf = -1;
    out_ef = -1;
    out_t0 = 1e9f;
    out_t1 = -1e9f;
    for (const auto* w : ws) {
        if (!w)
            continue;
        has_time = true;
        out_t0 = std::min(out_t0, w->t0);
        out_t1 = std::max(out_t1, w->t1);
    }
    if (has_time) {
        out_sf = std::max(0, (int)std::floor(out_t0 / kEncoderFrameS));
        out_ef = std::max(out_sf + 1, (int)std::ceil(out_t1 / kEncoderFrameS));
    }
}

struct CjkHomoHit {
    size_t b0;
    size_t b1;
    std::string orig;
    std::string repl;
    std::string canonical;
    int32_t tier;
};

// ---------------------------------------------------------------------------
// Pre-compiled VerifiedIndex (built once per (CompiledSpotter, eff_lang))
// Eliminates per-chunk rebuilds and removes the legacy 1,500-entry hard cap.
// ---------------------------------------------------------------------------

struct CompiledDeckEntry {
    std::string repl;
    std::string canonical;
    int32_t tier = COHERE_V2_TIER_CORE;
    int n_words = 1;
    int compact_len = 0;
    uint64_t ascii_mask = 0;
    std::vector<uint32_t> sorted_cps;
    std::vector<std::string> norm_words;
    std::string compact_key;
    std::string phon_key;
    cohere_v2_itn::StructuredKind struct_kind = cohere_v2_itn::StructuredKind::None;
    int min_span_w = 1;
    int max_span_w = 4;
};

struct CompiledVerifiedIndex {
    std::unordered_set<std::string> exact_protected;
    std::unordered_map<std::string, int32_t> canon_to_all;
    std::unordered_map<std::string, int32_t> surf_to_all;
    std::vector<CompiledDeckEntry> entries;
    std::unordered_map<std::string, std::vector<uint32_t>> exact_ortho_map;
    std::unordered_map<std::string, std::vector<uint32_t>> phonetic_map;
    std::unordered_map<std::string, std::vector<uint32_t>> anchor_postings;
    std::unordered_map<uint32_t, std::vector<uint32_t>> bigram_postings;
    std::unordered_map<std::string, int> word_df;
    // Structured entry lists by category for O(1)-gated 1..14 token ITN/structured matching
    std::vector<uint32_t> struct_datetime;
    std::vector<uint32_t> struct_email_url;
    std::vector<uint32_t> struct_place_addr;
    std::vector<uint32_t> struct_digits;
    std::vector<uint32_t> struct_amount;
    std::vector<uint32_t> struct_alnum_code;
};

inline uint64_t ascii_char_mask(const std::vector<uint32_t>& cps) {
    uint64_t m = 0;
    for (uint32_t cp : cps) {
        if (cp >= 'a' && cp <= 'z')
            m |= (1ULL << (cp - 'a'));
        else if (cp >= '0' && cp <= '9')
            m |= (1ULL << (26 + (cp - '0')));
    }
    return m;
}

inline std::vector<uint32_t> extract_compact_cps(
    const std::string& s,
    const std::unordered_map<uint32_t, std::string>* cf_tbl) {
    std::vector<uint32_t> r;
    const std::string cf = cohere_v2_spotter_impl::casefold_utf8(s, cf_tbl);
    r.reserve(cf.size());
    size_t i = 0;
    while (i < cf.size()) {
        const uint32_t cp = core_unicode::utf8_next(cf.data(), cf.size(), i);
        const auto cat = core_unicode::category(cp);
        if (core_unicode::is_letter(cat) || cat == core_unicode::CAT_N)
            r.push_back(cp);
    }
    return r;
}

inline std::string compact_alnum_ascii_key(const std::string& s) {
    const std::string f = strip_apos_ascii_fold(s);
    std::string r;
    r.reserve(f.size());
    for (char c : f)
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9'))
            r.push_back(c);
    return r;
}

inline int count_shared_exact_words(
    const std::vector<std::string>& a_words,
    const std::vector<std::string>& b_words,
    const std::string& eff_lang,
    const std::unordered_map<std::string, int>* word_df = nullptr) {
    if (a_words.size() < 2 || b_words.size() < 2)
        return 0;
    int shared = 0;
    for (const auto& wa : a_words) {
        if (wa.size() < 2 || is_common_stopword(wa, eff_lang))
            continue;
        if (word_df) {
            auto it = word_df->find(wa);
            if (it != word_df->end() && it->second > 48)
                continue;
        }
        for (const auto& wb : b_words) {
            if (wa == wb) {
                ++shared;
                break;
            }
        }
    }
    return shared;
}

inline std::shared_ptr<const CompiledVerifiedIndex> get_or_build_verified_index(
    const cohere_v2_spotter_impl::CompiledSpotter& spotter,
    const std::string& eff_lang,
    const std::unordered_map<uint32_t, std::string>* cf_tbl) {

    {
        std::lock_guard<std::mutex> lk(spotter.verified_index_mu);
        if (spotter.verified_index && spotter.verified_index_lang == eff_lang)
            return std::static_pointer_cast<const CompiledVerifiedIndex>(spotter.verified_index);
    }

    auto idx = std::make_shared<CompiledVerifiedIndex>();
    idx->exact_protected.reserve(spotter.all_terms.size());
    idx->canon_to_all.reserve(spotter.all_terms.size());
    idx->surf_to_all.reserve(spotter.all_terms.size());

    auto resolve_repl = [&](const cohere_v2_spotter_impl::SpotterTermRecord& rec) -> std::string {
        if ((rec.flags & COHERE_V2_TERM_IS_LOCALIZED) != 0)
            return rec.surface;
        auto it = spotter.localized_for_lang.find(rec.canonical_cf);
        if (it != spotter.localized_for_lang.end() && !it->second.empty())
            return it->second;
        return rec.canonical;
    };

    std::unordered_set<std::string> seen_r;
    seen_r.reserve(spotter.all_terms.size());

    for (size_t ai = 0; ai < spotter.all_terms.size(); ++ai) {
        const auto& rec = spotter.all_terms[ai];
        const bool is_non_ortho_alias =
            (rec.flags & COHERE_V2_TERM_IS_ALIAS) != 0 &&
            (rec.flags & COHERE_V2_TERM_IS_ORTHO_VARIANT) == 0 &&
            !cohere_v2_spotter_impl::is_orthographic_or_diacritic_variant(rec.canonical, rec.surface);
        if (!is_non_ortho_alias) {
            const bool is_primary = (rec.flags & (COHERE_V2_TERM_IS_ALIAS | COHERE_V2_TERM_IS_ORTHO_VARIANT)) == 0;
            auto itc = idx->canon_to_all.find(rec.canonical_cf);
            if (itc == idx->canon_to_all.end() || is_primary)
                idx->canon_to_all[rec.canonical_cf] = (int32_t)ai;
            auto its = idx->surf_to_all.find(rec.surface_cf);
            if (its == idx->surf_to_all.end() || is_primary)
                idx->surf_to_all[rec.surface_cf] = (int32_t)ai;
        }
        if ((rec.flags & (COHERE_V2_TERM_IS_ALIAS | COHERE_V2_TERM_IS_ORTHO_VARIANT)) != 0)
            continue;

        idx->exact_protected.insert(rec.canonical);
        if ((rec.flags & COHERE_V2_TERM_IS_LOCALIZED) != 0 && is_script_compatible_rescore(rec.surface, eff_lang))
            idx->exact_protected.insert(rec.surface);

        const std::string loc_repl = resolve_repl(rec);
        std::vector<std::string> cand_repls;
        if (!loc_repl.empty())
            cand_repls.push_back(loc_repl);
        if (!rec.canonical.empty() && rec.canonical != loc_repl)
            cand_repls.push_back(rec.canonical);

        for (const auto& repl : cand_repls) {
            if (repl.empty() || !seen_r.insert(repl).second ||
                repl.find("<|") != std::string::npos || repl.find("|>") != std::string::npos)
                continue;
            if (!is_script_compatible_rescore(repl, eff_lang) || is_cjk_or_kana_string(repl))
                continue;
            auto cc = extract_compact_cps(repl, cf_tbl);
            if (cc.size() < 2)
                continue;

            CompiledDeckEntry e;
            e.repl = repl;
            e.canonical = rec.canonical;
            e.tier = rec.tier;
            auto r_toks = split_ws_tokens(repl);
            e.n_words = (int)r_toks.size();
            e.compact_len = (int)cc.size();
            e.ascii_mask = ascii_char_mask(cc);
            e.sorted_cps = cc;
            std::sort(e.sorted_cps.begin(), e.sorted_cps.end());
            e.sorted_cps.erase(std::unique(e.sorted_cps.begin(), e.sorted_cps.end()), e.sorted_cps.end());
            e.compact_key = compact_alnum_ascii_key(repl);
            e.phon_key = latin_phonetic_key(repl, false);
            e.struct_kind = cohere_v2_itn::classify_structured_term(repl, eff_lang);
            for (const auto& wt : r_toks) {
                const std::string nw = norm_word_alnum(wt.raw, cf_tbl);
                if (!nw.empty())
                    e.norm_words.push_back(nw);
            }

            switch (e.struct_kind) {
                case cohere_v2_itn::StructuredKind::EmailUrl:
                    e.min_span_w = 1;
                    e.max_span_w = 14;
                    break;
                case cohere_v2_itn::StructuredKind::DateTime:
                    e.min_span_w = std::max(1, e.n_words - 1);
                    e.max_span_w = std::min(14, e.n_words + 6);
                    break;
                case cohere_v2_itn::StructuredKind::PlaceAddress:
                    e.min_span_w = std::max(2, e.n_words - 1);
                    e.max_span_w = std::min(18, e.n_words + 10);
                    break;
                case cohere_v2_itn::StructuredKind::DigitSequence:
                    e.min_span_w = 1;
                    e.max_span_w = 14;
                    break;
                case cohere_v2_itn::StructuredKind::NumberAmount:
                    e.min_span_w = 1;
                    e.max_span_w = 6;
                    break;
                case cohere_v2_itn::StructuredKind::AlnumCode:
                    e.min_span_w = 1;
                    e.max_span_w = 8;
                    break;
                default:
                    e.min_span_w = std::max(1, e.n_words - 2);
                    e.max_span_w = std::min(10, e.n_words + 2);
                    break;
            }

            const uint32_t eid = (uint32_t)idx->entries.size();
            if (!e.compact_key.empty())
                idx->exact_ortho_map[e.compact_key].push_back(eid);
            if (e.phon_key.size() >= 3)
                idx->phonetic_map[e.phon_key].push_back(eid);

            // Word anchor postings + DF
            std::unordered_set<std::string> seen_w;
            for (const auto& nw : e.norm_words) {
                if (nw.size() >= 2 && seen_w.insert(nw).second) {
                    idx->word_df[nw]++;
                    idx->anchor_postings[nw].push_back(eid);
                }
            }
            // Char bigram postings (within compact codepoints)
            std::unordered_set<uint32_t> seen_bg;
            for (size_t k = 0; k + 1 < cc.size(); ++k) {
                const uint32_t bg = ((cc[k] & 0xFFFFu) << 16) | (cc[k + 1] & 0xFFFFu);
                if (seen_bg.insert(bg).second)
                    idx->bigram_postings[bg].push_back(eid);
            }

            switch (e.struct_kind) {
                case cohere_v2_itn::StructuredKind::DateTime: idx->struct_datetime.push_back(eid); break;
                case cohere_v2_itn::StructuredKind::EmailUrl: idx->struct_email_url.push_back(eid); break;
                case cohere_v2_itn::StructuredKind::PlaceAddress: idx->struct_place_addr.push_back(eid); break;
                case cohere_v2_itn::StructuredKind::DigitSequence: idx->struct_digits.push_back(eid); break;
                case cohere_v2_itn::StructuredKind::NumberAmount: idx->struct_amount.push_back(eid); break;
                case cohere_v2_itn::StructuredKind::AlnumCode: idx->struct_alnum_code.push_back(eid); break;
                default: break;
            }
            idx->entries.push_back(std::move(e));
        }
    }

    {
        std::lock_guard<std::mutex> lk(spotter.verified_index_mu);
        spotter.verified_index = idx;
        spotter.verified_index_lang = eff_lang;
    }
    return idx;
}

// Compute span [sf, ef, t0, t1] with neighbor interpolation when interior tokens lack word timestamps
inline void span_frames_from_aligned_range(
    const std::vector<const WordStamp*>& aligned_w,
    size_t i,
    size_t j,
    int& out_sf,
    int& out_ef,
    float& out_t0,
    float& out_t1,
    bool& has_time) {
    std::vector<const WordStamp*> ws;
    for (size_t k = i; k < j && k < aligned_w.size(); ++k)
        if (aligned_w[k])
            ws.push_back(aligned_w[k]);
    span_frames_from_words(ws, out_sf, out_ef, out_t0, out_t1, has_time);
    if (!has_time && !aligned_w.empty()) {
        const WordStamp* left_w = nullptr;
        for (size_t k = i; k > 0; --k) {
            if (aligned_w[k - 1]) {
                left_w = aligned_w[k - 1];
                break;
            }
        }
        const WordStamp* right_w = nullptr;
        for (size_t k = j; k < aligned_w.size(); ++k) {
            if (aligned_w[k]) {
                right_w = aligned_w[k];
                break;
            }
        }
        if (left_w && right_w && right_w->t0 >= left_w->t1 - 0.1f) {
            has_time = true;
            out_t0 = left_w->t1;
            out_t1 = std::max(out_t0 + 0.08f, right_w->t0);
            out_sf = std::max(0, (int)std::floor(out_t0 / kEncoderFrameS));
            out_ef = std::max(out_sf + 1, (int)std::ceil(out_t1 / kEncoderFrameS));
        }
    }
}

} // namespace

// ---------------------------------------------------------------------------
// Public Phonetic & Stopword API
// ---------------------------------------------------------------------------

float multilingual_similarity(const std::string& a, const std::string& b, const std::string& language) {
    const std::string na = collapse_spaces(a);
    const std::string nb = collapse_spaces(b);
    if (na.empty() && nb.empty())
        return 1.0f;
    if (na.empty() || nb.empty())
        return 0.0f;
    if (cohere_v2_spotter_impl::casefold_utf8(na) == cohere_v2_spotter_impl::casefold_utf8(nb))
        return 1.0f;

    const std::string lang = normalize_lang(language);
    const bool a_kana = has_kana(na), b_kana = has_kana(nb);
    const bool a_han = has_han(na), b_han = has_han(nb);
    const bool a_ko = has_hangul(na), b_ko = has_hangul(nb);
    const bool a_lat = has_latin(na), b_lat = has_latin(nb);

    // Cross-script: Latin <-> Japanese kana/kanji
    if ((a_lat && !(a_kana || a_han) && (b_kana || (b_han && lang == "ja"))) ||
        (b_lat && !(b_kana || b_han) && (a_kana || (a_han && lang == "ja")))) {
        const std::string& lat_side = (a_lat && !a_kana) ? na : nb;
        const std::string& ja_side = (a_lat && !a_kana) ? nb : na;
        const std::string rom = hira_to_romaji(ja_primary_hira(ja_side));
        if (!rom.empty() && has_latin(rom)) {
            const std::string cl = strip_apos_ascii_fold(lat_side);
            std::string cl_a;
            for (char c : cl)
                if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9'))
                    cl_a.push_back(c);
            return std::max(latin_similarity(lat_side, rom), levenshtein_ratio_seq(cl_a, rom));
        }
    }

    // Cross-script: Latin <-> Korean Hangul
    if ((a_lat && !a_ko && b_ko && !b_lat) || (b_lat && !b_ko && a_ko && !a_lat)) {
        const std::string& lat_side = a_lat ? na : nb;
        const std::string& ko_side = a_lat ? nb : na;
        const std::string rom = hangul_to_romaji(ko_side);
        std::string rom_no_eu = rom;
        size_t pos = 0;
        while ((pos = rom_no_eu.find("eu", pos)) != std::string::npos)
            rom_no_eu.erase(pos, 2);
        const float s1 = latin_similarity(lat_side, rom);
        const float s2 = rom_no_eu.empty() ? 0.0f : (latin_similarity(lat_side, rom_no_eu) - 0.03f);
        return std::max(s1, s2);
    }

    // Japanese
    if (lang == "ja" || a_kana || b_kana) {
        if (is_ja_exact_reading_match(na, nb))
            return 1.0f;
        const auto ha = ja_primary_hira(na);
        const auto hb = ja_primary_hira(nb);
        const float ks = levenshtein_ratio_seq(ha, hb);
        const float rs = levenshtein_ratio_seq(hira_to_romaji(ha), hira_to_romaji(hb));
        const float raw = levenshtein_ratio_seq(to_hiragana_cps(na, true), to_hiragana_cps(nb, true));
        return std::max({ks, rs, raw});
    }

    // Korean
    if (lang == "ko" || (a_ko && b_ko)) {
        const float exact = levenshtein_ratio_seq(hangul_to_jamo(na, false), hangul_to_jamo(nb, false));
        const float folded = levenshtein_ratio_seq(hangul_to_jamo(na, true), hangul_to_jamo(nb, true));
        return std::max(0.0f, std::min(1.0f, 0.65f * exact + 0.35f * folded));
    }

    // Chinese
    if (lang == "zh" || (a_han && b_han)) {
        const float cs = levenshtein_ratio_utf8(na, nb);
        const std::string pa0 = chinese_to_pinyin(na, false), pb0 = chinese_to_pinyin(nb, false);
        const std::string pa1 = chinese_to_pinyin(na, true), pb1 = chinese_to_pinyin(nb, true);
        if (!pa0.empty() && !pb0.empty()) {
            const float pp = levenshtein_ratio_seq(pa0, pb0);
            const float pt = levenshtein_ratio_seq(pa1, pb1);
            return std::max(cs, 0.55f * pp + 0.25f * pt + 0.20f * cs);
        }
        return cs;
    }

    // Vietnamese (with pure-ASCII English code-switch fallback)
    if (lang == "vi" || has_vietnamese_markers(na) || has_vietnamese_markers(nb)) {
        const float vi_s = vietnamese_similarity(na, nb);
        if (lang == "vi" && is_ascii_str(na) && is_ascii_str(nb))
            return std::max(vi_s, 0.96f * latin_similarity(na, nb));
        return vi_s;
    }

    if (!a_lat && !b_lat) {
        // Pure-digit / phone / formatted code comparison: compare compact alnum digits cleanly
        std::string da, db;
        for (char c : na)
            if (c >= '0' && c <= '9')
                da.push_back(c);
        for (char c : nb)
            if (c >= '0' && c <= '9')
                db.push_back(c);
        if (!da.empty() && !db.empty())
            return levenshtein_ratio_seq(da, db);
        return levenshtein_ratio_utf8(cohere_v2_spotter_impl::casefold_utf8(na), cohere_v2_spotter_impl::casefold_utf8(nb));
    }

    return latin_similarity(na, nb);
}

bool is_common_stopword(const std::string& text, const std::string& language) {
    const std::string lang = normalize_lang(language);
    const auto& vocab = stopwords_for_lang(lang);
    auto strip_edge_nonword = [](const std::string& s) {
        auto sp = decode_utf8_spans(s);
        size_t l = 0, r = sp.size();
        while (l < r && !core_unicode::is_letter(core_unicode::category(sp[l].cp)) &&
               core_unicode::category(sp[l].cp) != core_unicode::CAT_N)
            ++l;
        while (r > l && !core_unicode::is_letter(core_unicode::category(sp[r - 1].cp)) &&
               core_unicode::category(sp[r - 1].cp) != core_unicode::CAT_N)
            --r;
        if (l >= r)
            return std::string();
        return cohere_v2_spotter_impl::casefold_utf8(s.substr(sp[l].b0, sp[r - 1].b1 - sp[l].b0));
    };
    const std::string cleaned = strip_edge_nonword(text);
    if (cleaned.empty())
        return false;
    if (vocab.count(cleaned) > 0)
        return true;
    auto toks = split_ws_tokens(cleaned);
    if (toks.size() <= 1)
        return false;
    int valid_parts = 0;
    for (const auto& tk : toks) {
        const std::string p = strip_edge_nonword(tk.raw);
        if (p.empty())
            continue;
        ++valid_parts;
        if (vocab.count(p) == 0)
            return false;
    }
    return valid_parts > 1;
}

bool is_exact_cjk_reading_homophone(const std::string& a, const std::string& b, const std::string& language) {
    if (a == b || !is_cjk_or_kana_string(a) || !is_cjk_or_kana_string(b))
        return false;
    const std::string lang = normalize_lang(language);
    if (lang == "ja" || has_kana(a) || has_kana(b))
        return is_ja_exact_reading_match(a, b);
    const auto ca = decode_utf8_cps(a);
    const auto cb = decode_utf8_cps(b);
    if (ca.size() < 2 || ca.size() != cb.size())
        return false;
    const std::string pa = chinese_to_pinyin(a, false);
    const std::string pb = chinese_to_pinyin(b, false);
    if (pa.empty() || pa != pb || !is_ascii_str(pa))
        return false;
    for (char c : pa)
        if (!(c >= 'a' && c <= 'z'))
            return false;
    return true;
}

// ---------------------------------------------------------------------------
// Section 3: Full Baseline-Preserving Verified Precision Pipeline
// ---------------------------------------------------------------------------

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
    std::vector<AppliedEdit>* out_edits) {

    if (out_edits)
        out_edits->clear();
    if (collapse_spaces(base_text).empty() || spotter.all_terms.empty())
        return base_text;

    const auto* cf_tbl = spotter.casefold_table.empty() ? nullptr : &spotter.casefold_table;
    const std::string eff_lang = normalize_lang(language.empty() || language == "auto" ? spotter.language : language);
    const bool no_space = is_no_space_lang(eff_lang, base_text);
    const bool is_legacy = (cfg.preset == VerifiedPreset::Legacy);
    const bool is_balanced = (cfg.preset == VerifiedPreset::Balanced);
    static const bool trace_verified = []() {
        const char* e = std::getenv("CRISPASR_COHERE_V2_VERIFIED_TRACE");
        return e && e[0] == '1';
    }();

    // Pre-compiled VerifiedIndex (built once per (spotter, eff_lang), cached thread-safely)
    const auto vindex = get_or_build_verified_index(spotter, eff_lang, cf_tbl);
    const auto& exact_protected = vindex->exact_protected;

    // Resolve display replacement for any SpotterTermRecord
    auto resolve_repl = [&](const cohere_v2_spotter_impl::SpotterTermRecord& rec) -> std::string {
        if ((rec.flags & COHERE_V2_TERM_IS_LOCALIZED) != 0)
            return rec.surface;
        auto it = spotter.localized_for_lang.find(rec.canonical_cf);
        if (it != spotter.localized_for_lang.end() && !it->second.empty())
            return it->second;
        return rec.canonical;
    };

    // 1. Group unrendered CTC spotted hits by resolved display spelling (O(1) via compiled index)
    std::unordered_map<std::string, ActiveCand> active_candidates;
    std::unordered_set<std::string> spotted_canon_keys;

    if (spot_result && spot_result->n_spotted > 0 && spot_result->spotted) {
        for (int i = 0; i < spot_result->n_spotted; ++i) {
            const auto& sh = spot_result->spotted[i];
            if (!sh.canonical || !*sh.canonical)
                continue;
            const std::string canon_str(sh.canonical);
            const std::string surf_str = (sh.surface && *sh.surface) ? std::string(sh.surface) : canon_str;
            const std::string ck = cohere_v2_spotter_impl::casefold_utf8(canon_str, cf_tbl);
            const std::string sk = cohere_v2_spotter_impl::casefold_utf8(surf_str, cf_tbl);
            spotted_canon_keys.insert(ck);

            const cohere_v2_spotter_impl::SpotterTermRecord* matched = nullptr;
            auto itc = vindex->canon_to_all.find(ck);
            if (itc != vindex->canon_to_all.end()) {
                matched = &spotter.all_terms[(size_t)itc->second];
            } else {
                auto its = vindex->surf_to_all.find(sk);
                if (its != vindex->surf_to_all.end())
                    matched = &spotter.all_terms[(size_t)its->second];
            }
            if (!matched)
                continue;
            std::string repl = resolve_repl(*matched);
            if (!matched->canonical.empty() && !repl.empty() && matched->canonical != repl &&
                cohere_v2_spotter_impl::is_orthographic_or_diacritic_variant(matched->canonical, surf_str) &&
                !cohere_v2_spotter_impl::is_orthographic_or_diacritic_variant(repl, surf_str) &&
                is_script_compatible_rescore(matched->canonical, eff_lang)) {
                bool has_latin_ctx = base_text.empty();
                for (unsigned char ch : base_text) {
                    if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z')) {
                        has_latin_ctx = true;
                        break;
                    }
                }
                if ((!no_space || has_latin_ctx) &&
                    multilingual_similarity(matched->canonical, repl, eff_lang) < 0.55f) {
                    repl = matched->canonical;
                }
            }
            if (repl.empty() || !is_script_compatible_rescore(repl, eff_lang))
                continue;

            HitInfo hi{matched->canonical, surf_str, matched->tier, sh.start_frame, sh.end_frame,
                       sh.start_s, sh.end_s, sh.combined_score};
            if (is_already_rendered_at_hit(base_text, base_words, repl, hi, cfg.time_overlap_pad_s, no_space, cf_tbl))
                continue;

            auto& ac = active_candidates[repl];
            if (ac.repl.empty()) {
                ac.repl = repl;
                ac.canonical = matched->canonical;
                ac.tier = matched->tier;
            }
            ac.hits.push_back(std::move(hi));
        }
    }

    // 2a. Channel C (no-space CJK): exact-reading CJK homophones
    std::vector<CjkHomoHit> cjk_homos;
    if (no_space && cfg.allow_exact_cjk_homophone) {
        auto b_spans = decode_utf8_spans(base_text);
        const int n_cp = (int)b_spans.size();
        std::unordered_set<std::string> seen_repls;
        for (const auto& rec : spotter.all_terms) {
            if ((rec.flags & (COHERE_V2_TERM_IS_ALIAS | COHERE_V2_TERM_IS_ORTHO_VARIANT)) != 0)
                continue;
            const std::string repl = resolve_repl(rec);
            if (repl.empty() || !seen_repls.insert(repl).second || !is_cjk_or_kana_string(repl))
                continue;
            if (!is_script_compatible_rescore(repl, eff_lang))
                continue;
            const int rlen = (int)decode_utf8_cps(repl).size();
            const bool is_sp = spotted_canon_keys.count(rec.canonical_cf) > 0 ||
                               spotted_canon_keys.count(cohere_v2_spotter_impl::casefold_utf8(repl, cf_tbl)) > 0;
            if (rlen < cfg.cjk_homophone_min_chars && !is_sp)
                continue;

            std::set<int> wset;
            for (int w : {rlen - 1, rlen, rlen + 1})
                if (w >= 2 && w <= n_cp)
                    wset.insert(w);
            if (eff_lang == "ja" || has_kana(base_text)) {
                const int hlen = (int)ja_primary_hira(repl).size();
                if (hlen >= 3) {
                    const int lo_w = std::max(2, std::min(rlen - 1, (hlen + 1) / 2));
                    for (int w = lo_w; w < std::min(rlen + 2, lo_w + 4); ++w)
                        if (w <= n_cp)
                            wset.insert(w);
                    for (int w : {hlen - 1, hlen, hlen + 1})
                        if (w >= 2 && w <= 16 && w <= n_cp)
                            wset.insert(w);
                }
            }

            for (int wlen : wset) {
                for (int s_i = 0; s_i + wlen <= n_cp; ++s_i) {
                    const size_t b0 = b_spans[(size_t)s_i].b0;
                    const size_t b1 = b_spans[(size_t)(s_i + wlen - 1)].b1;
                    const std::string sub = base_text.substr(b0, b1 - b0);
                    if (sub == repl || has_nospace_skip_char(sub))
                        continue;
                    const uint32_t first_cp = b_spans[(size_t)s_i].cp;
                    const uint32_t last_cp = b_spans[(size_t)(s_i + wlen - 1)].cp;
                    const auto r_cps = decode_utf8_cps(repl);
                    if (is_cjk_edge_particle(first_cp) && first_cp != r_cps.front())
                        continue;
                    if (is_cjk_edge_particle(last_cp) && last_cp != r_cps.back())
                        continue;
                    if (is_exact_cjk_reading_homophone(sub, repl, eff_lang)) {
                        cjk_homos.push_back({b0, b1, sub, repl, rec.canonical, rec.tier});
                        auto& ac = active_candidates[repl];
                        if (ac.repl.empty()) {
                            ac.repl = repl;
                            ac.canonical = rec.canonical;
                            ac.tier = rec.tier;
                        }
                    }
                }
            }
        }
    }

    // 2b. Channel C (spaced languages): pre-compiled multi-token orthographic + phonetic + structured ITN retrieval
    std::vector<VerifiedProposal> proposals;
    if (!no_space && cfg.allow_text_phonetic_retrieval) {
        auto raw_toks = split_ws_tokens(base_text);
        auto aligned_w = align_tokens_to_words(raw_toks, base_words, cf_tbl);
        const size_t n_tok = raw_toks.size();
        const auto& entries = vindex->entries;
        const size_t n_entries = entries.size();

        // Precompute per-token normalized forms & O(1) prefix clue flags for 1..14 token structured scanning
        std::vector<std::string> tok_norm(n_tok);
        std::vector<std::string> tok_low(n_tok);
        std::vector<uint8_t> tok_is_dt_clue(n_tok, 0);
        std::vector<uint8_t> tok_is_em_clue(n_tok, 0);
        std::vector<uint8_t> tok_is_pa_clue(n_tok, 0);
        std::vector<uint8_t> tok_is_dig_clue(n_tok, 0);
        std::vector<uint8_t> tok_is_amt_clue(n_tok, 0);
        for (size_t k = 0; k < n_tok; ++k) {
            tok_norm[k] = norm_word_alnum(raw_toks[k].raw, cf_tbl);
            tok_low[k] = cohere_v2_itn::detail::to_lower_ascii(raw_toks[k].raw);
            const std::string& tl = tok_low[k];
            const std::string cl = cohere_v2_itn::detail::strip_edge_punct(tl);
            int dummy_m = 0;
            if (cohere_v2_itn::detail::month_map().count(cl) || cohere_v2_itn::detail::weekday_map().count(cl) ||
                cohere_v2_itn::detail::parse_meridiem(tl, dummy_m) || tl.find(':') != std::string::npos ||
                tl.find('/') != std::string::npos) {
                tok_is_dt_clue[k] = 1;
            }
            if (tl.find('@') != std::string::npos || cl == "at" || cl == "dot" || cl == "underscore" ||
                (cl.find('.') != std::string::npos && cl.size() >= 4)) {
                tok_is_em_clue[k] = 1;
            }
            if (cohere_v2_itn::detail::us_state_name_to_abbrev().count(cl) ||
                cohere_v2_itn::detail::street_full_to_canon().count(cl) ||
                (cl.size() == 2 && cohere_v2_itn::detail::us_state_abbrev_to_name().count(
                                       cohere_v2_itn::detail::to_upper_ascii(cl))) ||
                (cl == "new" || cl == "north" || cl == "south" || cl == "west" || cl == "rhode")) {
                tok_is_pa_clue[k] = 1;
            }
            int dv = 0;
            bool dord = false;
            bool has_digit_c = false;
            for (char c : cl)
                if (c >= '0' && c <= '9')
                    has_digit_c = true;
            if (has_digit_c || cohere_v2_itn::detail::parse_small_number_word(cl, dv, dord, true))
                tok_is_dig_clue[k] = 1;
            if (tl.find('$') != std::string::npos || cl == "cent" || cl == "cents" || cl == "dollar" ||
                cl == "dollars" || cl == "ms" || cl == "millisecond" || cl == "milliseconds" ||
                cl == "gb" || cl == "gigabyte" || cl == "gigabytes" || cl == "mb" || cl == "megabyte" ||
                cl == "megabytes" || cl == "psi" || cl == "units" || cl == "percent" || tl.find('%') != std::string::npos) {
                tok_is_amt_clue[k] = 1;
            }
        }

        const bool has_any_struct = !is_legacy &&
            (!vindex->struct_datetime.empty() || !vindex->struct_email_url.empty() ||
             !vindex->struct_place_addr.empty() || !vindex->struct_digits.empty() ||
             !vindex->struct_amount.empty() || !vindex->struct_alnum_code.empty());
        const size_t max_struct_w = has_any_struct ? 18 : 4;
        const size_t max_lex_w = is_legacy ? 4 : 5;

        std::vector<uint32_t> seen_gen(n_entries, 0);
        uint32_t cur_gen = 0;
        std::vector<uint32_t> cand_eids;
        cand_eids.reserve(128);

        for (size_t i = 0; i < n_tok; ++i) {
            const size_t max_j = std::min(n_tok, i + std::max(max_lex_w, max_struct_w));
            bool has_dt = false, has_em = false, has_pa = false, has_amt = false;
            bool all_dig = true;
            for (size_t j = i + 1; j <= max_j; ++j) {
                const size_t n_span_w = j - i;
                has_dt = has_dt || (tok_is_dt_clue[j - 1] != 0);
                has_em = has_em || (tok_is_em_clue[j - 1] != 0);
                has_pa = has_pa || (tok_is_pa_clue[j - 1] != 0);
                has_amt = has_amt || (tok_is_amt_clue[j - 1] != 0);
                all_dig = all_dig && (tok_is_dig_clue[j - 1] != 0 || tok_low[j - 1] == "dash" || tok_low[j - 1] == "hyphen");

                const bool want_lex = (n_span_w <= max_lex_w);
                const bool want_struct = has_any_struct && (
                    (has_dt && !vindex->struct_datetime.empty()) ||
                    (has_em && !vindex->struct_email_url.empty()) ||
                    (has_pa && n_span_w >= 2 && !vindex->struct_place_addr.empty()) ||
                    (all_dig && !vindex->struct_digits.empty()) ||
                    (has_amt && n_span_w <= 6 && !vindex->struct_amount.empty()) ||
                    (n_span_w <= 6 && !vindex->struct_alnum_code.empty()));
                if (!want_lex && !want_struct)
                    continue;

                const std::string raw_span = base_text.substr(raw_toks[i].b0, raw_toks[j - 1].b1 - raw_toks[i].b0);
                size_t s_byte = 0, e_byte = 0;
                std::string core;
                strip_span_punctuation(raw_span, raw_toks[i].b0, s_byte, e_byte, core, &base_text);
                if (core.empty() || exact_protected.count(core) > 0)
                    continue;
                std::string c_stem, c_suffix;
                strip_optional_suffix(core, eff_lang, c_stem, c_suffix);
                if (c_stem.empty() || exact_protected.count(c_stem) > 0)
                    continue;
                if (is_common_stopword(c_stem, eff_lang))
                    continue;

                int sf = -1, ef = -1;
                float t0 = 0.0f, t1 = 0.0f;
                bool has_time = false;
                bool time_computed = false;
                auto ensure_time = [&]() {
                    if (!time_computed) {
                        span_frames_from_aligned_range(aligned_w, i, j, sf, ef, t0, t1, has_time);
                        time_computed = true;
                    }
                };

                // --- Structured ITN / Anchored Structured Retrieval (1..14 tokens) ---
                if (want_struct) {
                    const bool edge_stop_l = (n_span_w >= 2 && is_common_stopword(tok_norm[i], eff_lang) &&
                                              tok_low[i] != "i" && tok_low[i] != "a" && tok_low[i] != "d");
                    const bool edge_stop_r = (n_span_w >= 2 && is_common_stopword(tok_norm[j - 1], eff_lang) &&
                                              tok_low[j - 1] != "am" && tok_low[j - 1] != "pm" &&
                                              tok_low[j - 1] != "in" && tok_low[j - 1] != "or" &&
                                              tok_low[j - 1] != "me" && tok_low[j - 1] != "ok");
                    auto try_struct_list = [&](const std::vector<uint32_t>& eids) {
                        for (uint32_t eid : eids) {
                            const auto& di = entries[eid];
                            if ((int)n_span_w < di.min_span_w || (int)n_span_w > di.max_span_w)
                                continue;
                            if (core == di.repl || creates_dup_neighbor(base_text, s_byte, e_byte, di.repl))
                                continue;
                            if (di.struct_kind != cohere_v2_itn::StructuredKind::EmailUrl &&
                                di.struct_kind != cohere_v2_itn::StructuredKind::AlnumCode &&
                                (edge_stop_l || edge_stop_r))
                                continue;
                            const auto sm = cohere_v2_itn::match_structured_span(core, di.repl, eff_lang);
                            if (sm.exact_equivalent) {
                                ensure_time();
                                proposals.push_back({s_byte, e_byte, core, di.repl, di.canonical, di.tier,
                                                     1.0f, sf, ef, false, false, false, false, -1e9f, false,
                                                     true, false, sm.matched_anchors});
                            } else if (sm.anchored_match) {
                                const float s_sim = multilingual_similarity(sm.norm_base, sm.norm_cand, eff_lang);
                                const float min_st_sim = (sm.matched_anchors >= 2) ? 0.65f : 0.72f;
                                if (s_sim >= min_st_sim) {
                                    ensure_time();
                                    proposals.push_back({s_byte, e_byte, core, di.repl, di.canonical, di.tier,
                                                         s_sim, sf, ef, false, false, false, false, -1e9f, false,
                                                         false, true, sm.matched_anchors});
                                    auto& ac = active_candidates[di.repl];
                                    if (ac.repl.empty()) {
                                        ac.repl = di.repl;
                                        ac.canonical = di.canonical;
                                        ac.tier = di.tier;
                                    }
                                    if (has_time) {
                                        ac.hits.push_back({di.canonical, di.repl, di.tier,
                                                           sf >= 0 ? sf : (int)(t0 / kEncoderFrameS),
                                                           ef >= 0 ? ef : std::max((int)(t0 / kEncoderFrameS) + 1, (int)(t1 / kEncoderFrameS) + 1),
                                                           t0, t1, -100.0f + s_sim});
                                    }
                                }
                            }
                        }
                    };
                    if (has_dt && !vindex->struct_datetime.empty())
                        try_struct_list(vindex->struct_datetime);
                    if (has_em && !vindex->struct_email_url.empty())
                        try_struct_list(vindex->struct_email_url);
                    if (has_pa && n_span_w >= 2 && !vindex->struct_place_addr.empty())
                        try_struct_list(vindex->struct_place_addr);
                    if (all_dig && !vindex->struct_digits.empty())
                        try_struct_list(vindex->struct_digits);
                    if (has_amt && n_span_w <= 6 && !vindex->struct_amount.empty())
                        try_struct_list(vindex->struct_amount);
                    if (n_span_w <= 6 && !vindex->struct_alnum_code.empty())
                        try_struct_list(vindex->struct_alnum_code);
                }

                if (!want_lex)
                    continue;

                const auto c_cc = extract_compact_cps(c_stem, cf_tbl);
                const int c_len = (int)c_cc.size();
                if (c_len < 2)
                    continue;
                const uint64_t c_mask = ascii_char_mask(c_cc);
                std::vector<uint32_t> c_sorted = c_cc;
                std::sort(c_sorted.begin(), c_sorted.end());
                c_sorted.erase(std::unique(c_sorted.begin(), c_sorted.end()), c_sorted.end());

                // Build bounded candidate set via pre-compiled inverted index (no 1,500 cap!)
                cand_eids.clear();
                ++cur_gen;
                if (cur_gen == 0) {
                    std::fill(seen_gen.begin(), seen_gen.end(), 0);
                    cur_gen = 1;
                }
                auto add_cand = [&](uint32_t eid) {
                    if (eid < n_entries && seen_gen[eid] != cur_gen) {
                        seen_gen[eid] = cur_gen;
                        cand_eids.push_back(eid);
                    }
                };

                if (n_entries <= 192) {
                    for (uint32_t eid = 0; eid < (uint32_t)n_entries; ++eid)
                        cand_eids.push_back(eid);
                } else {
                    const std::string c_ck = compact_alnum_ascii_key(c_stem);
                    auto ito = vindex->exact_ortho_map.find(c_ck);
                    if (ito != vindex->exact_ortho_map.end())
                        for (uint32_t eid : ito->second) add_cand(eid);
                    if (!c_suffix.empty()) {
                        const std::string f_ck = compact_alnum_ascii_key(core);
                        auto ito2 = vindex->exact_ortho_map.find(f_ck);
                        if (ito2 != vindex->exact_ortho_map.end())
                            for (uint32_t eid : ito2->second) add_cand(eid);
                    }
                    const std::string c_pk = latin_phonetic_key(c_stem, false);
                    auto itp = vindex->phonetic_map.find(c_pk);
                    if (itp != vindex->phonetic_map.end())
                        for (uint32_t eid : itp->second) add_cand(eid);
                    for (size_t k = i; k < j; ++k) {
                        if (tok_norm[k].size() >= 2 && !is_common_stopword(tok_norm[k], eff_lang)) {
                            auto ita = vindex->anchor_postings.find(tok_norm[k]);
                            if (ita != vindex->anchor_postings.end() && ita->second.size() <= 128)
                                for (uint32_t eid : ita->second) add_cand(eid);
                        }
                    }
                    // Pick up to 4 rarest char bigrams from c_cc for fuzzy single-word & OOV recall
                    std::vector<std::pair<size_t, uint32_t>> bgs;
                    for (size_t k = 0; k + 1 < c_cc.size(); ++k) {
                        const uint32_t bg = ((c_cc[k] & 0xFFFFu) << 16) | (c_cc[k + 1] & 0xFFFFu);
                        auto itb = vindex->bigram_postings.find(bg);
                        if (itb != vindex->bigram_postings.end() && itb->second.size() <= 450)
                            bgs.push_back({itb->second.size(), bg});
                    }
                    std::sort(bgs.begin(), bgs.end());
                    const size_t n_bg_probe = std::min<size_t>(bgs.size(), 4);
                    for (size_t b = 0; b < n_bg_probe && cand_eids.size() < 256; ++b) {
                        const auto& post = vindex->bigram_postings.at(bgs[b].second);
                        for (uint32_t eid : post) {
                            add_cand(eid);
                            if (cand_eids.size() >= 256)
                                break;
                        }
                    }
                }

                std::vector<std::string> span_nwords;
                if (n_span_w >= 2) {
                    span_nwords.reserve(n_span_w);
                    for (size_t k = i; k < j; ++k)
                        if (!tok_norm[k].empty())
                            span_nwords.push_back(tok_norm[k]);
                }

                // Track best exact_ortho AND best non-ortho phonetic match separately so a
                // non-distinctive exact_ortho ("brand"->"Brand") never suppresses a phonetic match ("brand"->"Brent")!
                struct SpanWinner {
                    bool found = false;
                    float sim = -1.0f;
                    bool exact_ortho = false;
                    int anchors = 0;
                    const CompiledDeckEntry* item = nullptr;
                    std::string repl_suf;
                };
                SpanWinner best_ortho_w, best_phon_w;

                for (uint32_t eid : cand_eids) {
                    const auto& di = entries[eid];
                    if (std::abs((int)n_span_w - di.n_words) > 2)
                        continue;
                    if ((int)n_span_w > di.n_words + 1 && di.n_words > 1)
                        continue;
                    if (c_len < (int)(di.compact_len * 0.52f) || c_len > (int)(di.compact_len * 1.90f) + 1)
                        continue;

                    // Fast overlap check
                    const int need_ov = std::min({2, di.compact_len, c_len});
                    if (c_mask != 0 && di.ascii_mask != 0) {
                        uint64_t common_m = c_mask & di.ascii_mask;
                        int pop = 0;
                        while (common_m && pop < need_ov) {
                            common_m &= (common_m - 1);
                            ++pop;
                        }
                        if (pop < need_ov && c_sorted.size() == (size_t)c_len) {
                            // Only skip if all chars are ASCII (non-ASCII checked below)
                            bool all_asc = true;
                            for (uint32_t cp : c_sorted)
                                if (cp >= 0x80) { all_asc = false; break; }
                            if (all_asc)
                                continue;
                        }
                    }
                    int ov = 0;
                    size_t pa = 0, pb = 0;
                    while (pa < c_sorted.size() && pb < di.sorted_cps.size() && ov < need_ov) {
                        if (c_sorted[pa] == di.sorted_cps[pb]) { ++ov; ++pa; ++pb; }
                        else if (c_sorted[pa] < di.sorted_cps[pb]) ++pa;
                        else ++pb;
                    }
                    if (ov < need_ov)
                        continue;

                    const bool amp_equiv =
                        !is_legacy && di.repl.find('&') != std::string::npos &&
                        cohere_v2_itn::match_structured_span(core, di.repl, eff_lang).exact_equivalent;
                    if (amp_equiv && !creates_dup_neighbor(base_text, s_byte, e_byte, di.repl)) {
                        ensure_time();
                        proposals.push_back({s_byte, e_byte, core, di.repl, di.canonical, di.tier,
                                             1.0f, sf, ef, false, false, true, false, -1e9f, false,
                                             true, false, std::max(2, di.n_words - 1)});
                        continue;
                    }
                    const bool ortho_full = cohere_v2_spotter_impl::is_orthographic_or_diacritic_variant(di.repl, core);
                    const bool ortho_stem = cohere_v2_spotter_impl::is_orthographic_or_diacritic_variant(di.repl, c_stem);
                    const bool exact_ortho = ortho_full || ortho_stem;
                    bool use_suffix = !c_suffix.empty() && !ortho_full;
                    float sim = 0.0f;
                    std::string repl_suf;
                    int anchors = 0;

                    if (exact_ortho) {
                        const bool ends_suf = !c_suffix.empty() && di.repl.size() >= c_suffix.size() &&
                                              di.repl.compare(di.repl.size() - c_suffix.size(), c_suffix.size(), c_suffix) == 0;
                        repl_suf = di.repl + ((use_suffix && !ends_suf) ? c_suffix : "");
                        if (core == repl_suf || creates_dup_neighbor(base_text, s_byte, e_byte, repl_suf))
                            continue;
                        sim = 1.0f;
                    } else {
                        if (c_len < 4 || di.compact_len < 4)
                            continue;
                        const float sim_stem = multilingual_similarity(c_stem, di.repl, eff_lang);
                        const float sim_full = c_suffix.empty() ? sim_stem : multilingual_similarity(core, di.repl, eff_lang);
                        std::string match_txt;
                        if (!c_suffix.empty() && sim_full >= sim_stem) {
                            sim = sim_full;
                            use_suffix = false;
                            match_txt = core;
                        } else {
                            sim = sim_stem;
                            match_txt = c_stem;
                        }
                        const float min_c_sim = is_legacy ? cfg.text_phonetic_min_sim : 0.70f;
                        if (sim < min_c_sim)
                            continue;
                        if (n_span_w >= 2) {
                            auto parts = split_ws_tokens(match_txt);
                            if (parts.size() >= 2) {
                                const std::string trim_l = match_txt.substr(parts[1].b0);
                                const std::string trim_r = match_txt.substr(0, parts[parts.size() - 2].b1);
                                const float sub_best = std::max(
                                    multilingual_similarity(trim_l, di.repl, eff_lang),
                                    multilingual_similarity(trim_r, di.repl, eff_lang));
                                const bool edge_short_stop =
                                    (parts.front().raw.size() <= 3 && is_common_stopword(parts.front().raw, eff_lang)) ||
                                    (parts.back().raw.size() <= 3 && is_common_stopword(parts.back().raw, eff_lang));
                                const float min_gain = edge_short_stop ? 0.08f : 0.02f;
                                if (sub_best >= sim - min_gain)
                                    continue;
                            }
                            anchors = count_shared_exact_words(span_nwords, di.norm_words, eff_lang, &vindex->word_df);
                        }
                        const bool ends_suf = !c_suffix.empty() && di.repl.size() >= c_suffix.size() &&
                                              di.repl.compare(di.repl.size() - c_suffix.size(), c_suffix.size(), c_suffix) == 0;
                        repl_suf = di.repl + ((use_suffix && !ends_suf) ? c_suffix : "");
                        if (core == repl_suf || creates_dup_neighbor(base_text, s_byte, e_byte, repl_suf))
                            continue;
                    }

                    SpanWinner& slot = exact_ortho ? best_ortho_w : best_phon_w;
                    if (!slot.found || sim > slot.sim) {
                        slot.found = true;
                        slot.sim = sim;
                        slot.exact_ortho = exact_ortho;
                        slot.anchors = anchors;
                        slot.item = &di;
                        slot.repl_suf = std::move(repl_suf);
                    }
                }

                auto emit_winner = [&](const SpanWinner& w, bool allow_prompt_syn) {
                    if (!w.found || !w.item)
                        return;
                    ensure_time();
                    proposals.push_back({s_byte, e_byte, core, w.repl_suf, w.item->canonical, w.item->tier,
                                         w.sim, sf, ef, false, false, w.exact_ortho, false, -1e9f, false,
                                         false, false, w.anchors});
                    if (allow_prompt_syn) {
                        auto& ac = active_candidates[w.item->repl];
                        if (ac.repl.empty()) {
                            ac.repl = w.item->repl;
                            ac.canonical = w.item->canonical;
                            ac.tier = w.item->tier;
                        }
                        if (has_time) {
                            ac.hits.push_back({w.item->canonical, w.item->repl, w.item->tier,
                                               sf >= 0 ? sf : (int)(t0 / kEncoderFrameS),
                                               ef >= 0 ? ef : std::max((int)(t0 / kEncoderFrameS) + 1, (int)(t1 / kEncoderFrameS) + 1),
                                               t0, t1, -100.0f + w.sim});
                        }
                    }
                };
                if (best_ortho_w.found) {
                    // In vp5, pure exact_ortho resolves deterministically without needing a full prompted decode!
                    const bool syn_o = is_legacy && is_distinctive_orthography(core, best_ortho_w.repl_suf);
                    emit_winner(best_ortho_w, syn_o);
                }
                if (best_phon_w.found && (!is_legacy || !best_ortho_w.found)) {
                    emit_winner(best_phon_w, true);
                }
            }
        }
    }

    // 3. Zero-hit / already-rendered fast exit -> 100% bitwise baseline identity!
    if (active_candidates.empty() && proposals.empty())
        return base_text;

    // 4. Channel A: Targeted small-prompt decode P (<= max_prompt_terms, <= max_prompt_tokens)
    struct CandEntry {
        const ActiveCand* ac;
        int prio;
        float score;
    };
    std::vector<CandEntry> ordered_cands;
    ordered_cands.reserve(active_candidates.size());
    for (const auto& kv : active_candidates) {
        const auto& ac = kv.second;
        bool has_real = false;
        float best_real = -1e9f;
        bool has_syn = false;
        float best_syn = -1e9f;
        for (const auto& h : ac.hits) {
            if (h.combined_score > -50.0f) {
                has_real = true;
                best_real = std::max(best_real, h.combined_score);
            } else {
                has_syn = true;
                best_syn = std::max(best_syn, h.combined_score + 100.0f);
            }
        }
        if (has_real)
            ordered_cands.push_back({&ac, 2, best_real});
        else if (has_syn)
            ordered_cands.push_back({&ac, 1, best_syn});
        else
            ordered_cands.push_back({&ac, 1, 0.9f});
    }
    std::sort(ordered_cands.begin(), ordered_cands.end(), [](const CandEntry& a, const CandEntry& b) {
        if (a.prio != b.prio)
            return a.prio > b.prio;
        if (a.score != b.score)
            return a.score > b.score;
        return a.ac->repl < b.ac->repl;
    });

    std::vector<const ActiveCand*> prompted_cands;
    std::string prompt_str;
    int tok_budget = 0;
    for (const auto& ce : ordered_cands) {
        if ((int)prompted_cands.size() >= cfg.max_prompt_terms)
            break;
        const std::string& r = ce.ac->repl;
        if (r.find("<|") != std::string::npos || r.find("|>") != std::string::npos)
            continue;
        const int nt = cb.tokenize_aed ? (int)cb.tokenize_aed(r).size() : 2;
        if (!prompted_cands.empty() && tok_budget + nt > cfg.max_prompt_tokens)
            break;
        prompted_cands.push_back(ce.ac);
        if (!prompt_str.empty())
            prompt_str.push_back(' ');
        prompt_str += r;
        tok_budget += nt;
    }

    // Extract authorized local edits from prompted decode P
    bool ran_prompted_decode = false;
    if (!prompt_str.empty() && cb.run_prompted_decode) {
        ran_prompted_decode = true;
        const std::string prop_text = cb.run_prompted_decode(prompt_str);
        if (!prop_text.empty() && collapse_spaces(prop_text) != collapse_spaces(base_text)) {
            std::unordered_map<std::string, const ActiveCand*> pmap_cf;
            for (const auto* ac : prompted_cands)
                pmap_cf[cohere_v2_spotter_impl::casefold_utf8(ac->repl, cf_tbl)] = ac;

            auto match_cand = [&](const std::string& p_core, std::string& out_suf) -> const ActiveCand* {
                out_suf.clear();
                const std::string p_cf = cohere_v2_spotter_impl::casefold_utf8(p_core, cf_tbl);
                auto it = pmap_cf.find(p_cf);
                if (it != pmap_cf.end())
                    return it->second;
                std::string p_st, p_sf;
                strip_optional_suffix(p_core, eff_lang, p_st, p_sf);
                if (!p_sf.empty()) {
                    auto it2 = pmap_cf.find(cohere_v2_spotter_impl::casefold_utf8(p_st, cf_tbl));
                    if (it2 != pmap_cf.end()) {
                        out_suf = p_sf;
                        return it2->second;
                    }
                }
                for (const auto* ac : prompted_cands) {
                    if (cohere_v2_spotter_impl::is_orthographic_or_diacritic_variant(ac->repl, p_core))
                        return ac;
                }
                return nullptr;
            };

            if (no_space) {
                auto b_sp = decode_utf8_spans(base_text);
                auto p_sp = decode_utf8_spans(prop_text);
                std::vector<uint32_t> b_cps, p_cps;
                b_cps.reserve(b_sp.size());
                p_cps.reserve(p_sp.size());
                for (const auto& s : b_sp) b_cps.push_back(s.cp);
                for (const auto& s : p_sp) p_cps.push_back(s.cp);
                auto ops = align_seq(b_cps, p_cps);
                auto wspans = build_nospace_word_spans(base_text, base_words);
                auto prot_ranges = find_exact_protected_ranges(base_text, exact_protected);

                size_t idx = 0;
                while (idx < ops.size()) {
                    if (ops[idx].kind == 0) {
                        ++idx;
                        continue;
                    }
                    size_t end_i = idx;
                    while (end_i < ops.size() && ops[end_i].kind != 0)
                        ++end_i;
                    int b0_i = -1, b1_i = -1, p0_i = -1, p1_i = -1;
                    for (size_t k = idx; k < end_i; ++k) {
                        if (ops[k].r >= 0) {
                            if (b0_i < 0) b0_i = ops[k].r;
                            b1_i = ops[k].r;
                        }
                        if (ops[k].h >= 0) {
                            if (p0_i < 0) p0_i = ops[k].h;
                            p1_i = ops[k].h;
                        }
                    }
                    idx = end_i;
                    if (b0_i < 0 || p0_i < 0)
                        continue;
                    size_t s_byte = b_sp[(size_t)b0_i].b0;
                    size_t e_byte = b_sp[(size_t)b1_i].b1;
                    std::string b_seg = base_text.substr(s_byte, e_byte - s_byte);
                    std::string p_seg = prop_text.substr(p_sp[(size_t)p0_i].b0, p_sp[(size_t)p1_i].b1 - p_sp[(size_t)p0_i].b0);
                    std::string suf;
                    const ActiveCand* mc = match_cand(p_seg, suf);
                    if (!mc) {
                        // Allow 1-2 char window expansion when diff hunk cuts slightly inside a kanji name
                        const int win_lo = std::max(0, p0_i - 2);
                        const int win_hi = std::min((int)p_sp.size() - 1, p1_i + 2);
                        const size_t wb0 = p_sp[(size_t)win_lo].b0;
                        const size_t wb1 = p_sp[(size_t)win_hi].b1;
                        const std::string p_win = prop_text.substr(wb0, wb1 - wb0);
                        for (const auto* ac : prompted_cands) {
                            const size_t rel_pos = p_win.find(ac->repl);
                            if (rel_pos != std::string::npos) {
                                const size_t abs_p0 = wb0 + rel_pos;
                                const size_t abs_p1 = abs_p0 + ac->repl.size();
                                const size_t pre_b = (p_sp[(size_t)p0_i].b0 > abs_p0) ? (p_sp[(size_t)p0_i].b0 - abs_p0) : 0;
                                const size_t suf_b = (abs_p1 > p_sp[(size_t)p1_i].b1) ? (abs_p1 - p_sp[(size_t)p1_i].b1) : 0;
                                if (s_byte >= pre_b && e_byte + suf_b <= base_text.size() &&
                                    base_text.compare(s_byte - pre_b, pre_b, prop_text, abs_p0, pre_b) == 0 &&
                                    base_text.compare(e_byte, suf_b, prop_text, p_sp[(size_t)p1_i].b1, suf_b) == 0) {
                                    s_byte -= pre_b;
                                    e_byte += suf_b;
                                    b_seg = base_text.substr(s_byte, e_byte - s_byte);
                                    mc = ac;
                                    break;
                                }
                            }
                        }
                    }
                    if (!mc || b_seg.empty() || has_nospace_skip_char(b_seg))
                        continue;
                    const std::string& repl = mc->repl;
                    if (b_seg == repl || exact_protected.count(b_seg) > 0)
                        continue;
                    auto bc = decode_utf8_cps(b_seg);
                    auto rc = decode_utf8_cps(repl);
                    if (is_cjk_edge_particle(bc.front()) && bc.front() != rc.front())
                        continue;
                    if (is_cjk_edge_particle(bc.back()) && bc.back() != rc.back())
                        continue;
                    if (dangling_cjk_edge(base_text, s_byte, e_byte, b_seg, repl))
                        continue;
                    bool prot_hit = false;
                    for (const auto& pr : prot_ranges) {
                        if (s_byte < pr.b1 && e_byte > pr.b0 && (pr.val == repl || (s_byte >= pr.b0 && e_byte <= pr.b1))) {
                            prot_hit = true;
                            break;
                        }
                    }
                    if (prot_hit)
                        continue;
                    std::vector<const WordStamp*> mws;
                    for (const auto& ws : wspans)
                        if (ws.b1 > s_byte && ws.b0 < e_byte)
                            mws.push_back(ws.wt);
                    int sf = -1, ef = -1;
                    float t0 = 0.0f, t1 = 0.0f;
                    bool has_time = false;
                    span_frames_from_words(mws, sf, ef, t0, t1, has_time);
                    const bool exact_homo = is_exact_cjk_reading_homophone(b_seg, repl, eff_lang);
                    const HitInfo* bh = span_overlaps_hit(has_time, t0, t1, mc->hits, cfg.time_overlap_pad_s);
                    if (!mc->hits.empty() && !bh && !exact_homo)
                        continue;
                    if (sf < 0 && bh) {
                        sf = bh->start_frame;
                        ef = bh->end_frame;
                    }
                    const float sim = multilingual_similarity(b_seg, repl, eff_lang);
                    const bool real_ctc = bh != nullptr && bh->combined_score > -50.0f;
                    proposals.push_back({s_byte, e_byte, b_seg, repl, mc->canonical, mc->tier, sim, sf, ef,
                                         true, real_ctc, cohere_v2_spotter_impl::is_orthographic_or_diacritic_variant(repl, b_seg),
                                         exact_homo, real_ctc ? bh->combined_score : -1e9f, real_ctc});
                }
            } else {
                auto b_toks = split_ws_tokens(base_text);
                auto p_toks = split_ws_tokens(prop_text);
                if (!b_toks.empty() && !p_toks.empty()) {
                    std::vector<std::string> b_norm, p_norm;
                    b_norm.reserve(b_toks.size());
                    p_norm.reserve(p_toks.size());
                    for (const auto& t : b_toks) b_norm.push_back(norm_word_alnum_apos(t.raw, cf_tbl));
                    for (const auto& t : p_toks) p_norm.push_back(norm_word_alnum_apos(t.raw, cf_tbl));
                    auto ops = align_seq(b_norm, p_norm);
                    auto aligned_w = align_tokens_to_words(b_toks, base_words, cf_tbl);

                    auto op_exact_eq = [&](const AlignOp& op) -> bool {
                        if (op.kind != 0 || op.r < 0 || op.h < 0)
                            return false;
                        size_t bs, be, ps, pe;
                        std::string bc, pc;
                        strip_span_punctuation(b_toks[(size_t)op.r].raw, b_toks[(size_t)op.r].b0, bs, be, bc);
                        strip_span_punctuation(p_toks[(size_t)op.h].raw, p_toks[(size_t)op.h].b0, ps, pe, pc);
                        return bc == pc;
                    };

                    size_t idx = 0;
                    while (idx < ops.size()) {
                        if (op_exact_eq(ops[idx])) {
                            ++idx;
                            continue;
                        }
                        size_t end_i = idx;
                        while (end_i < ops.size() && !op_exact_eq(ops[end_i]))
                            ++end_i;
                        std::vector<int> bi, pi;
                        for (size_t k = idx; k < end_i; ++k) {
                            if (ops[k].r >= 0) bi.push_back(ops[k].r);
                            if (ops[k].h >= 0) pi.push_back(ops[k].h);
                        }
                        idx = end_i;
                        const size_t max_hunk = is_legacy ? 6 : 16;
                        if (bi.empty() || pi.empty() || bi.size() > max_hunk || pi.size() > max_hunk)
                            continue;

                        int b_lo = bi.front(), b_hi = bi.back();
                        int p_lo = pi.front(), p_hi = pi.back();

                        auto make_cores = [&](int bl, int bh, int pl, int ph, size_t& sb, size_t& eb,
                                              std::string& bc, std::string& pc) {
                            const std::string br = base_text.substr(b_toks[(size_t)bl].b0,
                                                                    b_toks[(size_t)bh].b1 - b_toks[(size_t)bl].b0);
                            const std::string pr = prop_text.substr(p_toks[(size_t)pl].b0,
                                                                    p_toks[(size_t)ph].b1 - p_toks[(size_t)pl].b0);
                            size_t ps_t = 0, pe_t = 0;
                            strip_span_punctuation(br, b_toks[(size_t)bl].b0, sb, eb, bc, &base_text);
                            strip_span_punctuation(pr, p_toks[(size_t)pl].b0, ps_t, pe_t, pc, &prop_text);
                        };

                        size_t s_byte = 0, e_byte = 0;
                        std::string b_core, p_core;
                        make_cores(b_lo, b_hi, p_lo, p_hi, s_byte, e_byte, b_core, p_core);
                        if (b_core.empty() || p_core.empty() || b_core == p_core)
                            continue;

                        std::string suf;
                        const ActiveCand* mc = match_cand(p_core, suf);

                        // Multi-word spaced hunk expansion (fixes Channel A dropping partial-match multi-word
                        // prompted fixes like "Orion Shildneck"->"Orion Schildknecht", "Anovis Bio"->"Annovis Bio",
                        // "Emmanuel Fry"->"Emmanuel Frye", "November 3rd at 3 p.m."->"November 3 at 3 PM"!)
                        if (!mc && !is_legacy) {
                            // Map each op index around [hunk_start..end_i) to expand symmetrically across op_exact_eq neighbors
                            const size_t h_start = idx - (end_i - (end_i - (bi.empty() ? 0 : 1)));
                            (void)h_start;
                            const int n_bt = (int)b_toks.size();
                            const int n_pt = (int)p_toks.size();
                            for (const auto* ac : prompted_cands) {
                                const int r_w = (int)split_ws_tokens(ac->repl).size();
                                if (r_w < 2 || r_w > 16)
                                    continue;
                                const int cur_pw = p_hi - p_lo + 1;
                                if (cur_pw >= r_w)
                                    continue;
                                // Try all contiguous r_w-token windows in prop_text that contain [p_lo..p_hi]
                                const int min_pl = std::max(0, p_hi - r_w + 1);
                                const int max_pl = std::min(p_lo, n_pt - r_w);
                                bool expanded_ok = false;
                                for (int cand_pl = min_pl; cand_pl <= max_pl; ++cand_pl) {
                                    const int cand_ph = cand_pl + r_w - 1;
                                    const int add_l = p_lo - cand_pl;
                                    const int add_r = cand_ph - p_hi;
                                    const int cand_bl = b_lo - add_l;
                                    const int cand_bh = b_hi + add_r;
                                    if (cand_bl < 0 || cand_bh >= n_bt)
                                        continue;
                                    // Verify every added neighbor token actually matches between base_text and prop_text
                                    bool eq_ok = true;
                                    for (int dl = 1; dl <= add_l; ++dl) {
                                        if (b_norm[(size_t)(b_lo - dl)] != p_norm[(size_t)(p_lo - dl)]) {
                                            eq_ok = false;
                                            break;
                                        }
                                    }
                                    for (int dr = 1; eq_ok && dr <= add_r; ++dr) {
                                        if (b_norm[(size_t)(b_hi + dr)] != p_norm[(size_t)(p_hi + dr)]) {
                                            eq_ok = false;
                                            break;
                                        }
                                    }
                                    if (!eq_ok)
                                        continue;
                                    size_t eb_s = 0, eb_e = 0;
                                    std::string eb_c, ep_c;
                                    make_cores(cand_bl, cand_bh, cand_pl, cand_ph, eb_s, eb_e, eb_c, ep_c);
                                    std::string e_suf;
                                    const ActiveCand* emc = match_cand(ep_c, e_suf);
                                    if (emc == ac && !eb_c.empty() && eb_c != ep_c) {
                                        b_lo = cand_bl;
                                        b_hi = cand_bh;
                                        p_lo = cand_pl;
                                        p_hi = cand_ph;
                                        s_byte = eb_s;
                                        e_byte = eb_e;
                                        b_core = std::move(eb_c);
                                        p_core = std::move(ep_c);
                                        suf = std::move(e_suf);
                                        mc = emc;
                                        expanded_ok = true;
                                        break;
                                    }
                                }
                                if (expanded_ok)
                                    break;
                            }
                        }
                        if (!mc)
                            continue;
                        const std::string repl = mc->repl + suf;
                        if (b_core == repl)
                            continue;
                        std::string b_stem, b_suf;
                        strip_optional_suffix(b_core, eff_lang, b_stem, b_suf);
                        if (exact_protected.count(b_core) > 0 || exact_protected.count(b_stem) > 0)
                            continue;
                        if (is_common_stopword(b_stem, eff_lang))
                            continue;
                        if (creates_dup_neighbor(base_text, s_byte, e_byte, repl))
                            continue;

                        int sf = -1, ef = -1;
                        float t0 = 0.0f, t1 = 0.0f;
                        bool has_time = false;
                        span_frames_from_aligned_range(aligned_w, (size_t)b_lo, (size_t)(b_hi + 1), sf, ef, t0, t1, has_time);
                        const HitInfo* bh = span_overlaps_hit(has_time, t0, t1, mc->hits, cfg.time_overlap_pad_s);
                        if (!mc->hits.empty() && !bh)
                            continue;
                        if (sf < 0 && bh) {
                            sf = bh->start_frame;
                            ef = bh->end_frame;
                        }
                        float sim = std::max(
                            multilingual_similarity(b_stem, mc->repl, eff_lang),
                            multilingual_similarity(b_core, mc->repl, eff_lang));
                        bool is_equiv = false;
                        bool is_anch_s = false;
                        int n_anch = 0;
                        if (!is_legacy) {
                            const auto sm = cohere_v2_itn::match_structured_span(b_core, repl, eff_lang);
                            if (sm.exact_equivalent) {
                                is_equiv = true;
                                sim = 1.0f;
                                n_anch = sm.matched_anchors;
                            } else if (sm.anchored_match) {
                                is_anch_s = true;
                                sim = std::max(sim, multilingual_similarity(sm.norm_base, sm.norm_cand, eff_lang));
                                n_anch = sm.matched_anchors;
                            } else if (b_hi > b_lo) {
                                std::vector<std::string> bw_v, rw_v;
                                for (int k = b_lo; k <= b_hi; ++k)
                                    bw_v.push_back(norm_word_alnum(b_toks[(size_t)k].raw, cf_tbl));
                                for (const auto& wt : split_ws_tokens(mc->repl))
                                    rw_v.push_back(norm_word_alnum(wt.raw, cf_tbl));
                                n_anch = count_shared_exact_words(bw_v, rw_v, eff_lang, &vindex->word_df);
                            }
                        }
                        const bool real_ctc = bh != nullptr && bh->combined_score > -50.0f;
                        proposals.push_back({s_byte, e_byte, b_core, repl, mc->canonical, mc->tier, sim, sf, ef,
                                             true, real_ctc,
                                             cohere_v2_spotter_impl::is_orthographic_or_diacritic_variant(mc->repl, b_stem) ||
                                                 cohere_v2_spotter_impl::is_orthographic_or_diacritic_variant(mc->repl, b_core),
                                             false, real_ctc ? bh->combined_score : -1e9f, real_ctc,
                                             is_equiv, is_anch_s, n_anch});
                    }
                }
            }
        }
    }

    // 5. Channel B: Direct CTC-localized & exact CJK homophone proposals
    if (no_space) {
        auto wspans = build_nospace_word_spans(base_text, base_words);
        auto prot_ranges = find_exact_protected_ranges(base_text, exact_protected);
        for (const auto& ch : cjk_homos) {
            if (ch.orig == ch.repl || exact_protected.count(ch.orig) > 0)
                continue;
            if (dangling_cjk_edge(base_text, ch.b0, ch.b1, ch.orig, ch.repl))
                continue;
            bool prot_hit = false;
            for (const auto& pr : prot_ranges) {
                if (ch.b0 < pr.b1 && ch.b1 > pr.b0 && (pr.val == ch.repl || (ch.b0 >= pr.b0 && ch.b1 <= pr.b1))) {
                    prot_hit = true;
                    break;
                }
            }
            if (prot_hit)
                continue;
            std::vector<const WordStamp*> mws;
            for (const auto& ws : wspans)
                if (ws.b1 > ch.b0 && ws.b0 < ch.b1)
                    mws.push_back(ws.wt);
            int sf = -1, ef = -1;
            float t0 = 0.0f, t1 = 0.0f;
            bool has_time = false;
            span_frames_from_words(mws, sf, ef, t0, t1, has_time);
            const HitInfo* bh = nullptr;
            auto it_ac = active_candidates.find(ch.repl);
            if (it_ac != active_candidates.end())
                bh = span_overlaps_hit(has_time, t0, t1, it_ac->second.hits, cfg.time_overlap_pad_s);
            if (sf < 0 && bh) {
                sf = bh->start_frame;
                ef = bh->end_frame;
            }
            const bool real_ctc = bh != nullptr && bh->combined_score > -50.0f;
            proposals.push_back({ch.b0, ch.b1, ch.orig, ch.repl, ch.canonical, ch.tier, 1.0f, sf, ef,
                                 false, real_ctc, false, true, real_ctc ? bh->combined_score : -1e9f, real_ctc});
        }
        if (cfg.allow_direct_ctc_proposals) {
            auto b_sp = decode_utf8_spans(base_text);
            const int n_cp = (int)b_sp.size();
            for (const auto& kv : active_candidates) {
                const auto& ac = kv.second;
                if (ac.hits.empty() || !is_cjk_or_kana_string(ac.repl))
                    continue;
                const int rlen = (int)decode_utf8_cps(ac.repl).size();
                std::set<int> wset;
                for (int w : {rlen - 1, rlen, rlen + 1})
                    if (w >= 2 && w <= n_cp)
                        wset.insert(w);
                if (eff_lang == "ja" || has_kana(base_text)) {
                    const int hlen = (int)ja_primary_hira(ac.repl).size();
                    if (hlen >= 2) {
                        const int lo_w = std::max(2, std::min(rlen - 1, (hlen + 1) / 2));
                        for (int w = lo_w; w < std::min(rlen + 2, lo_w + 4); ++w)
                            if (w <= n_cp)
                                wset.insert(w);
                        for (int w : {hlen - 1, hlen, hlen + 1})
                            if (w >= 2 && w <= 16 && w <= n_cp)
                                wset.insert(w);
                    }
                }
                const auto rc = decode_utf8_cps(ac.repl);
                for (int wlen : wset) {
                    for (int s_i = 0; s_i + wlen <= n_cp; ++s_i) {
                        const size_t b0 = b_sp[(size_t)s_i].b0;
                        const size_t b1 = b_sp[(size_t)(s_i + wlen - 1)].b1;
                        const std::string sub = base_text.substr(b0, b1 - b0);
                        if (sub == ac.repl || has_nospace_skip_char(sub) || exact_protected.count(sub) > 0)
                            continue;
                        if (is_cjk_edge_particle(b_sp[(size_t)s_i].cp) && b_sp[(size_t)s_i].cp != rc.front())
                            continue;
                        if (is_cjk_edge_particle(b_sp[(size_t)(s_i + wlen - 1)].cp) && b_sp[(size_t)(s_i + wlen - 1)].cp != rc.back())
                            continue;
                        if (dangling_cjk_edge(base_text, b0, b1, sub, ac.repl))
                            continue;
                        bool prot_hit = false;
                        for (const auto& pr : prot_ranges) {
                            if (b0 < pr.b1 && b1 > pr.b0 && (pr.val == ac.repl || (b0 >= pr.b0 && b1 <= pr.b1))) {
                                prot_hit = true;
                                break;
                            }
                        }
                        if (prot_hit)
                            continue;
                        std::vector<const WordStamp*> mws;
                        for (const auto& ws : wspans)
                            if (ws.b1 > b0 && ws.b0 < b1)
                                mws.push_back(ws.wt);
                        int sf = -1, ef = -1;
                        float t0 = 0.0f, t1 = 0.0f;
                        bool has_time = false;
                        span_frames_from_words(mws, sf, ef, t0, t1, has_time);
                        const HitInfo* bh = span_overlaps_hit(has_time, t0, t1, ac.hits, cfg.time_overlap_pad_s);
                        if (!bh)
                            continue;
                        const float sim = multilingual_similarity(sub, ac.repl, eff_lang);
                        const bool exact_homo = is_exact_cjk_reading_homophone(sub, ac.repl, eff_lang);
                        if (sim < cfg.min_sim_direct_ctc && !exact_homo)
                            continue;
                        if (sf < 0) {
                            sf = bh->start_frame;
                            ef = bh->end_frame;
                        }
                        const bool real_ctc = bh->combined_score > -50.0f;
                        proposals.push_back({b0, b1, sub, ac.repl, ac.canonical, ac.tier, sim, sf, ef,
                                             false, real_ctc, false, exact_homo,
                                             real_ctc ? bh->combined_score : -1e9f, real_ctc});
                    }
                }
            }
        }
    } else if (cfg.allow_direct_ctc_proposals) {
        auto raw_toks = split_ws_tokens(base_text);
        auto aligned_w = align_tokens_to_words(raw_toks, base_words, cf_tbl);
        const size_t n_tok = raw_toks.size();
        for (const auto& kv : active_candidates) {
            const auto& ac = kv.second;
            if (ac.hits.empty())
                continue;
            const size_t r_words = split_ws_tokens(ac.repl).size();
            const bool is_struct_ac = !is_legacy && (cohere_v2_itn::classify_structured_term(ac.repl, eff_lang) !=
                                                     cohere_v2_itn::StructuredKind::None);
            const size_t span_cap = is_struct_ac ? std::min<size_t>(18, std::max<size_t>(8, r_words + 9))
                                                 : std::max<size_t>(4, r_words + 2);
            for (size_t i = 0; i < n_tok; ++i) {
                const size_t max_j = std::min(n_tok, i + span_cap);
                for (size_t j = i + 1; j <= max_j; ++j) {
                    int sf = -1, ef = -1;
                    float t0 = 0.0f, t1 = 0.0f;
                    bool has_time = false;
                    span_frames_from_aligned_range(aligned_w, i, j, sf, ef, t0, t1, has_time);
                    const HitInfo* bh = span_overlaps_hit(has_time, t0, t1, ac.hits, cfg.time_overlap_pad_s);
                    if (!bh)
                        continue;
                    const std::string raw_span = base_text.substr(raw_toks[i].b0, raw_toks[j - 1].b1 - raw_toks[i].b0);
                    size_t s_byte = 0, e_byte = 0;
                    std::string core;
                    strip_span_punctuation(raw_span, raw_toks[i].b0, s_byte, e_byte, core, &base_text);
                    if (core.empty() || core == ac.repl)
                        continue;
                    std::string c_stem, c_suffix;
                    strip_optional_suffix(core, eff_lang, c_stem, c_suffix);
                    if (exact_protected.count(core) > 0 || exact_protected.count(c_stem) > 0)
                        continue;
                    if (is_common_stopword(c_stem, eff_lang))
                        continue;
                    if (is_struct_ac && !creates_dup_neighbor(base_text, s_byte, e_byte, ac.repl)) {
                        const auto sm = cohere_v2_itn::match_structured_span(core, ac.repl, eff_lang);
                        if (sm.exact_equivalent || sm.anchored_match) {
                            const float s_sim = sm.exact_equivalent
                                                    ? 1.0f
                                                    : multilingual_similarity(sm.norm_base, sm.norm_cand, eff_lang);
                            if (sm.exact_equivalent || s_sim >= (sm.matched_anchors >= 2 ? 0.65f : 0.72f)) {
                                if (sf < 0) {
                                    sf = bh->start_frame;
                                    ef = bh->end_frame;
                                }
                                const bool real_ctc = bh->combined_score > -50.0f;
                                proposals.push_back({s_byte, e_byte, core, ac.repl, ac.canonical, ac.tier, s_sim, sf, ef,
                                                     false, real_ctc, false, false,
                                                     real_ctc ? bh->combined_score : -1e9f, real_ctc,
                                                     sm.exact_equivalent, sm.anchored_match, sm.matched_anchors});
                                continue;
                            }
                        }
                    }
                    const bool ortho_full = cohere_v2_spotter_impl::is_orthographic_or_diacritic_variant(ac.repl, core);
                    const bool ortho_stem = cohere_v2_spotter_impl::is_orthographic_or_diacritic_variant(ac.repl, c_stem);
                    const bool exact_ortho = ortho_full || ortho_stem;
                    const float sim_stem = multilingual_similarity(c_stem, ac.repl, eff_lang);
                    const float sim_full = c_suffix.empty() ? sim_stem : multilingual_similarity(core, ac.repl, eff_lang);
                    const bool drop_suf = !c_suffix.empty() && (ortho_full || sim_full >= sim_stem);
                    const float sim = drop_suf ? sim_full : sim_stem;
                    const std::string& match_txt = drop_suf ? core : c_stem;
                    const bool ends_suf = !c_suffix.empty() && ac.repl.size() >= c_suffix.size() &&
                                          ac.repl.compare(ac.repl.size() - c_suffix.size(), c_suffix.size(), c_suffix) == 0;
                    const std::string repl_suf = ac.repl + ((!drop_suf && !ends_suf) ? c_suffix : "");
                    if (core == repl_suf || creates_dup_neighbor(base_text, s_byte, e_byte, repl_suf))
                        continue;
                    if (!ac.repl.empty() && !match_txt.empty()) {
                        const float ratio = (float)match_txt.size() / (float)ac.repl.size();
                        if (ratio < 0.48f || ratio > 1.95f)
                            continue;
                    }
                    if (!exact_ortho && sim < cfg.min_sim_direct_ctc)
                        continue;
                    // Minimal-span dominance guard: reject padded spans (e.g. "at Thalarim")
                    if (!exact_ortho && (j - i) >= 2) {
                        auto c_parts = split_ws_tokens(match_txt);
                        if (c_parts.size() >= 2) {
                            const std::string trim_l = match_txt.substr(c_parts[1].b0);
                            const std::string trim_r = match_txt.substr(0, c_parts[c_parts.size() - 2].b1);
                            const float sub_best = std::max(
                                multilingual_similarity(trim_l, ac.repl, eff_lang),
                                multilingual_similarity(trim_r, ac.repl, eff_lang));
                            const bool edge_stop =
                                (c_parts.front().raw.size() <= 3 && is_common_stopword(c_parts.front().raw, eff_lang)) ||
                                (c_parts.back().raw.size() <= 3 && is_common_stopword(c_parts.back().raw, eff_lang));
                            const float min_gain = edge_stop ? 0.08f : 0.02f;
                            if (sub_best >= sim - min_gain)
                                continue;
                        }
                    }
                    if (sf < 0) {
                        sf = bh->start_frame;
                        ef = bh->end_frame;
                    }
                    const bool real_ctc = bh->combined_score > -50.0f;
                    int b_anch = 0;
                    if (!is_legacy && (j - i) >= 2 && r_words >= 2) {
                        std::vector<std::string> bw_v, rw_v;
                        for (size_t k = i; k < j; ++k)
                            bw_v.push_back(norm_word_alnum(raw_toks[k].raw, cf_tbl));
                        for (const auto& wt : split_ws_tokens(ac.repl))
                            rw_v.push_back(norm_word_alnum(wt.raw, cf_tbl));
                        b_anch = count_shared_exact_words(bw_v, rw_v, eff_lang, &vindex->word_df);
                    }
                    proposals.push_back({s_byte, e_byte, core, repl_suf, ac.canonical, ac.tier, sim, sf, ef,
                                         false, real_ctc, exact_ortho, false,
                                         real_ctc ? bh->combined_score : -1e9f, real_ctc,
                                         false, false, b_anch});
                }
            }
        }
    }

    if (proposals.empty() || !cb.tokenize_aed || !cb.score_aed)
        return base_text;

    // 6. Deduplicate, rank, and verify under strictly unconditioned AED + local CTC + right-context + joint check
    struct PropKey {
        size_t s;
        size_t e;
        std::string repl;
        bool operator==(const PropKey& o) const { return s == o.s && e == o.e && repl == o.repl; }
    };
    struct PropKeyHash {
        size_t operator()(const PropKey& k) const noexcept {
            size_t h = std::hash<size_t>{}(k.s) ^ (std::hash<size_t>{}(k.e) << 1);
            h ^= std::hash<std::string>{}(k.repl) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            return h;
        }
    };
    std::unordered_map<PropKey, VerifiedProposal, PropKeyHash> dedup;
    for (const auto& p : proposals) {
        PropKey pk{p.start_byte, p.end_byte, p.replacement};
        auto it = dedup.find(pk);
        if (it == dedup.end()) {
            dedup.emplace(std::move(pk), p);
        } else {
            auto& d = it->second;
            d.phonetic_sim = std::max(d.phonetic_sim, p.phonetic_sim);
            if (d.start_frame < 0 && p.start_frame >= 0) {
                d.start_frame = p.start_frame;
                d.end_frame = p.end_frame;
            }
            d.from_prompted_decode = d.from_prompted_decode || p.from_prompted_decode;
            d.is_ctc_spotted = d.is_ctc_spotted || p.is_ctc_spotted;
            d.is_exact_ortho = d.is_exact_ortho || p.is_exact_ortho;
            d.is_exact_cjk_homo = d.is_exact_cjk_homo || p.is_exact_cjk_homo;
            d.is_equiv_itn = d.is_equiv_itn || p.is_equiv_itn;
            d.is_anchored_struct = d.is_anchored_struct || p.is_anchored_struct;
            d.matched_anchors = std::max(d.matched_anchors, p.matched_anchors);
            if (p.has_spot_score) {
                d.spot_score = d.has_spot_score ? std::max(d.spot_score, p.spot_score) : p.spot_score;
                d.has_spot_score = true;
            }
        }
    }

    std::vector<VerifiedProposal> ranked;
    ranked.reserve(dedup.size());
    for (auto& kv : dedup)
        ranked.push_back(std::move(kv.second));
    std::sort(ranked.begin(), ranked.end(), [](const VerifiedProposal& a, const VerifiedProposal& b) {
        if (a.is_equiv_itn != b.is_equiv_itn)
            return a.is_equiv_itn > b.is_equiv_itn;
        if (a.from_prompted_decode != b.from_prompted_decode)
            return a.from_prompted_decode > b.from_prompted_decode;
        if (a.is_exact_ortho != b.is_exact_ortho)
            return a.is_exact_ortho > b.is_exact_ortho;
        if (a.is_exact_cjk_homo != b.is_exact_cjk_homo)
            return a.is_exact_cjk_homo > b.is_exact_cjk_homo;
        if (a.is_anchored_struct != b.is_anchored_struct)
            return a.is_anchored_struct > b.is_anchored_struct;
        return a.phonetic_sim > b.phonetic_sim;
    });
    if ((int)ranked.size() > cfg.max_proposals)
        ranked.resize((size_t)cfg.max_proposals);

    const auto base_ids = cb.tokenize_aed(base_text);
    float base_sum_lp = 0.0f;
    std::vector<float> base_tok_lps;
    int valid_kv_prefix = -1;
    const bool can_reuse_greedy = !ran_prompted_decode && cb.greedy_kv_valid && cb.greedy_ended_eos &&
                                  cb.greedy_base_ids != nullptr && cb.greedy_base_lps != nullptr &&
                                  *cb.greedy_base_ids == base_ids && cb.greedy_base_lps->size() == base_ids.size() &&
                                  std::isfinite(cb.greedy_eos_lp);
    if (can_reuse_greedy) {
        base_tok_lps = *cb.greedy_base_lps;
        double sum = (double)cb.greedy_eos_lp;
        bool all_fin = true;
        for (float lp_v : base_tok_lps) {
            if (!std::isfinite(lp_v)) {
                all_fin = false;
                break;
            }
            sum += (double)lp_v;
        }
        if (all_fin) {
            base_sum_lp = (float)sum;
            valid_kv_prefix = (int)base_ids.size();
        }
    }
    if (valid_kv_prefix < 0) {
        if (!cb.score_aed(base_ids, base_sum_lp, base_tok_lps))
            return base_text;
        valid_kv_prefix = (int)base_ids.size();
    }

    const bool can_ctc = (ctc_logits != nullptr && T_enc > 0 && V_ctc > 0 && blank_id >= 0 && (bool)cb.encode_ctc);

    // Pre-tokenize all proposals and compute exact token LCP/suffix so we can score candidates
    // in descending n_pref order, preserving baseline KV slots [0 .. P + n_pref - 1) in-place!
    struct PreparedProp {
        size_t orig_idx = 0;
        std::vector<int32_t> c_ids;
        size_t n_pref = 0;
        size_t n_suff = 0;
        size_t rc_suff = 0; // true right-context tokens strictly AFTER prop.end_byte (never inside entity!)
    };
    std::vector<PreparedProp> prep;
    prep.reserve(ranked.size());
    for (size_t pi = 0; pi < ranked.size(); ++pi) {
        const auto& prop = ranked[pi];
        const std::string cand_text =
            base_text.substr(0, prop.start_byte) + prop.replacement + base_text.substr(prop.end_byte);
        PreparedProp pp;
        pp.orig_idx = pi;
        pp.c_ids = cb.tokenize_aed(cand_text);
        const size_t min_len = std::min(base_ids.size(), pp.c_ids.size());
        size_t n_pref = 0;
        while (n_pref < min_len && base_ids[n_pref] == pp.c_ids[n_pref])
            ++n_pref;
        const size_t max_suff = min_len - n_pref;
        size_t n_suff = 0;
        while (n_suff < max_suff &&
               base_ids[base_ids.size() - 1 - n_suff] == pp.c_ids[pp.c_ids.size() - 1 - n_suff])
            ++n_suff;
        pp.n_pref = n_pref;
        pp.n_suff = n_suff;
        if (n_suff > 0 && prop.end_byte < base_text.size()) {
            const size_t base_upto_end = cb.tokenize_aed(base_text.substr(0, prop.end_byte)).size();
            const size_t cand_upto_end =
                cb.tokenize_aed(base_text.substr(0, prop.start_byte) + prop.replacement).size();
            const size_t b_rem = base_ids.size() > base_upto_end ? (base_ids.size() - base_upto_end) : 0;
            const size_t c_rem = pp.c_ids.size() > cand_upto_end ? (pp.c_ids.size() - cand_upto_end) : 0;
            pp.rc_suff = std::min(n_suff, std::min(b_rem, c_rem));
        } else {
            pp.rc_suff = 0;
        }
        prep.push_back(std::move(pp));
    }
    if (cb.score_aed_suffix) {
        std::stable_sort(prep.begin(), prep.end(), [](const PreparedProp& a, const PreparedProp& b) {
            return a.n_pref > b.n_pref;
        });
    }

    struct ScoredEdit {
        float raw_delta_aed;
        bool skip_joint_aed;
        AppliedEdit edit;
    };
    std::vector<ScoredEdit> scored;

    for (const auto& pp : prep) {
        const auto& prop = ranked[pp.orig_idx];
        const auto& c_ids = pp.c_ids;
        const size_t n_pref = pp.n_pref;
        const size_t n_suff = pp.n_suff;
        const size_t rc_suff = is_legacy ? pp.n_suff : pp.rc_suff;

        float cand_sum_lp = 0.0f;
        std::vector<float> cand_tok_lps;
        bool ok_aed = false;
        if (cb.score_aed_suffix && (int)n_pref <= valid_kv_prefix) {
            ok_aed = cb.score_aed_suffix(c_ids, n_pref, base_tok_lps, cand_sum_lp, cand_tok_lps);
            if (ok_aed)
                valid_kv_prefix = std::min(valid_kv_prefix, (int)n_pref);
            else
                valid_kv_prefix = -1;
        } else {
            ok_aed = cb.score_aed(c_ids, cand_sum_lp, cand_tok_lps);
            valid_kv_prefix = -1;
        }
        if (!ok_aed)
            continue;

        const int len_orig = std::max(1, (int)(base_ids.size() - n_pref - n_suff));
        const int len_cand = std::max(1, (int)(c_ids.size() - n_pref - n_suff));
        const float norm = std::sqrt((float)std::max(len_orig, len_cand));
        const float delta_aed = (cand_sum_lp - base_sum_lp) / norm;

        const size_t bs_lo = std::min(n_pref, base_tok_lps.size());
        const size_t bs_hi = std::min(std::max(n_pref + 1, base_ids.size() - n_suff), base_tok_lps.size());
        float base_span_mean_lp = -0.5f;
        if (bs_hi > bs_lo) {
            float s = 0.0f;
            for (size_t k = bs_lo; k < bs_hi; ++k)
                s += base_tok_lps[k];
            base_span_mean_lp = s / (float)(bs_hi - bs_lo);
        }

        // Hard Veto 1: Right-context grammaticality drop over next 4-6 tokens
        float delta_right_ctx = 0.0f;
        float max_rc_drop = cfg.max_right_context_drop;
        if (prop.is_equiv_itn) {
            max_rc_drop = 8.0f;
        } else if (prop.is_anchored_struct) {
            bool state_abbrev_tail = false;
            if (prop.replacement.size() >= 4) {
                const size_t n_r = prop.replacement.size();
                if (prop.replacement[n_r - 3] == ' ' &&
                    prop.replacement[n_r - 2] >= 'A' && prop.replacement[n_r - 2] <= 'Z' &&
                    prop.replacement[n_r - 1] >= 'A' && prop.replacement[n_r - 1] <= 'Z') {
                    state_abbrev_tail = true;
                }
            }
            max_rc_drop = state_abbrev_tail ? 10.5f : 4.0f;
        } else if (prop.is_exact_ortho) {
            max_rc_drop = (split_ws_tokens(prop.replacement).size() >= 2 &&
                           is_distinctive_orthography(prop.original, prop.replacement))
                              ? 3.0f
                              : cfg.max_right_context_drop_ortho;
        } else if (prop.is_exact_cjk_homo) {
            max_rc_drop = cfg.max_right_context_drop_ortho;
        } else if (prop.from_prompted_decode && base_span_mean_lp <= -0.50f && prop.phonetic_sim >= 0.90f) {
            max_rc_drop = cfg.max_right_context_drop_ortho;
        }
        if (rc_suff > 0 && base_tok_lps.size() > rc_suff && cand_tok_lps.size() > rc_suff) {
            const size_t check_k = std::min<size_t>(rc_suff, 6);
            const size_t b_rc0 = base_ids.size() - rc_suff;
            const size_t c_rc0 = c_ids.size() - rc_suff;
            if (b_rc0 + check_k <= base_tok_lps.size() && c_rc0 + check_k <= cand_tok_lps.size()) {
                float sb = 0.0f, sc = 0.0f;
                for (size_t k = 0; k < check_k; ++k) {
                    sb += base_tok_lps[b_rc0 + k];
                    sc += cand_tok_lps[c_rc0 + k];
                }
                delta_right_ctx = sc - sb;
                if (delta_right_ctx < -max_rc_drop) {
                    if (trace_verified) {
                        fprintf(stderr,
                                "[vp5-trace] VETO-RC orig=%s -> repl=%s | drc=%.2f < -%.2f sim=%.3f eq=%d anchS=%d nAnc=%d\n",
                                prop.original.c_str(), prop.replacement.c_str(), delta_right_ctx, max_rc_drop,
                                prop.phonetic_sim, (int)prop.is_equiv_itn, (int)prop.is_anchored_struct,
                                prop.matched_anchors);
                    }
                    continue;
                }
            }
        }

        // Hard Veto 2: Span composed entirely of common stopwords
        if (!prop.is_exact_cjk_homo && is_common_stopword(prop.original, eff_lang))
            continue;

        // Hard Veto 3: Never strip grammatical English plural -s/-es ("controllers" -> "Controller")
        {
            const std::string o_cf = cohere_v2_spotter_impl::casefold_utf8(prop.original, cf_tbl);
            const std::string r_cf = cohere_v2_spotter_impl::casefold_utf8(prop.replacement, cf_tbl);
            if (o_cf == r_cf + "s" || o_cf == r_cf + "es")
                continue;
        }

        // Single plain lowercase ASCII word -> single plain TitleCase ASCII proper noun
        // (e.g. "lock" -> "Locke", "three" -> "Tree", "control" -> "Controller")
        bool plain_lower_to_title = false;
        if (!prop.original.empty() && prop.replacement.size() >= 2) {
            bool o_ok = true;
            for (unsigned char ch : prop.original) {
                if (ch < 'a' || ch > 'z') {
                    o_ok = false;
                    break;
                }
            }
            bool r_ok = o_ok && (unsigned char)prop.replacement[0] >= 'A' && (unsigned char)prop.replacement[0] <= 'Z';
            for (size_t k = 1; r_ok && k < prop.replacement.size(); ++k) {
                const unsigned char ch = (unsigned char)prop.replacement[k];
                if (ch < 'a' || ch > 'z')
                    r_ok = false;
            }
            plain_lower_to_title = r_ok;
        }

        // Local exact checked CTC window comparison (symmetric best-of-variant relative CTC in vp5)
        bool has_ctc = false;
        float delta_ctc = 0.0f;
        if (can_ctc && prop.start_frame >= 0 && prop.end_frame > prop.start_frame) {
            const int ws = std::max(0, prop.start_frame - 2);
            const int we = std::min(T_enc, prop.end_frame + 2);
            if (we > ws) {
                if (is_legacy) {
                    const auto o_lbls = cb.encode_ctc(prop.original);
                    const auto c_lbls = cb.encode_ctc(prop.replacement);
                    if (!o_lbls.empty() && !c_lbls.empty()) {
                        float sc_o = 0.0f, sc_c = 0.0f;
                        const bool ok_o = cohere_v2_spotter_impl::score_ctc_window_relative_checked(
                            ctc_logits, T_enc, V_ctc, o_lbls.data(), (int)o_lbls.size(), ws, we, blank_id, sc_o);
                        const bool ok_c = cohere_v2_spotter_impl::score_ctc_window_relative_checked(
                            ctc_logits, T_enc, V_ctc, c_lbls.data(), (int)c_lbls.size(), ws, we, blank_id, sc_c);
                        if (ok_o && ok_c) {
                            has_ctc = true;
                            delta_ctc = (sc_c - sc_o) / (float)std::max(o_lbls.size(), c_lbls.size());
                        }
                    }
                } else {
                    auto best_variant_ctc = [&](const std::string& txt, float& out_best, size_t& out_len) -> bool {
                        const std::string cf = cohere_v2_spotter_impl::casefold_utf8(txt, cf_tbl);
                        const auto vars = cohere_v2_itn::generate_surface_variants(txt, cf, eff_lang, 5);
                        std::vector<std::vector<int32_t>> seen_lbls;
                        bool any_ok = false;
                        out_best = -1e30f;
                        out_len = 1;
                        for (const auto& v : vars) {
                            auto lbls = cb.encode_ctc(v.text);
                            if (lbls.empty())
                                continue;
                            bool dup = false;
                            for (const auto& prev : seen_lbls) {
                                if (prev == lbls) { dup = true; break; }
                            }
                            if (dup)
                                continue;
                            seen_lbls.push_back(lbls);
                            float sc = 0.0f;
                            if (cohere_v2_spotter_impl::score_ctc_window_relative_checked(
                                    ctc_logits, T_enc, V_ctc, lbls.data(), (int)lbls.size(), ws, we, blank_id, sc)) {
                                const float adj = sc - v.ctc_penalty;
                                if (!any_ok || adj > out_best) {
                                    any_ok = true;
                                    out_best = adj;
                                    out_len = lbls.size();
                                }
                            }
                        }
                        return any_ok;
                    };
                    float sc_o = 0.0f, sc_c = 0.0f;
                    size_t lo = 1, lc = 1;
                    if (best_variant_ctc(prop.original, sc_o, lo) && best_variant_ctc(prop.replacement, sc_c, lc)) {
                        has_ctc = true;
                        delta_ctc = (sc_c - sc_o) / (float)std::max<size_t>(1, std::max(lo, lc));
                    }
                }
            }
        }

        const bool is_confident = base_span_mean_lp > cfg.confident_word_lp_floor;
        bool accepted = false;
        const float ctc_weighted =
            has_ctc ? (0.6f * std::max(0.0f, delta_ctc) + 0.15f * std::min(0.0f, delta_ctc)) : 0.0f;
        float ver_score = 0.65f * delta_aed + ctc_weighted;
        const bool skip_joint = (!is_legacy && (prop.is_equiv_itn || prop.is_anchored_struct));

        if (!is_legacy && prop.is_equiv_itn) {
            // Deterministic reversible ITN canonicalization (all typed fields verified identical)
            accepted = true;
            ver_score = 32.0f + (float)prop.matched_anchors + 0.05f * delta_aed +
                        (prop.from_prompted_decode ? 1.0f : 0.0f);
        } else if (!is_legacy && prop.is_anchored_struct) {
            // Structured email / address / place where ALL protected numeric, state, and '@' fields match identically
            const float min_s_strict = (prop.matched_anchors >= 2 || prop.from_prompted_decode || prop.is_ctc_spotted) ? 0.72f : 0.78f;
            const float min_s_bal = (prop.matched_anchors >= 2) ? 0.66f : 0.72f;
            const float req_sim = is_balanced ? min_s_bal : min_s_strict;
            if (prop.phonetic_sim >= req_sim && delta_aed >= -18.0f && (!has_ctc || delta_ctc >= -4.2f)) {
                accepted = true;
                ver_score = 18.0f + 4.0f * prop.phonetic_sim + (float)prop.matched_anchors + 0.05f * delta_aed +
                            (prop.from_prompted_decode ? 1.0f : 0.0f);
            }
        } else if (prop.is_exact_ortho && cfg.allow_exact_ortho_snap) {
            if (is_distinctive_orthography(prop.original, prop.replacement) && delta_aed >= -cfg.max_aed_drop_ortho) {
                accepted = true;
                ver_score = delta_aed + 14.0f + (prop.from_prompted_decode ? 1.0f : 0.0f);
            }
        } else if (prop.is_exact_cjk_homo && cfg.allow_exact_cjk_homophone) {
            if (delta_aed >= -cfg.cjk_homophone_max_aed_drop) {
                accepted = true;
                ver_score = delta_aed + 26.0f + (prop.from_prompted_decode ? 1.0f : 0.0f);
            }
        } else if (plain_lower_to_title) {
            const float ctc_req = is_balanced ? 0.25f : 0.5f;
            if (has_ctc && delta_ctc > ctc_req &&
                (delta_aed > 0.0f || (base_span_mean_lp <= -0.50f && prop.is_ctc_spotted &&
                                      prop.from_prompted_decode && delta_aed >= (is_balanced ? -3.5f : -2.5f)))) {
                accepted = true;
                ver_score = 1.0f + delta_aed + delta_ctc;
            }
        } else if (!is_legacy && prop.matched_anchors >= 1 && !plain_lower_to_title &&
                   ((prop.phonetic_sim >= (is_balanced ? 0.84f : 0.88f) && delta_right_ctx >= -1.0f &&
                     delta_aed >= (is_balanced ? -7.5f : -6.5f) && (!has_ctc || delta_ctc >= (is_balanced ? -1.8f : -1.2f)) &&
                     (prop.from_prompted_decode || prop.is_ctc_spotted || prop.phonetic_sim >= 0.91f)) ||
                    (prop.matched_anchors >= 2 && prop.is_ctc_spotted &&
                     prop.phonetic_sim >= (is_balanced ? 0.76f : 0.78f) && delta_right_ctx >= -0.5f &&
                     delta_aed >= (is_balanced ? -5.5f : -4.5f) && (!has_ctc || delta_ctc >= -1.0f)) ||
                    (prop.phonetic_sim >= 0.94f && delta_right_ctx >= -0.5f &&
                     delta_aed >= (is_balanced ? -9.5f : -8.5f) && (!has_ctc || delta_ctc >= -2.0f)))) {
            // Anchored multi-word proper-noun/org spelling fix (e.g. "Anovis Bio"->"Annovis Bio",
            // "Emmanuel Fry"->"Emmanuel Frye", "Lazaro Kunanan"->"Lazaro Cunanan")
            accepted = true;
            ver_score = 4.0f + 0.4f * delta_aed + ctc_weighted + 4.0f * (prop.phonetic_sim - 0.80f) +
                        (prop.from_prompted_decode ? 1.0f : 0.0f);
        } else if (is_confident) {
            if (delta_aed >= cfg.min_aed_delta_confident && (!has_ctc || delta_ctc >= -0.25f)) {
                accepted = true;
                ver_score = delta_aed + 2.0f;
            } else if (prop.phonetic_sim >= cfg.confident_high_sim_threshold && has_ctc &&
                       delta_ctc >= cfg.min_ctc_delta_confident && delta_aed >= -6.0f) {
                accepted = true;
                ver_score = 2.0f + delta_ctc + 3.0f * (prop.phonetic_sim - 0.85f);
            } else if (prop.phonetic_sim >= cfg.confident_near_exact_sim_threshold && delta_aed >= -4.5f &&
                       delta_right_ctx >= -0.25f && (prop.from_prompted_decode || prop.is_ctc_spotted)) {
                accepted = true;
                ver_score = 1.5f + 0.5f * delta_aed + 4.0f * (prop.phonetic_sim - 0.90f);
            } else if (prop.is_ctc_spotted && delta_aed >= (is_balanced ? -5.5f : -4.5f) &&
                       delta_right_ctx >= -1.2f && has_ctc && delta_ctc >= -1.5f &&
                       ((prop.from_prompted_decode && prop.phonetic_sim >= (is_balanced ? 0.65f : 0.68f)) ||
                        prop.phonetic_sim >= (is_balanced ? 0.82f : 0.85f))) {
                accepted = true;
                ver_score = 1.5f + 0.4f * delta_aed + 0.5f * delta_ctc + 3.0f * (prop.phonetic_sim - 0.65f);
            }
        } else {
            const bool corrob = prop.from_prompted_decode || prop.is_ctc_spotted;
            const bool rc_relaxed = delta_right_ctx < -cfg.max_right_context_drop;
            if (prop.is_ctc_spotted && prop.from_prompted_decode && base_span_mean_lp <= -0.25f && has_ctc &&
                delta_ctc > 0.0f && delta_aed >= (is_balanced ? -4.5f : -3.5f) && delta_right_ctx >= -0.5f &&
                prop.phonetic_sim >= 0.50f) {
                accepted = true;
                ver_score = 2.0f + 0.5f * delta_aed + delta_ctc + 2.0f * prop.phonetic_sim;
            } else {
                const float bal_sim_shift = is_balanced ? 0.04f : 0.0f;
                const float bal_aed_shift = is_balanced ? 1.5f : 0.0f;
                const float min_sim =
                    (corrob ? cfg.min_sim_prompt_corroborated : std::max(cfg.min_sim_direct_ctc, cfg.text_phonetic_min_sim)) -
                    bal_sim_shift;
                float max_aed_drop = cfg.max_aed_drop_uncertain + bal_aed_shift;
                if (rc_relaxed) {
                    max_aed_drop = 5.0f + bal_aed_shift;
                } else if (prop.phonetic_sim >= cfg.high_sim_threshold && prop.is_ctc_spotted && has_ctc &&
                           delta_ctc >= -1.5f && delta_right_ctx >= -1.1f) {
                    max_aed_drop = 8.8f + bal_aed_shift;
                } else if (corrob && base_span_mean_lp <= -0.25f && delta_right_ctx >= -1.1f &&
                           prop.phonetic_sim >= ((prop.is_ctc_spotted && prop.from_prompted_decode) ? 0.68f : 0.72f) - bal_sim_shift) {
                    max_aed_drop = 7.5f + bal_aed_shift;
                } else if (prop.is_ctc_spotted && has_ctc && delta_ctc >= 1.5f &&
                           prop.phonetic_sim >= 0.80f && delta_right_ctx >= -0.3f && base_span_mean_lp <= -0.15f) {
                    max_aed_drop = 6.5f + bal_aed_shift;
                } else if (corrob && prop.phonetic_sim >= cfg.high_sim_threshold && delta_right_ctx >= -0.6f) {
                    max_aed_drop = 6.5f + bal_aed_shift;
                } else if (!corrob && prop.phonetic_sim >= cfg.high_sim_threshold && delta_right_ctx >= -0.6f) {
                    max_aed_drop = 5.6f + bal_aed_shift;
                }
                const float min_ctc_allowed =
                    (prop.from_prompted_decode && delta_aed >= -3.5f && prop.phonetic_sim >= 0.80f)
                        ? -6.5f
                        : std::min(cfg.min_ctc_delta_uncertain, -4.8f);
                if (prop.phonetic_sim >= min_sim && delta_aed >= -max_aed_drop &&
                    (!has_ctc || delta_ctc >= min_ctc_allowed)) {
                    const float unc_gain = std::min(3.0f, std::max(0.0f, (-base_span_mean_lp - 0.10f) * 3.5f));
                    const float corrob_b = prop.from_prompted_decode ? 1.6f : 0.0f;
                    const float spot_b = prop.is_ctc_spotted ? 1.2f : 0.0f;
                    const float sim_b = 6.0f * (prop.phonetic_sim - 0.60f);
                    ver_score = 0.60f * delta_aed + ctc_weighted + unc_gain + corrob_b + spot_b + sim_b;
                    const float score_thresh = (corrob ? 0.0f : 0.25f) - (is_balanced ? 0.35f : 0.0f);
                    const bool tier2_high_sim = !corrob && !rc_relaxed &&
                                                prop.phonetic_sim >= cfg.high_sim_threshold &&
                                                delta_aed >= -(5.5f + bal_aed_shift) && delta_right_ctx >= -0.6f &&
                                                (!has_ctc || delta_ctc >= -3.6f);
                    if (ver_score > score_thresh || tier2_high_sim) {
                        accepted = true;
                        if (tier2_high_sim && ver_score <= score_thresh)
                            ver_score = 0.30f + 0.1f * delta_aed + 2.0f * (prop.phonetic_sim - 0.80f);
                    }
                }
            }
        }

        if (trace_verified) {
            fprintf(stderr,
                    "[vp5-trace] orig=%s -> repl=%s | acc=%d sim=%.3f daed=%.2f dctc=%.2f(has=%d) drc=%.2f blp=%.2f "
                    "pr=%d sp=%d eq=%d anchS=%d nAnc=%d ortho=%d plt=%d\n",
                    prop.original.c_str(), prop.replacement.c_str(), (int)accepted, prop.phonetic_sim, delta_aed,
                    delta_ctc, (int)has_ctc, delta_right_ctx, base_span_mean_lp, (int)prop.from_prompted_decode,
                    (int)prop.is_ctc_spotted, (int)prop.is_equiv_itn, (int)prop.is_anchored_struct,
                    prop.matched_anchors, (int)prop.is_exact_ortho, (int)plain_lower_to_title);
        }
        if (!accepted)
            continue;
        scored.push_back({cand_sum_lp - base_sum_lp, skip_joint,
                          {prop.start_byte, prop.end_byte, prop.original, prop.replacement, prop.canonical,
                           delta_aed, ver_score}});
    }

    if (scored.empty())
        return base_text;

    // Greedy non-overlapping resolution
    std::sort(scored.begin(), scored.end(), [](const ScoredEdit& a, const ScoredEdit& b) {
        return a.edit.joint_score > b.edit.joint_score;
    });
    std::vector<ScoredEdit> accepted_pairs;
    for (const auto& se : scored) {
        bool ov = false;
        for (const auto& pr : accepted_pairs) {
            if (!(se.edit.end_byte <= pr.edit.start_byte || se.edit.start_byte >= pr.edit.end_byte)) {
                ov = true;
                break;
            }
        }
        if (!ov)
            accepted_pairs.push_back(se);
    }

    auto assemble = [&](const std::vector<ScoredEdit>& list) -> std::string {
        std::vector<const AppliedEdit*> ord;
        ord.reserve(list.size());
        for (const auto& se : list)
            ord.push_back(&se.edit);
        std::sort(ord.begin(), ord.end(), [](const AppliedEdit* a, const AppliedEdit* b) {
            return a->start_byte < b->start_byte;
        });
        std::string out;
        size_t cursor = 0;
        for (const auto* e : ord) {
            out.append(base_text, cursor, e->start_byte - cursor);
            out += e->replacement;
            cursor = e->end_byte;
        }
        out.append(base_text, cursor, base_text.size() - cursor);
        return out;
    };

    std::string final_text = assemble(accepted_pairs);

    // Apples-to-apples raw joint multi-edit check when >= 2 lexical edits survive
    // (deterministic ITN / structured edits are excluded from the lexical AED sum check)
    if (cfg.verify_joint_edits && accepted_pairs.size() >= 2) {
        std::vector<ScoredEdit> lex_pairs, itn_pairs;
        for (const auto& se : accepted_pairs) {
            if (se.skip_joint_aed)
                itn_pairs.push_back(se);
            else
                lex_pairs.push_back(se);
        }
        while (lex_pairs.size() >= 2) {
            const std::string cand_joint = assemble(lex_pairs);
            const auto j_ids = cb.tokenize_aed(cand_joint);
            float j_sum_lp = 0.0f;
            std::vector<float> j_tok_lps;
            size_t j_pref = 0;
            const size_t j_min = std::min(base_ids.size(), j_ids.size());
            while (j_pref < j_min && base_ids[j_pref] == j_ids[j_pref])
                ++j_pref;
            bool ok_j = false;
            if (cb.score_aed_suffix && (int)j_pref <= valid_kv_prefix) {
                ok_j = cb.score_aed_suffix(j_ids, j_pref, base_tok_lps, j_sum_lp, j_tok_lps);
                if (ok_j)
                    valid_kv_prefix = std::min(valid_kv_prefix, (int)j_pref);
                else
                    valid_kv_prefix = -1;
            } else {
                ok_j = cb.score_aed(j_ids, j_sum_lp, j_tok_lps);
                valid_kv_prefix = -1;
            }
            if (!ok_j)
                break;
            const float joint_delta_raw = j_sum_lp - base_sum_lp;
            float sum_indiv_raw = 0.0f;
            for (const auto& se : lex_pairs)
                sum_indiv_raw += se.raw_delta_aed;
            if (joint_delta_raw < sum_indiv_raw - 8.0f) {
                lex_pairs.pop_back();
            } else {
                break;
            }
        }
        accepted_pairs.clear();
        accepted_pairs.insert(accepted_pairs.end(), itn_pairs.begin(), itn_pairs.end());
        accepted_pairs.insert(accepted_pairs.end(), lex_pairs.begin(), lex_pairs.end());
        final_text = assemble(accepted_pairs);
    }

    if (out_edits) {
        out_edits->reserve(accepted_pairs.size());
        for (const auto& se : accepted_pairs)
            out_edits->push_back(se.edit);
        std::sort(out_edits->begin(), out_edits->end(), [](const AppliedEdit& a, const AppliedEdit& b) {
            return a.start_byte < b.start_byte;
        });
    }
    return final_text;
}

} // namespace cohere_v2_verified
