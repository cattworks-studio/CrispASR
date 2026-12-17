// cohere_v2_itn.h — Deterministic multilingual surface variant generation & reversible structured
// ITN canonicalization shared by cohere_v2_spotter.cpp and cohere_v2_verified.cpp.
//
// Strictly general-purpose, zero external dependencies (C++17 STL only).
// Design invariants:
//   1. Generated variants never alter canonical display text.
//   2. Reversible EquivalentRendering strictly requires exact value agreement on all typed fields
//      (month/day/year/hour/minute/meridiem, digits/leading zeros, currency/units, state/ZIP, email @/_/.).
//   3. Ambiguous standalone abbreviations (e.g. "OK", "IN", "OR", "ME") are never expanded outside
//      valid geographic/structured contexts.
#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace cohere_v2_itn {

enum class VariantKind : uint8_t {
    Literal   = 0,
    CaseFold  = 1,
    Title     = 2,
    WordSplit = 3,
    Initialism = 4,
    Spoken    = 5,
    SpokenAlt = 6,
};

struct SurfaceVariant {
    std::string text;
    VariantKind kind = VariantKind::Literal;
    float ctc_penalty = 0.0f;
};

enum class StructuredKind : uint8_t {
    None          = 0,
    DateTime      = 1,
    EmailUrl      = 2,
    PlaceAddress  = 3,
    DigitSequence = 4,
    NumberAmount  = 5,
    AlnumCode     = 6,
};

struct StructuredMatchResult {
    StructuredKind kind = StructuredKind::None;
    bool exact_equivalent = false;    // 100% reversible ITN equivalence (no lexical error)
    bool anchored_match = false;      // Protected numeric/structural fields match; lexical part needs phonetic/CTC check
    std::string norm_base;            // Normalized form of baseline span for phonetic comparison
    std::string norm_cand;            // Normalized form of candidate for phonetic comparison
    int matched_anchors = 0;          // Number of independently matched structural/numeric anchors
};

namespace detail {

inline bool is_ascii_alpha(char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}
inline bool is_ascii_upper(char c) { return c >= 'A' && c <= 'Z'; }
inline bool is_ascii_lower(char c) { return c >= 'a' && c <= 'z'; }
inline bool is_ascii_digit(char c) { return c >= '0' && c <= '9'; }
inline bool is_ascii_alnum(char c) { return is_ascii_alpha(c) || is_ascii_digit(c); }

inline char ascii_tolower(char c) {
    return (c >= 'A' && c <= 'Z') ? (char)(c + 32) : c;
}
inline char ascii_toupper(char c) {
    return (c >= 'a' && c <= 'z') ? (char)(c - 32) : c;
}

inline std::string to_lower_ascii(const std::string& s) {
    std::string out = s;
    for (char& c : out)
        c = ascii_tolower(c);
    return out;
}

inline std::string to_upper_ascii(const std::string& s) {
    std::string out = s;
    for (char& c : out)
        c = ascii_toupper(c);
    return out;
}

inline std::string collapse_ws(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    bool in_ws = true;
    for (unsigned char c : s) {
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            if (!in_ws) {
                out.push_back(' ');
                in_ws = true;
            }
        } else {
            out.push_back((char)c);
            in_ws = false;
        }
    }
    if (!out.empty() && out.back() == ' ')
        out.pop_back();
    return out;
}

inline std::vector<std::string> split_ws(const std::string& s) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r'))
            ++i;
        const size_t j = i;
        while (i < s.size() && !(s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r'))
            ++i;
        if (i > j)
            out.push_back(s.substr(j, i - j));
    }
    return out;
}

inline std::string strip_edge_punct(const std::string& tok) {
    size_t a = 0, b = tok.size();
    auto is_p = [](char c) {
        return c == ',' || c == '.' || c == ';' || c == ':' || c == '!' || c == '?' ||
               c == '"' || c == '\'' || c == '(' || c == ')' || c == '[' || c == ']';
    };
    while (a < b && is_p(tok[a]))
        ++a;
    while (b > a && is_p(tok[b - 1]))
        --b;
    return tok.substr(a, b - a);
}

inline bool is_english_like_lang(const std::string& lang) {
    if (lang.empty() || lang == "auto" || lang == "en")
        return true;
    return lang.size() >= 3 && lang[0] == 'e' && lang[1] == 'n' && (lang[2] == '-' || lang[2] == '_');
}

// Complete US 50 states + DC postal abbreviations
inline const std::unordered_map<std::string, std::string>& us_state_abbrev_to_name() {
    static const std::unordered_map<std::string, std::string> kMap = {
        {"AL", "alabama"},       {"AK", "alaska"},         {"AZ", "arizona"},       {"AR", "arkansas"},
        {"CA", "california"},    {"CO", "colorado"},       {"CT", "connecticut"},   {"DE", "delaware"},
        {"FL", "florida"},       {"GA", "georgia"},        {"HI", "hawaii"},        {"ID", "idaho"},
        {"IL", "illinois"},      {"IN", "indiana"},        {"IA", "iowa"},          {"KS", "kansas"},
        {"KY", "kentucky"},      {"LA", "louisiana"},      {"ME", "maine"},         {"MD", "maryland"},
        {"MA", "massachusetts"}, {"MI", "michigan"},       {"MN", "minnesota"},     {"MS", "mississippi"},
        {"MO", "missouri"},      {"MT", "montana"},        {"NE", "nebraska"},      {"NV", "nevada"},
        {"NH", "new hampshire"}, {"NJ", "new jersey"},     {"NM", "new mexico"},    {"NY", "new york"},
        {"NC", "north carolina"},{"ND", "north dakota"},    {"OH", "ohio"},          {"OK", "oklahoma"},
        {"OR", "oregon"},        {"PA", "pennsylvania"},   {"RI", "rhode island"},  {"SC", "south carolina"},
        {"SD", "south dakota"},  {"TN", "tennessee"},      {"TX", "texas"},         {"UT", "utah"},
        {"VT", "vermont"},       {"VA", "virginia"},       {"WA", "washington"},    {"WV", "west virginia"},
        {"WI", "wisconsin"},     {"WY", "wyoming"},        {"DC", "district of columbia"},
    };
    return kMap;
}

inline const std::unordered_map<std::string, std::string>& us_state_name_to_abbrev() {
    static const std::unordered_map<std::string, std::string> kMap = []() {
        std::unordered_map<std::string, std::string> m;
        for (const auto& kv : us_state_abbrev_to_name())
            m[kv.second] = kv.first;
        return m;
    }();
    return kMap;
}

inline const std::unordered_map<std::string, std::string>& street_abbrev_to_full() {
    static const std::unordered_map<std::string, std::string> kMap = {
        {"st", "street"},     {"ave", "avenue"},    {"blvd", "boulevard"}, {"rd", "road"},
        {"dr", "drive"},      {"ct", "court"},      {"ln", "lane"},        {"ter", "terrace"},
        {"terr", "terrace"},  {"pl", "place"},      {"pkwy", "parkway"},   {"hwy", "highway"},
        {"cir", "circle"},    {"trl", "trail"},     {"way", "way"},        {"ste", "suite"},
        {"apt", "apartment"}, {"bldg", "building"}, {"fl", "floor"},
    };
    return kMap;
}

inline const std::unordered_map<std::string, std::string>& street_full_to_canon() {
    static const std::unordered_map<std::string, std::string> kMap = {
        {"street", "street"},       {"st", "street"},       {"avenue", "avenue"},       {"ave", "avenue"},
        {"boulevard", "boulevard"}, {"blvd", "boulevard"},  {"road", "road"},           {"rd", "road"},
        {"drive", "drive"},         {"dr", "drive"},        {"court", "court"},         {"ct", "court"},
        {"lane", "lane"},           {"ln", "lane"},         {"terrace", "terrace"},     {"ter", "terrace"},
        {"terr", "terrace"},        {"place", "place"},     {"pl", "place"},            {"parkway", "parkway"},
        {"pkwy", "parkway"},        {"highway", "highway"}, {"hwy", "highway"},         {"circle", "circle"},
        {"cir", "circle"},          {"trail", "trail"},     {"trl", "trail"},           {"way", "way"},
        {"suite", "suite"},         {"ste", "suite"},       {"apartment", "apartment"}, {"apt", "apartment"},
    };
    return kMap;
}

inline const std::unordered_set<std::string>& common_tlds() {
    static const std::unordered_set<std::string> kTlds = {
        "com", "net", "org", "io", "us", "edu", "gov", "co", "uk", "de", "fr", "jp", "ca", "au",
        "in", "br", "mx", "es", "it", "nl", "pl", "vn", "kr", "cn", "ai", "dev", "app", "info",
        "biz", "me", "tv", "cc", "gg", "xyz", "tech", "cloud", "travel", "realty", "health",
        "finance", "insurance", "store", "shop", "online", "site", "pro", "care", "law", "bank",
    };
    return kTlds;
}

inline const std::unordered_map<std::string, int>& month_map() {
    static const std::unordered_map<std::string, int> kMap = {
        {"january", 1},   {"jan", 1},  {"february", 2},  {"feb", 2},
        {"march", 3},     {"mar", 3},  {"april", 4},     {"apr", 4},
        {"may", 5},       {"june", 6}, {"jun", 6},       {"july", 7},
        {"jul", 7},       {"august", 8},{"aug", 8},      {"september", 9},
        {"sept", 9},      {"sep", 9},  {"october", 10},  {"oct", 10},
        {"november", 11}, {"nov", 11}, {"december", 12}, {"dec", 12},
    };
    return kMap;
}

inline const std::unordered_map<std::string, int>& weekday_map() {
    static const std::unordered_map<std::string, int> kMap = {
        {"monday", 1},   {"mon", 1}, {"tuesday", 2},   {"tue", 2}, {"tues", 2},
        {"wednesday", 3},{"wed", 3}, {"thursday", 4},  {"thu", 4}, {"thur", 4}, {"thurs", 4},
        {"friday", 5},   {"fri", 5}, {"saturday", 6},  {"sat", 6}, {"sunday", 7}, {"sun", 7},
    };
    return kMap;
}

inline bool parse_small_number_word(const std::string& w, int& val, bool& is_ordinal, bool allow_oh = false) {
    is_ordinal = false;
    static const std::unordered_map<std::string, int> kCard = {
        {"zero", 0},      {"one", 1},       {"two", 2},       {"three", 3},     {"four", 4},
        {"five", 5},      {"six", 6},       {"seven", 7},     {"eight", 8},     {"nine", 9},
        {"ten", 10},      {"eleven", 11},   {"twelve", 12},   {"thirteen", 13}, {"fourteen", 14},
        {"fifteen", 15},  {"sixteen", 16},  {"seventeen", 17},{"eighteen", 18}, {"nineteen", 19},
        {"twenty", 20},   {"thirty", 30},   {"forty", 40},    {"fifty", 50},    {"sixty", 60},
        {"seventy", 70},  {"eighty", 80},   {"ninety", 90},
    };
    static const std::unordered_map<std::string, int> kOrd = {
        {"first", 1},      {"second", 2},     {"third", 3},      {"fourth", 4},     {"fifth", 5},
        {"sixth", 6},      {"seventh", 7},    {"eighth", 8},     {"ninth", 9},      {"tenth", 10},
        {"eleventh", 11},  {"twelfth", 12},   {"thirteenth", 13},{"fourteenth", 14},{"fifteenth", 15},
        {"sixteenth", 16}, {"seventeenth", 17},{"eighteenth", 18},{"nineteenth", 19},{"twentieth", 20},
        {"thirtieth", 30},
    };
    if (allow_oh && (w == "oh" || w == "o")) {
        val = 0;
        return true;
    }
    auto it = kCard.find(w);
    if (it != kCard.end()) {
        val = it->second;
        return true;
    }
    auto io = kOrd.find(w);
    if (io != kOrd.end()) {
        val = io->second;
        is_ordinal = true;
        return true;
    }
    // Check numeric + optional st/nd/rd/th (e.g. "3rd", "21st", "30th", "8")
    if (!w.empty() && is_ascii_digit(w[0])) {
        size_t d = 0;
        while (d < w.size() && is_ascii_digit(w[d]))
            ++d;
        const std::string suf = w.substr(d);
        if (suf.empty() || suf == "st" || suf == "nd" || suf == "rd" || suf == "th") {
            if (d <= 6) {
                int v = 0;
                for (size_t k = 0; k < d; ++k)
                    v = v * 10 + (w[k] - '0');
                val = v;
                is_ordinal = !suf.empty();
                return true;
            }
        }
    }
    // Hyphenated compound (e.g. "twenty-first", "thirty-two")
    const size_t hy = w.find('-');
    if (hy != std::string::npos && hy > 0 && hy + 1 < w.size()) {
        int a = 0, b = 0;
        bool oa = false, ob = false;
        if (parse_small_number_word(w.substr(0, hy), a, oa, false) && !oa && a >= 20 && a <= 90 && a % 10 == 0 &&
            parse_small_number_word(w.substr(hy + 1), b, ob, false) && b >= 1 && b <= 9) {
            val = a + b;
            is_ordinal = ob;
            return true;
        }
    }
    return false;
}

inline std::string ordinal_suffix_str(int d) {
    if (d >= 11 && d <= 13)
        return std::to_string(d) + "th";
    switch (d % 10) {
        case 1: return std::to_string(d) + "st";
        case 2: return std::to_string(d) + "nd";
        case 3: return std::to_string(d) + "rd";
        default: return std::to_string(d) + "th";
    }
}

// Extract spoken digit sequence from a token vector (handles "zero"/"oh"/"o", "one".."nine",
// two-digit groups like "twenty four" -> "24", "forty six eighty seven" -> "4687", and numeric tokens).
// Returns true iff ALL tokens were consumed cleanly as digits/separators/number words.
inline bool extract_spoken_digits_strict(const std::vector<std::string>& raw_toks, std::string& out_digits) {
    out_digits.clear();
    if (raw_toks.empty())
        return false;
    size_t i = 0;
    int num_digit_toks = 0;
    while (i < raw_toks.size()) {
        std::string w = to_lower_ascii(strip_edge_punct(raw_toks[i]));
        if (w.empty()) {
            ++i;
            continue;
        }
        // Check pure digit/hyphen/paren/dot numeric token (e.g. "386-555-0129", "(386)", "5469-055036")
        bool has_d = false, only_d_punct = true;
        for (char c : w) {
            if (is_ascii_digit(c))
                has_d = true;
            else if (c != '-' && c != '.' && c != '(' && c != ')' && c != ',' && c != '/')
                only_d_punct = false;
        }
        if (has_d && only_d_punct) {
            for (char c : w)
                if (is_ascii_digit(c))
                    out_digits.push_back(c);
            ++num_digit_toks;
            ++i;
            continue;
        }
        if (w == "dash" || w == "hyphen") {
            ++i;
            continue;
        }
        if ((w == "double" || w == "triple") && i + 1 < raw_toks.size()) {
            const int rep = (w == "double") ? 2 : 3;
            const std::string w2 = to_lower_ascii(strip_edge_punct(raw_toks[i + 1]));
            int v2 = 0;
            bool o2 = false;
            if (parse_small_number_word(w2, v2, o2, true) && !o2 && v2 >= 0 && v2 <= 9) {
                for (int k = 0; k < rep; ++k)
                    out_digits += std::to_string(v2);
                ++num_digit_toks;
                i += 2;
                continue;
            }
        }
        int v = 0;
        bool is_ord = false;
        if (parse_small_number_word(w, v, is_ord, true) && !is_ord) {
            if (v >= 20 && v <= 90 && v % 10 == 0 && i + 1 < raw_toks.size()) {
                int v2 = 0;
                bool o2 = false;
                const std::string w2 = to_lower_ascii(strip_edge_punct(raw_toks[i + 1]));
                if (parse_small_number_word(w2, v2, o2, false) && !o2 && v2 >= 1 && v2 <= 9) {
                    out_digits += std::to_string(v + v2);
                    ++num_digit_toks;
                    i += 2;
                    continue;
                }
            }
            out_digits += std::to_string(v);
            ++num_digit_toks;
            ++i;
            continue;
        }
        return false;
    }
    return num_digit_toks > 0 && !out_digits.empty();
}

// ---------------------------------------------------------------------------
// Date / Time Parser
// ---------------------------------------------------------------------------
struct ParsedDateTime {
    int weekday = 0;   // 1..7
    int month = 0;     // 1..12
    int day = 0;       // 1..31
    int year = 0;      // 1900..2199
    int hour = -1;     // 0..23
    int minute = -1;   // 0..59 (0 when "3 PM", 20 when "4:20 AM")
    bool explicit_minute = false;
    int meridiem = 0;  // 1=AM, 2=PM
    bool valid = false;

    bool has_date() const { return month > 0 || weekday > 0 || year > 0; }
    bool has_time() const { return hour >= 0; }
};

inline bool parse_meridiem(const std::string& raw, int& out_m) {
    std::string c;
    for (char ch : raw) {
        if (is_ascii_alpha(ch))
            c.push_back(ascii_tolower(ch));
    }
    if (c == "am") {
        out_m = 1;
        return true;
    }
    if (c == "pm") {
        out_m = 2;
        return true;
    }
    return false;
}

inline ParsedDateTime parse_date_time(const std::string& text) {
    ParsedDateTime r;
    const auto raw_toks = split_ws(text);
    if (raw_toks.empty() || raw_toks.size() > 14)
        return r;

    // Flatten tokens, splitting "a.m." / "p.m." cleanly and keeping ":" and "/" intact
    std::vector<std::string> toks;
    toks.reserve(raw_toks.size() + 2);
    for (const auto& rt : raw_toks) {
        std::string t = to_lower_ascii(rt);
        // Strip leading/trailing comma/period EXCEPT keep a.m. / p.m.
        int m_test = 0;
        if (parse_meridiem(t, m_test)) {
            toks.push_back(m_test == 1 ? "am" : "pm");
            continue;
        }
        // Strip trailing punctuation
        while (!t.empty() && (t.back() == ',' || t.back() == '.' || t.back() == ';' || t.back() == '?' || t.back() == '!'))
            t.pop_back();
        while (!t.empty() && (t.front() == ',' || t.front() == '.' || t.front() == '('))
            t.erase(t.begin());
        if (!t.empty())
            toks.push_back(t);
    }
    if (toks.empty())
        return r;
    // Reject leading prose prepositions/verbs that precede an email/URL (e.g. "to ashland at...", "email D-P-H...")
    {
        static const std::unordered_set<std::string> kEmailLeadBlock = {
            "to", "from", "at", "in", "on", "by", "for", "of", "with", "via",
            "email", "mail", "send", "write", "contact", "tell", "copy", "went",
            "please", "and", "or", "the", "a", "an",
        };
        if (toks.size() >= 2 && kEmailLeadBlock.count(toks[0]) > 0)
            return r;
    }

    size_t i = 0;
    const size_t n = toks.size();
    bool saw_at = false;
    bool consumed_any = false;

    // Helper: parse 1 or 2 tokens as a number (e.g. "twenty" + "two" -> 22, "twenty" + "thirty-two" -> 2032)
    auto try_num = [&](size_t pos, int& val, bool& is_ord, size_t& adv, bool allow_oh = false) -> bool {
        if (pos >= n)
            return false;
        int v1 = 0;
        bool o1 = false;
        if (!parse_small_number_word(toks[pos], v1, o1, allow_oh))
            return false;
        if (!o1 && v1 >= 20 && v1 <= 90 && v1 % 10 == 0 && pos + 1 < n) {
            int v2 = 0;
            bool o2 = false;
            if (parse_small_number_word(toks[pos + 1], v2, o2, false) && v2 >= 1 && v2 <= 9) {
                val = v1 + v2;
                is_ord = o2;
                adv = 2;
                return true;
            }
        }
        val = v1;
        is_ord = o1;
        adv = 1;
        return true;
    };

    while (i < n) {
        const std::string& w = toks[i];

        // Connectors allowed INSIDE date/time expressions (never leading token 0!)
        if (i > 0 && i + 1 < n && (w == "at" || w == "on" || w == "of" || w == "the")) {
            if (w == "at")
                saw_at = true;
            ++i;
            continue;
        }

        // Handle "a m" / "p m" split across 2 tokens
        if (i + 1 < n && ((w == "a" && toks[i + 1] == "m") || (w == "p" && toks[i + 1] == "m"))) {
            if (r.meridiem != 0)
                return {};
            r.meridiem = (w == "a") ? 1 : 2;
            consumed_any = true;
            i += 2;
            continue;
        }
        if (w == "am" || w == "pm") {
            if (r.meridiem != 0)
                return {};
            r.meridiem = (w == "am") ? 1 : 2;
            consumed_any = true;
            ++i;
            continue;
        }

        // Weekday
        auto iw = weekday_map().find(w);
        if (iw != weekday_map().end() && r.weekday == 0) {
            r.weekday = iw->second;
            consumed_any = true;
            ++i;
            continue;
        }

        // Month name
        auto im = month_map().find(w);
        if (im != month_map().end() && r.month == 0) {
            r.month = im->second;
            consumed_any = true;
            ++i;
            continue;
        }

        // Slash numeric date: MM/DD/YYYY (e.g. "11/06/2032")
        if (w.find('/') != std::string::npos) {
            const size_t s1 = w.find('/');
            const size_t s2 = w.find('/', s1 + 1);
            if (s1 > 0 && s2 != std::string::npos && s2 > s1 + 1 && s2 + 1 < w.size() &&
                w.find('/', s2 + 1) == std::string::npos) {
                int a = 0, b = 0, c = 0;
                bool oa = false, ob = false, oc = false;
                if (parse_small_number_word(w.substr(0, s1), a, oa) &&
                    parse_small_number_word(w.substr(s1 + 1, s2 - s1 - 1), b, ob) &&
                    parse_small_number_word(w.substr(s2 + 1), c, oc) &&
                    a >= 1 && a <= 12 && b >= 1 && b <= 31 && c >= 1900 && c <= 2199) {
                    r.month = a;
                    r.day = b;
                    r.year = c;
                    consumed_any = true;
                    ++i;
                    continue;
                }
            }
            return {};
        }

        // Colon clock time: H:MM (e.g. "8:40", "3:20", "4:20")
        if (w.find(':') != std::string::npos) {
            const size_t cpos = w.find(':');
            if (cpos > 0 && cpos + 2 < w.size() && w.find(':', cpos + 1) == std::string::npos) {
                std::string hs = w.substr(0, cpos);
                std::string ms = w.substr(cpos + 1);
                // Strip attached am/pm e.g. "8:40am"
                int att_m = 0;
                if (ms.size() >= 4 && parse_meridiem(ms.substr(ms.size() - 2), att_m)) {
                    ms = ms.substr(0, ms.size() - 2);
                }
                int hv = 0, mv = 0;
                bool oh = false, om = false;
                if (parse_small_number_word(hs, hv, oh) && !oh &&
                    parse_small_number_word(ms, mv, om) && !om &&
                    hv >= 0 && hv <= 23 && mv >= 0 && mv <= 59 && r.hour < 0) {
                    r.hour = hv;
                    r.minute = mv;
                    r.explicit_minute = true;
                    if (att_m != 0)
                        r.meridiem = att_m;
                    consumed_any = true;
                    ++i;
                    continue;
                }
            }
            return {};
        }

        // Numeric tokens (day, year, spoken numeric date, or spoken clock time)
        int val = 0;
        bool is_ord = false;
        size_t adv = 0;
        if (try_num(i, val, is_ord, adv, r.hour >= 0 || (r.month > 0 && r.day == 0))) {
            // Check 4-digit year (e.g. "2030", "2032")
            if (!is_ord && val >= 1900 && val <= 2199 && r.year == 0) {
                r.year = val;
                consumed_any = true;
                i += adv;
                continue;
            }
            // Check spoken 2+2 year like "twenty thirty-two" / "twenty thirty" (only if month/day already parsed)
            if (!is_ord && (val == 19 || val == 20) && r.year == 0 && r.month > 0 && i + adv < n) {
                int y2 = 0;
                bool oy2 = false;
                size_t adv2 = 0;
                if (try_num(i + adv, y2, oy2, adv2, true) && !oy2 && y2 >= 0 && y2 <= 99) {
                    r.year = val * 100 + y2;
                    consumed_any = true;
                    i += adv + adv2;
                    continue;
                }
            }
            // Check spoken MM DD YYYY numeric date like "eleven zero six 2032"
            if (!is_ord && r.month == 0 && r.day == 0 && r.year == 0 && !saw_at && val >= 1 && val <= 12 &&
                i + adv < n) {
                // Next token(s) could be "zero six" (day=6) followed by year 1900..2199
                size_t p2 = i + adv;
                int d_val = -1;
                size_t d_adv = 0;
                if (p2 + 1 < n && (toks[p2] == "zero" || toks[p2] == "oh" || toks[p2] == "o")) {
                    int dv = 0;
                    bool od = false;
                    size_t da = 0;
                    if (try_num(p2 + 1, dv, od, da, false) && dv >= 1 && dv <= 9) {
                        d_val = dv;
                        d_adv = 1 + da;
                    }
                } else {
                    int dv = 0;
                    bool od = false;
                    size_t da = 0;
                    if (try_num(p2, dv, od, da, false) && dv >= 1 && dv <= 31) {
                        d_val = dv;
                        d_adv = da;
                    }
                }
                if (d_val >= 1 && p2 + d_adv < n) {
                    int yv = 0;
                    bool oy = false;
                    size_t ya = 0;
                    if (try_num(p2 + d_adv, yv, oy, ya, false) && !oy && yv >= 1900 && yv <= 2199) {
                        r.month = val;
                        r.day = d_val;
                        r.year = yv;
                        consumed_any = true;
                        i = p2 + d_adv + ya;
                        continue;
                    }
                }
            }
            // Check day before month (Commonwealth/UK/Indian/EU order: "2nd January", "2nd of January", "15 March")
            if (r.month == 0 && r.day == 0 && !saw_at && val >= 1 && val <= 31) {
                size_t m_idx = i + adv;
                if (m_idx < n && toks[m_idx] == "of")
                    ++m_idx;
                if (m_idx < n) {
                    auto im2 = month_map().find(toks[m_idx]);
                    if (im2 != month_map().end()) {
                        r.day = val;
                        r.month = im2->second;
                        consumed_any = true;
                        i = m_idx + 1;
                        continue;
                    }
                }
            }
            // Check day after month (e.g. "November 3rd", "December thirtieth")
            if (r.month > 0 && r.day == 0 && !saw_at && val >= 1 && val <= 31) {
                r.day = val;
                consumed_any = true;
                i += adv;
                continue;
            }
            // Check time: after "at", OR followed directly by minute/meridiem (e.g. "four twenty a.m.", "3 PM")
            if (!is_ord && r.hour < 0 && val >= 1 && val <= 12) {
                const size_t after_h = i + adv;
                // Check "four twenty am" / "eight oh five am" / "3 pm"
                if (after_h < n && (toks[after_h] == "am" || toks[after_h] == "pm" ||
                                    (after_h + 1 < n && ((toks[after_h] == "a" && toks[after_h + 1] == "m") ||
                                                         (toks[after_h] == "p" && toks[after_h + 1] == "m"))))) {
                    r.hour = val;
                    r.minute = 0;
                    consumed_any = true;
                    i = after_h;
                    continue;
                }
                // Check "eight oh five" or "four twenty" followed by meridiem
                if (after_h < n) {
                    int mv = -1;
                    size_t madv = 0;
                    if (after_h + 1 < n && (toks[after_h] == "oh" || toks[after_h] == "o" || toks[after_h] == "zero")) {
                        int d1 = 0;
                        bool od1 = false;
                        size_t a1 = 0;
                        if (try_num(after_h + 1, d1, od1, a1, false) && !od1 && d1 >= 0 && d1 <= 9) {
                            mv = d1;
                            madv = 1 + a1;
                        }
                    } else {
                        int d1 = 0;
                        bool od1 = false;
                        size_t a1 = 0;
                        if (try_num(after_h, d1, od1, a1, false) && !od1 && d1 >= 10 && d1 <= 59) {
                            mv = d1;
                            madv = a1;
                        }
                    }
                    if (mv >= 0) {
                        const size_t after_m = after_h + madv;
                        bool has_mer_next = (after_m < n && (toks[after_m] == "am" || toks[after_m] == "pm" ||
                                             (after_m + 1 < n && ((toks[after_m] == "a" && toks[after_m + 1] == "m") ||
                                                                  (toks[after_m] == "p" && toks[after_m + 1] == "m")))));
                        if (saw_at || has_mer_next) {
                            r.hour = val;
                            r.minute = mv;
                            r.explicit_minute = true;
                            consumed_any = true;
                            i = after_m;
                            continue;
                        }
                    }
                }
            }
            return {};
        }

        // Unknown non-date/time token -> reject strict parse!
        return {};
    }

    // Must contain at least a genuine date or time structure (not a bare single number/word!)
    const bool has_real_date = (r.month > 0 && (r.day > 0 || r.year > 0));
    const bool has_real_time = (r.hour >= 0 && (r.meridiem > 0 || r.explicit_minute));
    if (consumed_any && (has_real_date || has_real_time))
        r.valid = true;
    return r;
}

inline bool date_times_equivalent(const ParsedDateTime& a, const ParsedDateTime& b) {
    if (!a.valid || !b.valid)
        return false;
    return a.weekday == b.weekday && a.month == b.month && a.day == b.day && a.year == b.year &&
           a.hour == b.hour && a.minute == b.minute && a.meridiem == b.meridiem;
}

// ---------------------------------------------------------------------------
// Email / URL Parser
// ---------------------------------------------------------------------------
struct ParsedEmailUrl {
    bool valid = false;
    bool is_email = false;
    std::string local_raw;       // lowercase local part with separators preserved (e.g. "i_suon33")
    std::string local_compact;   // lowercase alnum-only local part (e.g. "isuon33")
    std::string local_digits;    // digit sequence in local part (e.g. "33", "09")
    std::string domain_raw;      // lowercase domain with dots (e.g. "ledgerly.io")
    std::string domain_compact;  // lowercase alnum domain (e.g. "ledgerlyio")
    std::string tld;             // e.g. "com", "io", "travel"
    bool has_underscore = false;
};

inline bool is_valid_tld(const std::string& t) {
    return common_tlds().count(to_lower_ascii(t)) > 0;
}

inline ParsedEmailUrl parse_written_email_url(const std::string& text) {
    ParsedEmailUrl r;
    std::string s = to_lower_ascii(collapse_ws(text));
    if (s.empty() || s.find(' ') != std::string::npos)
        return r;
    while (!s.empty() && (s.back() == ',' || s.back() == '.' || s.back() == ';' || s.back() == '?' || s.back() == '!'))
        s.pop_back();
    const size_t at = s.find('@');
    if (at != std::string::npos) {
        if (at == 0 || at + 3 >= s.size() || s.find('@', at + 1) != std::string::npos)
            return r;
        const std::string loc = s.substr(0, at);
        const std::string dom = s.substr(at + 1);
        const size_t dot = dom.rfind('.');
        if (dot == std::string::npos || dot == 0 || dot + 2 > dom.size())
            return r;
        const std::string tld = dom.substr(dot + 1);
        if (!is_valid_tld(tld))
            return r;
        r.valid = true;
        r.is_email = true;
        r.local_raw = loc;
        r.domain_raw = dom;
        r.tld = tld;
        r.has_underscore = (loc.find('_') != std::string::npos);
        for (char c : loc) {
            if (is_ascii_alnum(c))
                r.local_compact.push_back(c);
            if (is_ascii_digit(c))
                r.local_digits.push_back(c);
        }
        for (char c : dom)
            if (is_ascii_alnum(c))
                r.domain_compact.push_back(c);
        return r;
    }
    // Check domain/URL like "Trip.com", "CDPROJEKT.com"
    const size_t dot = s.rfind('.');
    if (dot != std::string::npos && dot >= 2 && dot + 2 <= s.size()) {
        const std::string tld = s.substr(dot + 1);
        if (is_valid_tld(tld)) {
            bool all_ok = true;
            for (char c : s) {
                if (!(is_ascii_alnum(c) || c == '.' || c == '-' || c == '/')) {
                    all_ok = false;
                    break;
                }
            }
            if (all_ok) {
                r.valid = true;
                r.is_email = false;
                r.domain_raw = s;
                r.tld = tld;
                for (char c : s)
                    if (is_ascii_alnum(c))
                        r.domain_compact.push_back(c);
            }
        }
    }
    return r;
}

// Parse a spoken or mixed written/spoken email/URL span (e.g. "V underscore MIAH67 at SkywayAir.com",
// "D underscore Fillogin twenty four at the rate. Ledgurley.io", "jolie.annis at stayeasy.travel",
// "D-P-H-I-L-O-G-E-N-E-24 at L-E-D-G-E-R-L-Y dot IO", "Trip dot com").
inline ParsedEmailUrl parse_spoken_email_url(const std::string& text) {
    // First try direct written email/URL
    ParsedEmailUrl direct = parse_written_email_url(text);
    if (direct.valid)
        return direct;

    ParsedEmailUrl r;
    const auto raw_toks = split_ws(text);
    if (raw_toks.empty() || raw_toks.size() > 16)
        return r;

    // Normalize tokens into a flat symbol stream
    std::vector<std::string> toks;
    toks.reserve(raw_toks.size() + 4);
    for (const auto& rt : raw_toks) {
        std::string t = to_lower_ascii(rt);
        while (!t.empty() && (t.back() == ',' || t.back() == ';' || t.back() == '?' || t.back() == '!'))
            t.pop_back();
        // Keep internal dots (like "skywayair.com"), strip trailing sentence period
        if (t.size() > 1 && t.back() == '.')
            t.pop_back();
        if (!t.empty())
            toks.push_back(t);
    }
    if (toks.empty())
        return r;
    // Reject leading prose prepositions/verbs that precede an email/URL (e.g. "to ashland at...", "email D-P-H...")
    {
        static const std::unordered_set<std::string> kEmailLeadBlock = {
            "to", "from", "at", "in", "on", "by", "for", "of", "with", "via",
            "email", "mail", "send", "write", "contact", "tell", "copy", "went",
            "please", "and", "or", "the", "a", "an",
        };
        if (toks.size() >= 2 && kEmailLeadBlock.count(toks[0]) > 0)
            return r;
    }

    // Find '@' or spoken "at" / "at the rate" (possibly attached as "ratequailpost.com")
    int at_idx = -1;
    int at_len = 0;
    std::string at_tail; // leftover domain attached to "rate..."
    for (size_t i = 0; i < toks.size(); ++i) {
        if (toks[i].find('@') != std::string::npos) {
            // Token itself contains '@' (e.g. "ulysses.volunteer@claimsfast.net" with trailing words? shouldn't happen)
            if (toks.size() == 1)
                return parse_written_email_url(toks[0]);
            at_idx = (int)i;
            at_len = 1;
            break;
        }
        if (toks[i] == "at" && i > 0 && i + 1 < toks.size()) {
            if (i + 2 < toks.size() && toks[i + 1] == "the" && (toks[i + 2] == "rate" || toks[i + 2] == "red")) {
                if (i + 3 < toks.size()) {
                    at_idx = (int)i;
                    at_len = 3;
                    if (toks[i + 2] == "rate" && i + 3 < toks.size() && toks[i + 3] == "of")
                        at_len = 4;
                    break;
                }
            } else if (i + 2 < toks.size() && toks[i + 1] == "the" && toks[i + 2].rfind("rate", 0) == 0 &&
                       toks[i + 2].size() > 4) {
                at_idx = (int)i;
                at_len = 3;
                at_tail = toks[i + 2].substr(4);
                break;
            } else {
                at_idx = (int)i;
                at_len = 1;
                break;
            }
        }
    }

    auto assemble_part = [](const std::vector<std::string>& part_toks, bool is_domain) -> std::string {
        std::string out;
        size_t i = 0;
        while (i < part_toks.size()) {
            const std::string& w = part_toks[i];
            if (w == "underscore") {
                out.push_back('_');
                ++i;
                continue;
            }
            if (w == "dot" || w == "point") {
                out.push_back('.');
                ++i;
                continue;
            }
            if (w == "dash" || w == "hyphen") {
                out.push_back('-');
                ++i;
                continue;
            }
            // Collapse hyphen-spelled letters like "d-p-h-i-l-o-g-e-n-e-24" or "l-e-d-g-e-r-l-y"
            if (w.find('-') != std::string::npos && w.size() >= 5) {
                bool spelled = true;
                int single_cnt = 0;
                std::string collapsed;
                size_t p = 0;
                while (p < w.size()) {
                    size_t q = w.find('-', p);
                    if (q == std::string::npos)
                        q = w.size();
                    const std::string seg = w.substr(p, q - p);
                    if (seg.size() == 1 && is_ascii_alpha(seg[0])) {
                        ++single_cnt;
                        collapsed += seg;
                    } else if (!seg.empty() && std::all_of(seg.begin(), seg.end(), is_ascii_digit)) {
                        collapsed += seg;
                    } else {
                        spelled = false;
                        break;
                    }
                    p = (q < w.size()) ? q + 1 : w.size();
                }
                if (spelled && single_cnt >= 3) {
                    out += collapsed;
                    ++i;
                    continue;
                }
            }
            // Check spoken digits / two-digit numbers (in local part or spelled numbers)
            if (!is_domain) {
                int v = 0;
                bool is_ord = false;
                if (parse_small_number_word(w, v, is_ord, false) && !is_ord) {
                    if (v >= 20 && v <= 90 && v % 10 == 0 && i + 1 < part_toks.size()) {
                        int v2 = 0;
                        bool o2 = false;
                        if (parse_small_number_word(part_toks[i + 1], v2, o2, false) && !o2 && v2 >= 1 && v2 <= 9) {
                            out += std::to_string(v + v2);
                            i += 2;
                            continue;
                        }
                    }
                    out += std::to_string(v);
                    ++i;
                    continue;
                }
            }
            out += w;
            ++i;
        }
        return out;
    };

    if (at_idx >= 0) {
        std::vector<std::string> left_toks(toks.begin(), toks.begin() + at_idx);
        std::vector<std::string> right_toks;
        if (toks[at_idx].find('@') != std::string::npos) {
            const size_t ap = toks[at_idx].find('@');
            if (ap > 0)
                left_toks.push_back(toks[at_idx].substr(0, ap));
            if (ap + 1 < toks[at_idx].size())
                right_toks.push_back(toks[at_idx].substr(ap + 1));
            for (size_t k = (size_t)at_idx + 1; k < toks.size(); ++k)
                right_toks.push_back(toks[k]);
        } else {
            if (!at_tail.empty())
                right_toks.push_back(at_tail);
            for (size_t k = (size_t)(at_idx + at_len); k < toks.size(); ++k)
                right_toks.push_back(toks[k]);
        }
        if (left_toks.empty() || right_toks.empty())
            return r;

        std::string loc = assemble_part(left_toks, false);
        std::string dom = assemble_part(right_toks, true);
        if (loc.empty() || dom.empty())
            return r;

        // Require either a valid TLD dot in domain OR spoken "at" + plausible domain for anchored matching
        const size_t dot = dom.rfind('.');
        std::string tld;
        if (dot != std::string::npos && dot > 0 && dot + 2 <= dom.size()) {
            const std::string cand_tld = dom.substr(dot + 1);
            if (is_valid_tld(cand_tld))
                tld = cand_tld;
        }
        r.valid = true;
        r.is_email = true;
        r.local_raw = loc;
        r.domain_raw = dom;
        r.tld = tld;
        r.has_underscore = (loc.find('_') != std::string::npos);
        for (char c : loc) {
            if (is_ascii_alnum(c))
                r.local_compact.push_back(c);
            if (is_ascii_digit(c))
                r.local_digits.push_back(c);
        }
        for (char c : dom)
            if (is_ascii_alnum(c))
                r.domain_compact.push_back(c);
        return r;
    }

    // Check spoken URL like "Trip dot com", "CD Projekt dot com"
    bool has_dot_word = false;
    for (const auto& t : toks)
        if (t == "dot")
            has_dot_word = true;
    if (has_dot_word) {
        const std::string assembled = assemble_part(toks, true);
        const size_t dot = assembled.rfind('.');
        if (dot != std::string::npos && dot >= 2 && dot + 2 <= assembled.size()) {
            const std::string tld = assembled.substr(dot + 1);
            if (is_valid_tld(tld)) {
                r.valid = true;
                r.is_email = false;
                r.domain_raw = assembled;
                r.tld = tld;
                for (char c : assembled)
                    if (is_ascii_alnum(c))
                        r.domain_compact.push_back(c);
                return r;
            }
        }
    }
    return r;
}

// ---------------------------------------------------------------------------
// Place (City, ST) & Address Normalization
// ---------------------------------------------------------------------------
struct ParsedPlaceAddress {
    bool valid = false;
    bool has_state = false;
    bool has_street_number = false;
    bool has_street_suffix = false;
    std::string state_abbrev;            // e.g. "TX", "OK", "NY"
    std::vector<std::string> num_tokens; // protected numbers/suite/zip (e.g. ["7363", "7v", "73569"])
    std::vector<std::string> words;      // normalized lexical words (street/city/suffix)
    std::string joined;                  // canonical normalized string for exact/phonetic compare
};

inline bool is_street_num_or_unit(const std::string& tok) {
    if (tok.empty())
        return false;
    int d = 0, a = 0;
    for (char c : tok) {
        if (is_ascii_digit(c))
            ++d;
        else if (is_ascii_alpha(c))
            ++a;
        else
            return false;
    }
    return d > 0 && (a == 0 || (d <= 4 && a == 1));
}

inline ParsedPlaceAddress parse_place_address(const std::string& text, bool is_candidate) {
    ParsedPlaceAddress r;
    const auto raw_toks = split_ws(text);
    if (raw_toks.size() < 2 || raw_toks.size() > 18)
        return r;

    // First clean tokens while remembering comma/capitalization clues
    struct TokInfo {
        std::string raw;
        std::string low;
        bool had_comma_before = false;
        bool all_upper = false;
    };
    std::vector<TokInfo> toks;
    toks.reserve(raw_toks.size());
    bool prev_ended_comma = false;
    for (const auto& rt : raw_toks) {
        const bool ends_comma = (!rt.empty() && rt.back() == ',');
        std::string cl = strip_edge_punct(rt);
        if (cl.empty()) {
            prev_ended_comma = ends_comma;
            continue;
        }
        bool au = true;
        int n_alpha = 0;
        for (char c : cl) {
            if (is_ascii_alpha(c)) {
                ++n_alpha;
                if (!is_ascii_upper(c))
                    au = false;
            }
        }
        toks.push_back({cl, to_lower_ascii(cl), prev_ended_comma, n_alpha >= 2 && au});
        prev_ended_comma = ends_comma;
    }
    if (toks.size() < 2)
        return r;
    // Reject leading prose prepositions/articles on baseline spans (e.g. "in Roseville, California", "at 7363...")
    if (!is_candidate) {
        static const std::unordered_set<std::string> kAddrLeadBlock = {
            "in", "at", "to", "from", "of", "on", "near", "around", "by", "for", "with",
            "into", "over", "under", "about", "through", "the", "a", "an", "and", "or",
            "is", "are", "was", "were", "that", "this", "our", "your", "my", "their",
            "his", "her", "home", "office", "lab", "clinic", "hospital", "address",
        };
        if (kAddrLeadBlock.count(toks[0].low) > 0)
            return r;
    }

    // Merge spelled 2-letter state codes like "M." "N." or "W." "V." or "S." "C." near end
    std::vector<TokInfo> merged;
    merged.reserve(toks.size());
    for (size_t i = 0; i < toks.size(); ++i) {
        if (i + 1 < toks.size() && toks[i].low.size() == 1 && is_ascii_alpha(toks[i].low[0]) &&
            toks[i + 1].low.size() == 1 && is_ascii_alpha(toks[i + 1].low[0])) {
            const std::string pair_up = {ascii_toupper(toks[i].low[0]), ascii_toupper(toks[i + 1].low[0])};
            if (us_state_abbrev_to_name().count(pair_up) > 0 && i >= 1) {
                merged.push_back({pair_up, to_lower_ascii(pair_up), toks[i].had_comma_before, true});
                ++i;
                continue;
            }
        }
        // Handle "M.N." / "W.V." single token with internal period
        if (toks[i].low.size() == 3 && is_ascii_alpha(toks[i].low[0]) && toks[i].low[1] == '.' &&
            is_ascii_alpha(toks[i].low[2])) {
            const std::string pair_up = {ascii_toupper(toks[i].low[0]), ascii_toupper(toks[i].low[2])};
            if (us_state_abbrev_to_name().count(pair_up) > 0 && i >= 1) {
                merged.push_back({pair_up, to_lower_ascii(pair_up), toks[i].had_comma_before, true});
                continue;
            }
        }
        // Handle glued State+ZIP token like "WV24954" or "MN55373" (2 US state letters + 5 digits)
        if (i >= 1 && toks[i].low.size() == 7 && is_ascii_alpha(toks[i].low[0]) && is_ascii_alpha(toks[i].low[1]) &&
            std::all_of(toks[i].low.begin() + 2, toks[i].low.end(), is_ascii_digit)) {
            const std::string pair_up = {ascii_toupper(toks[i].low[0]), ascii_toupper(toks[i].low[1])};
            if (us_state_abbrev_to_name().count(pair_up) > 0) {
                merged.push_back({pair_up, to_lower_ascii(pair_up), toks[i].had_comma_before, true});
                const std::string zip_s = toks[i].low.substr(2);
                merged.push_back({zip_s, zip_s, false, false});
                continue;
            }
        }
        merged.push_back(toks[i]);
    }

    // Parse tokens, coalescing spoken digits (e.g. "four eight six nine" -> "4869", "seven b" -> "7b")
    size_t i = 0;
    while (i < merged.size()) {
        // Check 2-word US state name (e.g. "new york", "west virginia", "north carolina", "south dakota")
        if (i >= 1 && i + 1 < merged.size()) {
            const std::string two = merged[i].low + " " + merged[i + 1].low;
            auto it2 = us_state_name_to_abbrev().find(two);
            if (it2 != us_state_name_to_abbrev().end()) {
                const bool at_tail = (i + 2 == merged.size());
                bool before_zip = false;
                if (!at_tail) {
                    std::vector<std::string> tail_toks;
                    for (size_t k = i + 2; k < merged.size(); ++k)
                        tail_toks.push_back(merged[k].low);
                    std::string zdig;
                    if (extract_spoken_digits_strict(tail_toks, zdig) && zdig.size() == 5)
                        before_zip = true;
                }
                if (at_tail || before_zip) {
                    r.has_state = true;
                    r.state_abbrev = it2->second;
                    r.words.push_back(to_lower_ascii(it2->second));
                    i += 2;
                    continue;
                }
            }
        }
        // Check 1-word US state name (after at least 1 city/address word)
        if (i >= 1) {
            auto it1 = us_state_name_to_abbrev().find(merged[i].low);
            if (it1 != us_state_name_to_abbrev().end() && (i + 1 == merged.size() || i + 2 <= merged.size())) {
                // Only treat as state if at end or followed by a 5-digit ZIP (written or spoken)
                bool at_tail = (i + 1 == merged.size());
                bool before_zip = false;
                if (!at_tail) {
                    std::vector<std::string> tail_toks;
                    for (size_t k = i + 1; k < merged.size(); ++k)
                        tail_toks.push_back(merged[k].low);
                    std::string zdig;
                    if (extract_spoken_digits_strict(tail_toks, zdig) && zdig.size() == 5)
                        before_zip = true;
                }
                if (at_tail || before_zip) {
                    r.has_state = true;
                    r.state_abbrev = it1->second;
                    r.words.push_back(to_lower_ascii(it1->second));
                    ++i;
                    continue;
                }
            }
        }
        // Check 2-letter uppercase state abbreviation in geographic slot (after comma or before 5-digit ZIP, never pos 0)
        if (i >= 1 && merged[i].low.size() == 2 && merged[i].all_upper) {
            const std::string up = to_upper_ascii(merged[i].low);
            if (us_state_abbrev_to_name().count(up) > 0) {
                bool at_tail = (i + 1 == merged.size());
                bool before_zip = false;
                if (!at_tail) {
                    std::vector<std::string> tail_toks;
                    for (size_t k = i + 1; k < merged.size(); ++k)
                        tail_toks.push_back(merged[k].low);
                    std::string zdig;
                    if (extract_spoken_digits_strict(tail_toks, zdig) && zdig.size() == 5)
                        before_zip = true;
                }
                if ((merged[i].had_comma_before || before_zip || !is_candidate) && (at_tail || before_zip)) {
                    r.has_state = true;
                    r.state_abbrev = up;
                    r.words.push_back(merged[i].low);
                    ++i;
                    continue;
                }
            }
        }

        // Check spoken digit run (e.g. "four eight six nine" -> "4869", "two four nine five four" -> "24954",
        // "forty six eighty seven" -> "4687", "seven b" -> "7b", "four c" -> "4c", "for c" after "suite"!)
        {
            const bool after_unit = (!r.words.empty() && (r.words.back() == "suite" || r.words.back() == "apartment" ||
                                                          r.words.back() == "unit" || r.words.back() == "building"));
            // Special ASR homophone: "Suite for C" -> "Suite 4C"
            if (after_unit && (merged[i].low == "for" || merged[i].low == "four") && i + 1 < merged.size() &&
                merged[i + 1].low.size() == 1 && is_ascii_alpha(merged[i + 1].low[0])) {
                const std::string u = "4" + merged[i + 1].low;
                r.num_tokens.push_back(u);
                r.words.push_back(u);
                i += 2;
                continue;
            }
            size_t j = i;
            std::vector<std::string> d_run;
            while (j < merged.size()) {
                int v = 0;
                bool is_ord = false;
                if (parse_small_number_word(merged[j].low, v, is_ord, !d_run.empty()) && !is_ord) {
                    d_run.push_back(merged[j].low);
                    ++j;
                } else {
                    break;
                }
            }
            if (!d_run.empty()) {
                std::string dig;
                if (extract_spoken_digits_strict(d_run, dig)) {
                    // Check trailing single letter unit like "seven b" -> "7b" right after suite/unit
                    if (after_unit && dig.size() <= 3 && j < merged.size() && merged[j].low.size() == 1 &&
                        is_ascii_alpha(merged[j].low[0])) {
                        dig += merged[j].low;
                        ++j;
                    }
                    if (r.words.empty() && dig.size() >= 2)
                        r.has_street_number = true;
                    r.num_tokens.push_back(dig);
                    r.words.push_back(dig);
                    i = j;
                    continue;
                }
            }
        }

        // Literal alphanumeric street/suite number (e.g. "7363", "7V", "4C", "73569")
        if (is_street_num_or_unit(merged[i].low)) {
            if (r.words.empty())
                r.has_street_number = true;
            r.num_tokens.push_back(merged[i].low);
            r.words.push_back(merged[i].low);
            ++i;
            continue;
        }

        // Street / unit suffix canonicalization (never expand "st" at position 0 or before a capitalized name)
        auto isf = street_full_to_canon().find(merged[i].low);
        if (isf != street_full_to_canon().end() && !(merged[i].low == "st" && i == 0)) {
            r.has_street_suffix = true;
            r.words.push_back(isf->second);
            ++i;
            continue;
        }

        // Directionals (only after street number or before street name in an address)
        if (r.has_street_number && (merged[i].low == "n" || merged[i].low == "s" || merged[i].low == "e" || merged[i].low == "w")) {
            const char c = merged[i].low[0];
            r.words.push_back(c == 'n' ? "north" : c == 's' ? "south" : c == 'e' ? "east" : "west");
            ++i;
            continue;
        }

        r.words.push_back(merged[i].low);
        ++i;
    }

    // Valid structured place/address requires:
    //  - a US state in geographic slot (e.g. "Pearland, TX", "6845 Sousley Street, Glendale, AZ"), OR
    //  - a leading street number + street suffix (e.g. "623 Elm Avenue", "425 Hill Way")
    if ((r.has_state && r.words.size() >= 2) || (r.has_street_number && r.has_street_suffix && r.words.size() >= 3)) {
        r.valid = true;
        for (size_t k = 0; k < r.words.size(); ++k) {
            if (k > 0)
                r.joined.push_back(' ');
            r.joined += r.words[k];
        }
    }
    return r;
}

// ---------------------------------------------------------------------------
// Currency / Unit / Number-Amount Parser (e.g. "$0.53" <-> "53 cents", "22 ms" <-> "22 milliseconds")
// ---------------------------------------------------------------------------
struct ParsedAmount {
    bool valid = false;
    std::string unit;     // "usd", "ms", "gb", "mb", "kb", "tb", "psi", "units", "hz", "khz", "mhz", "%"
    int64_t scaled = 0;   // cents for USD, x1000 for general decimals
};

inline bool parse_decimal_scaled(const std::string& num_str, int64_t& out_scaled, int scale_digits) {
    std::string clean;
    for (char c : num_str)
        if (c != ',')
            clean.push_back(c);
    if (clean.empty())
        return false;
    const size_t dot = clean.find('.');
    std::string whole = (dot == std::string::npos) ? clean : clean.substr(0, dot);
    std::string frac = (dot == std::string::npos) ? "" : clean.substr(dot + 1);
    if (whole.empty())
        whole = "0";
    if (!std::all_of(whole.begin(), whole.end(), is_ascii_digit) ||
        !std::all_of(frac.begin(), frac.end(), is_ascii_digit))
        return false;
    if (whole.size() > 10 || frac.size() > (size_t)scale_digits)
        return false;
    int64_t w = std::stoll(whole);
    int64_t mul = 1;
    for (int k = 0; k < scale_digits; ++k)
        mul *= 10;
    while ((int)frac.size() < scale_digits)
        frac.push_back('0');
    int64_t f = frac.empty() ? 0 : std::stoll(frac);
    out_scaled = w * mul + f;
    return true;
}

inline ParsedAmount parse_amount(const std::string& text) {
    ParsedAmount r;
    const auto raw_toks = split_ws(text);
    if (raw_toks.empty() || raw_toks.size() > 8)
        return r;

    // Direct "$X.YY" or "$X,YYY"
    if (raw_toks.size() == 1 && raw_toks[0].size() >= 2 && raw_toks[0][0] == '$') {
        int64_t sc = 0;
        if (parse_decimal_scaled(strip_edge_punct(raw_toks[0].substr(1)), sc, 2)) {
            r.valid = true;
            r.unit = "usd";
            r.scaled = sc;
        }
        return r;
    }

    // Spoken / written "<num> <unit>" (e.g. "53 cents", "5 dollars 16 cents", "22 ms", "22 milliseconds", "72 gigabytes")
    std::vector<std::string> toks;
    for (const auto& rt : raw_toks) {
        std::string w = to_lower_ascii(strip_edge_punct(rt));
        if (!w.empty())
            toks.push_back(w);
    }
    if (toks.size() < 2)
        return r;

    static const std::unordered_map<std::string, std::string> kUnitMap = {
        {"ms", "ms"}, {"millisecond", "ms"}, {"milliseconds", "ms"},
        {"gb", "gb"}, {"gigabyte", "gb"}, {"gigabytes", "gb"},
        {"mb", "mb"}, {"megabyte", "mb"}, {"megabytes", "mb"},
        {"kb", "kb"}, {"kilobyte", "kb"}, {"kilobytes", "kb"},
        {"tb", "tb"}, {"terabyte", "tb"}, {"terabytes", "tb"},
        {"psi", "psi"}, {"unit", "units"}, {"units", "units"},
        {"percent", "%"}, {"%", "%"},
        {"dollar", "usd_d"}, {"dollars", "usd_d"}, {"cent", "usd_c"}, {"cents", "usd_c"},
    };

    // Check "X cents"
    if (toks.size() == 2 && (toks[1] == "cent" || toks[1] == "cents")) {
        int64_t sc = 0;
        if (parse_decimal_scaled(toks[0], sc, 0) && sc >= 0 && sc < 10000) {
            r.valid = true;
            r.unit = "usd";
            r.scaled = sc;
            return r;
        }
    }
    // Check "X dollars [and] Y cents"
    if (toks.size() >= 4 && (toks[1] == "dollar" || toks[1] == "dollars") &&
        (toks.back() == "cent" || toks.back() == "cents")) {
        size_t ci = (toks[2] == "and") ? 3 : 2;
        if (ci + 2 == toks.size()) {
            int64_t d = 0, c = 0;
            if (parse_decimal_scaled(toks[0], d, 0) && parse_decimal_scaled(toks[ci], c, 0) && c >= 0 && c < 100) {
                r.valid = true;
                r.unit = "usd";
                r.scaled = d * 100 + c;
                return r;
            }
        }
    }
    // Check "X dollars"
    if (toks.size() == 2 && (toks[1] == "dollar" || toks[1] == "dollars")) {
        int64_t sc = 0;
        if (parse_decimal_scaled(toks[0], sc, 2)) {
            r.valid = true;
            r.unit = "usd";
            r.scaled = sc;
            return r;
        }
    }
    // Check "<num> <unit>" (e.g. "22 ms" / "22 milliseconds")
    if (toks.size() == 2) {
        auto iu = kUnitMap.find(toks[1]);
        if (iu != kUnitMap.end() && iu->second != "usd_d" && iu->second != "usd_c") {
            int64_t sc = 0;
            if (parse_decimal_scaled(toks[0], sc, 3)) {
                r.valid = true;
                r.unit = iu->second;
                r.scaled = sc;
                return r;
            }
        }
    }
    return r;
}

// Check if candidate is a pure digit/phone sequence (digits + spaces/hyphens/parens/dots, >= 4 digits)
inline bool parse_digit_sequence_cand(const std::string& text, std::string& out_digits) {
    out_digits.clear();
    int n_sep = 0;
    for (char c : text) {
        if (is_ascii_digit(c))
            out_digits.push_back(c);
        else if (c == ' ' || c == '-' || c == '(' || c == ')' || c == '.')
            ++n_sep;
        else
            return false;
    }
    // Require >= 4 digits (or >= 3 with separator) so single small numbers never trigger
    return out_digits.size() >= 4 && (n_sep > 0 || out_digits.size() >= 4);
}

// Check if candidate is an alphanumeric code (e.g. "S92.144G", "MS-12814", "GIG", "KAU", "NPM")
inline bool parse_alnum_code_cand(const std::string& text, std::string& out_compact_low) {
    out_compact_low.clear();
    if (text.empty() || text.size() > 20 || text.find(' ') != std::string::npos)
        return false;
    int n_upper = 0, n_lower = 0, n_digit = 0;
    for (char c : text) {
        if (is_ascii_upper(c)) {
            ++n_upper;
            out_compact_low.push_back(ascii_tolower(c));
        } else if (is_ascii_lower(c)) {
            ++n_lower;
            out_compact_low.push_back(c);
        } else if (is_ascii_digit(c)) {
            ++n_digit;
            out_compact_low.push_back(c);
        } else if (c == '-' || c == '.' || c == '/') {
            continue;
        } else {
            return false;
        }
    }
    if (out_compact_low.size() < 3)
        return false;
    // Must be all-uppercase (acronym/code like "GIG", "QYYY") or mixed uppercase+digits ("S92.144G", "MS-12814")
    return n_lower == 0 && (n_upper >= 3 || (n_upper >= 1 && n_digit >= 2));
}

} // namespace detail

// Classify the structured type of a dictionary term (used at compile time in VerifiedIndex).
inline StructuredKind classify_structured_term(const std::string& term, const std::string& lang) {
    if (detail::parse_written_email_url(term).valid)
        return StructuredKind::EmailUrl;
    if (!detail::is_english_like_lang(lang))
        return StructuredKind::None;
    if (detail::parse_date_time(term).valid)
        return StructuredKind::DateTime;
    if (detail::parse_place_address(term, true).valid)
        return StructuredKind::PlaceAddress;
    std::string tmp;
    if (detail::parse_digit_sequence_cand(term, tmp))
        return StructuredKind::DigitSequence;
    if (detail::parse_amount(term).valid)
        return StructuredKind::NumberAmount;
    if (detail::parse_alnum_code_cand(term, tmp))
        return StructuredKind::AlnumCode;
    return StructuredKind::None;
}

// Compute reversible ITN equivalence or anchored structured match between a baseline text span
// and a dictionary candidate `cand_repl`.
inline StructuredMatchResult match_structured_span(
    const std::string& base_span,
    const std::string& cand_repl,
    const std::string& lang) {

    StructuredMatchResult res;
    if (base_span.empty() || cand_repl.empty() || base_span == cand_repl)
        return res;

    // 1. Email / URL (language-independent structure, English spoken words when en/auto)
    const auto c_em = detail::parse_written_email_url(cand_repl);
    if (c_em.valid) {
        const auto b_em = detail::parse_spoken_email_url(base_span);
        if (!b_em.valid || b_em.is_email != c_em.is_email)
            return res;
        res.kind = StructuredKind::EmailUrl;
        if (c_em.is_email) {
            // Exact reversible email match: local + @ + domain + underscore all identical!
            if (b_em.local_raw == c_em.local_raw && b_em.domain_raw == c_em.domain_raw) {
                res.exact_equivalent = true;
                res.matched_anchors = 3;
                return res;
            }
            // Exact compact match (e.g. "V underscore MIAH67 at SkywayAir.com" -> "v_miah67@skywayair.com")
            if (b_em.local_compact == c_em.local_compact && b_em.domain_compact == c_em.domain_compact &&
                b_em.has_underscore == c_em.has_underscore) {
                res.exact_equivalent = true;
                res.matched_anchors = 3;
                return res;
            }
            // Anchored email match: must preserve exact local digits (if any) and have '@' (spoken or written)
            if (!c_em.local_digits.empty() && b_em.local_digits != c_em.local_digits)
                return res;
            res.anchored_match = true;
            res.norm_base = b_em.local_compact + " " + b_em.domain_compact;
            res.norm_cand = c_em.local_compact + " " + c_em.domain_compact;
            res.matched_anchors = 1 + (b_em.domain_compact == c_em.domain_compact ? 2 : 0) +
                                  (!c_em.tld.empty() && b_em.tld == c_em.tld ? 1 : 0) +
                                  (!c_em.local_digits.empty() ? 1 : 0);
            return res;
        } else {
            if (b_em.domain_raw == c_em.domain_raw || b_em.domain_compact == c_em.domain_compact) {
                res.exact_equivalent = true;
                res.matched_anchors = 2;
                return res;
            }
            if (!c_em.tld.empty() && b_em.tld == c_em.tld) {
                res.anchored_match = true;
                res.norm_base = b_em.domain_compact;
                res.norm_cand = c_em.domain_compact;
                res.matched_anchors = 1;
                return res;
            }
        }
        return res;
    }

    if (!detail::is_english_like_lang(lang))
        return res;

    // 2. Date / Time (strictly reversible: ALL fields must match identically!)
    const auto c_dt = detail::parse_date_time(cand_repl);
    if (c_dt.valid) {
        const auto b_dt = detail::parse_date_time(base_span);
        if (detail::date_times_equivalent(b_dt, c_dt)) {
            res.kind = StructuredKind::DateTime;
            res.exact_equivalent = true;
            res.matched_anchors = (c_dt.month > 0 ? 1 : 0) + (c_dt.day > 0 ? 1 : 0) + (c_dt.year > 0 ? 1 : 0) +
                                  (c_dt.hour >= 0 ? 1 : 0) + (c_dt.meridiem > 0 ? 1 : 0);
            return res;
        }
        return res;
    }

    // 3. Place (City, ST) / Address
    const auto c_pa = detail::parse_place_address(cand_repl, true);
    if (c_pa.valid) {
        const auto b_pa = detail::parse_place_address(base_span, false);
        if (!b_pa.valid)
            return res;
        res.kind = StructuredKind::PlaceAddress;
        // Protected numeric tokens (street number, suite, ZIP) MUST match identically!
        if (b_pa.num_tokens != c_pa.num_tokens)
            return res;
        // Protected US state (if present in candidate) MUST match identically!
        if (c_pa.has_state && (!b_pa.has_state || b_pa.state_abbrev != c_pa.state_abbrev))
            return res;
        if (b_pa.joined == c_pa.joined) {
            res.exact_equivalent = true;
            res.matched_anchors = (int)c_pa.num_tokens.size() + (c_pa.has_state ? 1 : 0) + (c_pa.has_street_suffix ? 1 : 0);
            return res;
        }
        // Check compact equality (e.g. "425 hillway" == "425 hill way")
        std::string bc, cc;
        for (char c : b_pa.joined)
            if (detail::is_ascii_alnum(c))
                bc.push_back(c);
        for (char c : c_pa.joined)
            if (detail::is_ascii_alnum(c))
                cc.push_back(c);
        if (bc == cc) {
            res.exact_equivalent = true;
            res.matched_anchors = (int)c_pa.num_tokens.size() + (c_pa.has_state ? 1 : 0) + (c_pa.has_street_suffix ? 1 : 0);
            return res;
        }
        // Anchored structured address/place match: ALL numbers + state matched identically!
        const int n_anc = (int)c_pa.num_tokens.size() + (c_pa.has_state ? 1 : 0) + (c_pa.has_street_suffix ? 1 : 0);
        if (n_anc >= 1) {
            res.anchored_match = true;
            res.norm_base = b_pa.joined;
            res.norm_cand = c_pa.joined;
            res.matched_anchors = n_anc;
            return res;
        }
        return res;
    }

    // 4. Digit Sequence / Phone Number (100% exact digit sequence match!)
    std::string c_dig;
    if (detail::parse_digit_sequence_cand(cand_repl, c_dig)) {
        const auto b_toks = detail::split_ws(base_span);
        std::string b_dig;
        if (detail::extract_spoken_digits_strict(b_toks, b_dig) && b_dig == c_dig) {
            res.kind = StructuredKind::DigitSequence;
            res.exact_equivalent = true;
            res.matched_anchors = (int)c_dig.size();
            return res;
        }
        return res;
    }

    // 5. Currency & Unit Amounts (e.g. "53 cents" -> "$0.53", "22 milliseconds" -> "22 ms")
    const auto c_amt = detail::parse_amount(cand_repl);
    if (c_amt.valid) {
        const auto b_amt = detail::parse_amount(base_span);
        if (b_amt.valid && b_amt.unit == c_amt.unit && b_amt.scaled == c_amt.scaled) {
            res.kind = StructuredKind::NumberAmount;
            res.exact_equivalent = true;
            res.matched_anchors = 2;
            return res;
        }
        return res;
    }

    // 6. Alphanumeric codes & spelled-out acronyms ("G.I.G." / "G I G" -> "GIG", "S92. 144G" -> "S92.144G")
    std::string c_code;
    if (detail::parse_alnum_code_cand(cand_repl, c_code)) {
        const auto b_toks = detail::split_ws(base_span);
        if (b_toks.size() >= 1 && b_toks.size() <= 8) {
            std::string b_code;
            bool ok_code = true;
            for (const auto& bt : b_toks) {
                bool had_any = false;
                for (char c : bt) {
                    if (detail::is_ascii_alnum(c)) {
                        b_code.push_back(detail::ascii_tolower(c));
                        had_any = true;
                    } else if (c == '.' || c == '-' || c == '/' || c == ',' || c == '"' || c == '\'') {
                        continue;
                    } else {
                        ok_code = false;
                        break;
                    }
                }
                if (!ok_code || !had_any) {
                    ok_code = false;
                    break;
                }
            }
            // Only trigger exact code snap when base had separators/dots/spaces/mixed-case (not a plain lowercase common word!)
            bool base_plain_lower = (b_toks.size() == 1);
            if (base_plain_lower) {
                for (char c : b_toks[0])
                    if (!detail::is_ascii_lower(c)) {
                        base_plain_lower = false;
                        break;
                    }
            }
            if (ok_code && !base_plain_lower && b_code == c_code) {
                res.kind = StructuredKind::AlnumCode;
                res.exact_equivalent = true;
                res.matched_anchors = (int)c_code.size();
                return res;
            }
        }
    }

    // 7. Reversible ampersand equivalence ("Bath and Body Works" <-> "Bath & Body Works", "AT and T" <-> "AT&T")
    if (cand_repl.find('&') != std::string::npos && base_span.find('&') == std::string::npos) {
        std::string expanded;
        expanded.reserve(cand_repl.size() + 8);
        int n_alnum = 0;
        for (char c : cand_repl) {
            if (c == '&') {
                expanded += " and ";
            } else {
                expanded.push_back(c);
                if (detail::is_ascii_alnum(c))
                    ++n_alnum;
            }
        }
        if (n_alnum >= 2) {
            auto norm_amp_toks = [](const std::string& s) {
                std::vector<std::string> out;
                for (const auto& t : detail::split_ws(s)) {
                    std::string cl = detail::to_lower_ascii(detail::strip_edge_punct(t));
                    if (!cl.empty())
                        out.push_back(std::move(cl));
                }
                return out;
            };
            const auto ct = norm_amp_toks(expanded);
            const auto bt = norm_amp_toks(base_span);
            if (ct.size() >= 3 && bt == ct) {
                res.kind = StructuredKind::None;
                res.exact_equivalent = true;
                res.matched_anchors = (int)ct.size() - 1;
                return res;
            }
        }
    }

    return res;
}

// Generate deterministic, bounded acoustic/text surface variants for a dictionary term or baseline span.
// Shared by spotter compilation AND verifier symmetric best-of-variant CTC scoring.
inline std::vector<SurfaceVariant> generate_surface_variants(
    const std::string& surface,
    const std::string& surface_cf,
    const std::string& language,
    int max_variants = 6) {

    std::vector<SurfaceVariant> out;
    if (surface.empty() || max_variants <= 0)
        return out;

    std::unordered_set<std::string> seen;
    auto push = [&](const std::string& txt, VariantKind kind, float pen) {
        if ((int)out.size() >= max_variants)
            return;
        const std::string cl = detail::collapse_ws(txt);
        if (cl.empty() || cl.size() > 256)
            return;
        if (seen.insert(cl).second)
            out.push_back({cl, kind, pen});
    };

    // 1. Literal & casefold
    push(surface, VariantKind::Literal, 0.0f);
    if (!surface_cf.empty() && surface_cf != surface)
        push(surface_cf, VariantKind::CaseFold, 0.0f);

    // 2. ALL-CAPS word -> TitleCase (e.g. "SONAE" -> "Sonae", "LUKOIL" -> "Lukoil", "SONAE MC" -> "Sonae MC")
    {
        const auto toks = detail::split_ws(surface);
        std::string titled;
        bool changed = false;
        for (size_t i = 0; i < toks.size(); ++i) {
            if (i > 0)
                titled.push_back(' ');
            const std::string& w = toks[i];
            int n_up = 0, n_lo = 0, n_dig = 0;
            for (char c : w) {
                if (detail::is_ascii_upper(c))
                    ++n_up;
                else if (detail::is_ascii_lower(c))
                    ++n_lo;
                else if (detail::is_ascii_digit(c))
                    ++n_dig;
            }
            if (n_up >= 3 && n_lo == 0 && n_dig == 0) {
                std::string tw = w;
                bool first_alpha = true;
                for (char& c : tw) {
                    if (detail::is_ascii_alpha(c)) {
                        c = first_alpha ? detail::ascii_toupper(c) : detail::ascii_tolower(c);
                        first_alpha = false;
                    }
                }
                titled += tw;
                changed = true;
            } else {
                titled += w;
            }
        }
        if (changed)
            push(titled, VariantKind::Title, 0.0f);
    }

    // 3. CamelCase & Acronym-Boundary Split ("HepsiPay" -> "Hepsi Pay", "DiaSorin" -> "Dia Sorin",
    //    "GlobalSign" -> "Global Sign", "HTTPServer" -> "HTTP Server")
    {
        std::string split_s;
        split_s.reserve(surface.size() + 6);
        bool changed = false;
        for (size_t i = 0; i < surface.size(); ++i) {
            const char c = surface[i];
            if (i > 0 && detail::is_ascii_upper(c)) {
                const char prev = surface[i - 1];
                const char next = (i + 1 < surface.size()) ? surface[i + 1] : '\0';
                const bool lower_to_upper = detail::is_ascii_lower(prev);
                const bool acronym_to_title = detail::is_ascii_upper(prev) && detail::is_ascii_lower(next);
                if (lower_to_upper || acronym_to_title) {
                    split_s.push_back(' ');
                    changed = true;
                }
            }
            split_s.push_back(c);
        }
        if (changed) {
            push(split_s, VariantKind::WordSplit, 0.15f);
            push(detail::to_lower_ascii(split_s), VariantKind::WordSplit, 0.15f);
        }
    }

    // 4. Structured spoken variants (emails/URLs, US geographic states, dates/times, phones)
    const bool en_like = detail::is_english_like_lang(language);

    // 4a. Email / URL spoken forms
    const auto em = detail::parse_written_email_url(surface);
    if (em.valid && en_like) {
        if (em.is_email) {
            // Mixed spoken: "georgi at quailpost.com", "r underscore spight 09 at shieldmutual.com"
            std::string mixed;
            for (size_t i = 0; i < em.local_raw.size(); ++i) {
                const char c = em.local_raw[i];
                if (c == '_')
                    mixed += " underscore ";
                else if (c == '-')
                    mixed += " dash ";
                else
                    mixed.push_back(c);
            }
            mixed += " at " + em.domain_raw;
            push(mixed, VariantKind::Spoken, 0.0f);

            // Fully spoken: dots -> " dot " too
            std::string full_sp;
            for (char c : em.local_raw) {
                if (c == '_')
                    full_sp += " underscore ";
                else if (c == '.')
                    full_sp += " dot ";
                else if (c == '-')
                    full_sp += " dash ";
                else
                    full_sp.push_back(c);
            }
            full_sp += " at ";
            for (char c : em.domain_raw) {
                if (c == '.')
                    full_sp += " dot ";
                else if (c == '-')
                    full_sp += " dash ";
                else
                    full_sp.push_back(c);
            }
            push(full_sp, VariantKind::SpokenAlt, 0.15f);
        } else {
            // Domain/URL: "Trip.com" -> "Trip dot com"
            std::string sp_dom;
            for (char c : surface) {
                if (c == '.')
                    sp_dom += " dot ";
                else if (c == '-')
                    sp_dom += " dash ";
                else
                    sp_dom.push_back(c);
            }
            push(sp_dom, VariantKind::Spoken, 0.0f);
        }
    }

    // 4b. Geographic US state expansion in "City, ST" / addresses ("Pearland, TX" -> "Pearland, Texas")
    if (en_like) {
        const auto toks = detail::split_ws(surface);
        if (toks.size() >= 2) {
            std::string expanded;
            bool changed = false;
            bool prev_comma = false;
            for (size_t i = 0; i < toks.size(); ++i) {
                if (i > 0)
                    expanded.push_back(' ');
                const std::string& rt = toks[i];
                const bool ends_comma = (!rt.empty() && rt.back() == ',');
                const std::string cl = detail::strip_edge_punct(rt);
                if (i >= 1 && prev_comma && cl.size() == 2 && detail::is_ascii_upper(cl[0]) && detail::is_ascii_upper(cl[1])) {
                    auto it = detail::us_state_abbrev_to_name().find(cl);
                    if (it != detail::us_state_abbrev_to_name().end()) {
                        // Title-case state name
                        std::string st_title = it->second;
                        bool cap = true;
                        for (char& ch : st_title) {
                            if (ch == ' ') {
                                cap = true;
                            } else if (cap) {
                                ch = detail::ascii_toupper(ch);
                                cap = false;
                            }
                        }
                        expanded += st_title;
                        if (ends_comma)
                            expanded.push_back(',');
                        changed = true;
                        prev_comma = ends_comma;
                        continue;
                    }
                }
                expanded += rt;
                prev_comma = ends_comma;
            }
            if (changed) {
                push(expanded, VariantKind::Spoken, 0.0f);
                // Also comma-free version for smoother CTC spotting across pauses
                std::string no_comma;
                for (char c : expanded)
                    if (c != ',')
                        no_comma.push_back(c);
                push(no_comma, VariantKind::SpokenAlt, 0.15f);
            }
        }
    }

    // 4c. Date/time spoken form ("November 3 at 3 PM" -> "November 3rd at 3 p.m.")
    if (en_like) {
        const auto dt = detail::parse_date_time(surface);
        if (dt.valid) {
            const auto toks = detail::split_ws(surface);
            std::string sp_dt;
            bool changed = false;
            bool prev_month = false;
            for (size_t i = 0; i < toks.size(); ++i) {
                if (i > 0)
                    sp_dt.push_back(' ');
                const std::string cl = detail::strip_edge_punct(toks[i]);
                const std::string low = detail::to_lower_ascii(cl);
                if (cl == "AM") {
                    sp_dt += "a.m.";
                    changed = true;
                } else if (cl == "PM") {
                    sp_dt += "p.m.";
                    changed = true;
                } else if (prev_month && !cl.empty() && std::all_of(cl.begin(), cl.end(), detail::is_ascii_digit)) {
                    const int d = std::atoi(cl.c_str());
                    if (d >= 1 && d <= 31) {
                        sp_dt += detail::ordinal_suffix_str(d);
                        changed = true;
                    } else {
                        sp_dt += toks[i];
                    }
                } else {
                    sp_dt += toks[i];
                }
                prev_month = (detail::month_map().count(low) > 0);
            }
            if (changed)
                push(sp_dt, VariantKind::Spoken, 0.0f);
        }
    }

    // 4d. Phone / digit-sequence punctuation-free variant ("(386) 555-0129" -> "386 555 0129")
    {
        std::string dig;
        if (detail::parse_digit_sequence_cand(surface, dig)) {
            std::string spaced;
            for (char c : surface) {
                if (detail::is_ascii_digit(c))
                    spaced.push_back(c);
                else if (!spaced.empty() && spaced.back() != ' ')
                    spaced.push_back(' ');
            }
            push(spaced, VariantKind::Spoken, 0.0f);
        }
    }

    // 4e. Short uppercase initialism spacing ("SONAE MC" -> "Sonae M C", "NPM" -> "N P M")
    if ((int)out.size() < max_variants && surface.size() <= 24) {
        const auto toks = detail::split_ws(surface);
        std::string sp_init;
        bool changed = false;
        for (size_t i = 0; i < toks.size(); ++i) {
            if (i > 0)
                sp_init.push_back(' ');
            const std::string& w = toks[i];
            const bool is_short_allcaps =
                (w.size() >= 2 && w.size() <= 4 &&
                 std::all_of(w.begin(), w.end(), detail::is_ascii_upper));
            if (is_short_allcaps) {
                for (size_t k = 0; k < w.size(); ++k) {
                    if (k > 0)
                        sp_init.push_back(' ');
                    sp_init.push_back(w[k]);
                }
                changed = true;
            } else {
                sp_init += w;
            }
        }
        if (changed)
            push(sp_init, VariantKind::Initialism, 0.35f);
    }

    return out;
}

} // namespace cohere_v2_itn
