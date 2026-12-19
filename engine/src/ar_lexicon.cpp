#include "ar_lexicon.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string_view>

#include "util.h"

namespace quesel_ocr {
namespace {

constexpr char kMagic[8] = {'O', 'C', 'R', 'L', 'X', '0', '1', '\n'};

uint32_t fnv32(const std::string& s) {
    uint32_t h = 2166136261u;
    for (unsigned char c : s) {
        h ^= c;
        h *= 16777619u;
    }
    return h;
}

// Same fold as tools/ar33_lex_build.py (NORM): Arabic orthographic variants and
// Sorani Kurdish letters onto the Arabic letter forms used by the HPLT 2.0
// cleaned shards.
uint32_t norm_cp(uint32_t cp) {
    switch (cp) {
        case 0x0622:
        case 0x0623:
        case 0x0625:
        case 0x0671:
            return 0x0627;
        case 0x0649:
        case 0x06CC:
        case 0x06CE:
        case 0x0626:
            return 0x064A;
        case 0x0629:
        case 0x06D5:
            return 0x0647;
        case 0x06A9:
            return 0x0643;
        case 0x06C6:
        case 0x0624:
        case 0x06C7:
        case 0x06C8:
        case 0x06CB:
            return 0x0648;
        case 0x0695:
            return 0x0631;
        case 0x06B5:
            return 0x0644;
        case 0x0640:
        case 0x200C:
            return 0;
        default:
            return cp;
    }
}

void append_utf8(uint32_t cp, std::string* out) {
    if (cp < 0x80) {
        out->push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out->push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out->push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out->push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out->push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

std::string normalize_word(const std::string& w) {
    std::string out;
    out.reserve(w.size());
    for (size_t i = 0; i < w.size();) {
        uint32_t cp = utf8_next_cp(w, &i);
        if (cp >= 0x064B && cp <= 0x065F) continue;
        if (cp == 0x0670) continue;
        cp = norm_cp(cp);
        if (cp == 0) continue;
        append_utf8(cp, &out);
    }
    return out;
}

template <typename T>
bool read_vec(std::ifstream& f, size_t n, std::vector<T>* out) {
    out->resize(n);
    if (n == 0) return true;
    f.read(reinterpret_cast<char*>(out->data()), static_cast<std::streamsize>(n * sizeof(T)));
    return static_cast<bool>(f);
}

}  // namespace

bool ArLexicon::load(const std::string& dir, std::string* err) {
    offsets_.clear();
    blob_.clear();
    unigram_.clear();
    bkeys_.clear();
    bigram_.clear();
    const std::string path = join_path(dir, "lex.bin");
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        if (err) *err = "cannot open " + path;
        return false;
    }
    char magic[8];
    f.read(magic, 8);
    if (!f || std::memcmp(magic, kMagic, 8) != 0) {
        if (err) *err = path + ": bad magic (expected the ar33 lexicon format)";
        return false;
    }
    uint32_t nw = 0, nb = 0;
    float scale = 2.0f;
    f.read(reinterpret_cast<char*>(&nw), 4);
    f.read(reinterpret_cast<char*>(&nb), 4);
    f.read(reinterpret_cast<char*>(&scale), 4);
    if (!f || nw == 0 || nw > 4000000u || nb > 8000000u || !(scale > 0.01f && scale < 100.f)) {
        if (err) *err = path + ": bad header";
        return false;
    }
    scale_ = scale;
    if (!read_vec(f, static_cast<size_t>(nw) + 1, &offsets_)) {
        if (err) *err = path + ": truncated offsets";
        return false;
    }
    if (offsets_[0] != 0 || offsets_[nw] > (1u << 31) ||
        !std::is_sorted(offsets_.begin(), offsets_.end())) {
        if (err) *err = path + ": bad offsets";
        return false;
    }
    blob_.resize(offsets_[nw]);
    if (!blob_.empty())
        f.read(blob_.data(), static_cast<std::streamsize>(blob_.size()));
    if (!read_vec(f, nw, &unigram_)) {
        if (err) *err = path + ": truncated unigrams";
        return false;
    }
    if (!read_vec(f, nb, &bkeys_)) {
        if (err) *err = path + ": truncated bigram keys";
        return false;
    }
    if (!read_vec(f, nb, &bigram_)) {
        if (err) *err = path + ": truncated bigram scores";
        return false;
    }
    if (!std::is_sorted(bkeys_.begin(), bkeys_.end())) {
        if (err) *err = path + ": bigram keys not sorted";
        return false;
    }
    return true;
}

int ArLexicon::find_word(const std::string& w) const {
    if (offsets_.size() < 2) return -1;
    const char* data = blob_.data();
    auto word_at = [&](size_t i) {
        return std::string_view(data + offsets_[i], offsets_[i + 1] - offsets_[i]);
    };
    size_t lo = 0, hi = offsets_.size() - 1;
    const std::string_view key(w);
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (word_at(mid) < key)
            lo = mid + 1;
        else
            hi = mid;
    }
    if (lo < offsets_.size() - 1 && word_at(lo) == key) return static_cast<int>(lo);
    return -1;
}

bool ArLexicon::known(const std::string& w) const { return find_word(normalize_word(w)) >= 0; }

float ArLexicon::word_score(const std::string& w, float oov) const {
    const int i = find_word(normalize_word(w));
    if (i < 0) return oov;
    return static_cast<float>(unigram_[static_cast<size_t>(i)]) / scale_;
}

float ArLexicon::bigram_score(const std::string& a, const std::string& b,
                              float fallback) const {
    if (bkeys_.empty()) return fallback;
    const std::string na = normalize_word(a);
    const std::string nb = normalize_word(b);
    const uint64_t key = (static_cast<uint64_t>(fnv32(na)) << 32) | fnv32(nb);
    auto it = std::lower_bound(bkeys_.begin(), bkeys_.end(), key);
    if (it == bkeys_.end() || *it != key) return fallback;
    return static_cast<float>(bigram_[static_cast<size_t>(it - bkeys_.begin())]) / scale_;
}

}  // namespace quesel_ocr
