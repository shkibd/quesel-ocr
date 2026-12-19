#include "config.h"

#include <cstdlib>
#include <fstream>
#include <sstream>

namespace quesel_ocr {

static std::string trim(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    size_t e = s.size();
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
    return s.substr(b, e - b);
}

bool Config::load(const std::string& path, std::string* err) {
    std::ifstream in(path);
    if (!in) {
        if (err) *err = "cannot open config " + path;
        return false;
    }
    std::string line;
    while (std::getline(in, line)) {
        const std::string t = trim(line);
        if (t.empty() || t[0] == '#') continue;
        const size_t sp = t.find_first_of(" \t");
        if (sp == std::string::npos) {
            values[t] = "";
        } else {
            values[trim(t.substr(0, sp))] = trim(t.substr(sp + 1));
        }
    }
    return true;
}

std::string Config::get_str(const std::string& key, const std::string& def) const {
    const auto it = values.find(key);
    return it == values.end() ? def : it->second;
}

int Config::get_int(const std::string& key, int def) const {
    const auto it = values.find(key);
    if (it == values.end() || it->second.empty()) return def;
    return std::atoi(it->second.c_str());
}

double Config::get_double(const std::string& key, double def) const {
    const auto it = values.find(key);
    if (it == values.end() || it->second.empty()) return def;
    return std::atof(it->second.c_str());
}

bool Dict::load(const std::string& path, std::string* err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        if (err) *err = "cannot open dictionary " + path;
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string data = ss.str();
    chars.clear();
    size_t pos = 0;
    while (pos <= data.size()) {
        const size_t nl = data.find('\n', pos);
        const size_t end = (nl == std::string::npos) ? data.size() : nl;
        if (end > pos || nl != std::string::npos) {
            std::string ch = data.substr(pos, end - pos);
            if (!ch.empty() && ch.back() == '\r') ch.pop_back();
            if (ch.empty()) {
                if (nl == std::string::npos && end == data.size()) break;  // trailing newline
                if (err) *err = "empty character line in " + path;
                return false;
            }
            chars.push_back(ch);
        }
        if (nl == std::string::npos) break;
        pos = nl + 1;
    }
    if (chars.empty()) {
        if (err) *err = "empty dictionary " + path;
        return false;
    }
    return true;
}

}  // namespace quesel_ocr
