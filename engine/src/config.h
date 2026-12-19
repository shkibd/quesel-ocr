#ifndef QUESEL_OCR_CONFIG_H
#define QUESEL_OCR_CONFIG_H

#include <map>
#include <string>
#include <vector>

namespace quesel_ocr {

// Minimal "key value" text config produced by tools/export_cfg.py.
struct Config {
    std::map<std::string, std::string> values;

    bool load(const std::string& path, std::string* err);

    std::string get_str(const std::string& key, const std::string& def) const;
    int get_int(const std::string& key, int def) const;
    double get_double(const std::string& key, double def) const;
};

// Character dictionary, one UTF-8 character per line (dict.txt).
struct Dict {
    std::vector<std::string> chars;

    bool load(const std::string& path, std::string* err);
};

}  // namespace quesel_ocr

#endif  // QUESEL_OCR_CONFIG_H
