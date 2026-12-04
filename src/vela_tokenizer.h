#pragma once

// ───────── Vela 3.1 的 GPT-2 ByteLevel BPE 分词器 ─────────
// laya 的分词器固定为 Metaspace/Replace 管线，不能读 Vela 的 tokenizer.json，
// 所以这里单独实现 GPT-2 风格的 ByteLevel + BPE（无第三方运行时依赖）。
// 接口只用于裁判：encode() 不添加特殊 token，调用方自己拼 BOS/EOS 和 marker id。

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <climits>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../include/json/json.hpp"

namespace lode_vela {

inline std::uint32_t vela_decode_utf8(std::string_view text, std::size_t& index) {
    const auto byte = [&](std::size_t i) { return static_cast<unsigned char>(text[i]); };
    if (index >= text.size()) return 0;
    const unsigned char c0 = byte(index);
    if (c0 < 0x80) {
        ++index;
        return c0;
    }
    std::size_t len = 0;
    std::uint32_t cp = 0;
    if ((c0 & 0xE0) == 0xC0) { len = 2; cp = c0 & 0x1F; }
    else if ((c0 & 0xF0) == 0xE0) { len = 3; cp = c0 & 0x0F; }
    else if ((c0 & 0xF8) == 0xF0) { len = 4; cp = c0 & 0x07; }
    else { ++index; return 0xFFFD; }
    if (index + len > text.size()) { ++index; return 0xFFFD; }
    for (std::size_t k = 1; k < len; ++k) {
        const unsigned char cc = byte(index + k);
        if ((cc & 0xC0) != 0x80) { ++index; return 0xFFFD; }
        cp = (cp << 6) | (cc & 0x3F);
    }
    index += len;
    return cp;
}

inline void vela_append_utf8(std::uint32_t cp, std::string& out) {
    if (cp <= 0x7F) out.push_back(static_cast<char>(cp));
    else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

inline bool vela_is_space(std::uint32_t cp) {
    switch (cp) {
        case 0x09: case 0x0A: case 0x0B: case 0x0C: case 0x0D: case 0x20:
        case 0x85: case 0xA0: case 0x1680: case 0x2028: case 0x2029:
        case 0x202F: case 0x205F: case 0x3000:
            return true;
        default:
            return cp >= 0x2000 && cp <= 0x200A;
    }
}

inline bool vela_is_number(std::uint32_t cp) {
    if (cp >= '0' && cp <= '9') return true;
    return (cp >= 0x0660 && cp <= 0x0669) || (cp >= 0x06F0 && cp <= 0x06F9) ||
           (cp >= 0x0966 && cp <= 0x096F) || (cp >= 0x09E6 && cp <= 0x09EF) ||
           (cp >= 0x0A66 && cp <= 0x0A6F) || (cp >= 0x0AE6 && cp <= 0x0AEF) ||
           (cp >= 0x0B66 && cp <= 0x0B6F) || (cp >= 0x0BE6 && cp <= 0x0BEF) ||
           (cp >= 0x0C66 && cp <= 0x0C6F) || (cp >= 0x0CE6 && cp <= 0x0CEF) ||
           (cp >= 0x0D66 && cp <= 0x0D6F) || (cp >= 0x0E50 && cp <= 0x0E59) ||
           (cp >= 0x0ED0 && cp <= 0x0ED9) || (cp >= 0x0F20 && cp <= 0x0F29) ||
           (cp >= 0x1040 && cp <= 0x1049) || (cp >= 0xFF10 && cp <= 0xFF19);
}

inline bool vela_is_punct_or_symbol(std::uint32_t cp) {
    if (cp < 0x80) {
        return (cp >= 0x21 && cp <= 0x2F) || (cp >= 0x3A && cp <= 0x40) ||
               (cp >= 0x5B && cp <= 0x60) || (cp >= 0x7B && cp <= 0x7E);
    }
    return (cp >= 0x2000 && cp <= 0x2BFF) ||   // punctuation / symbols / arrows / math
           (cp >= 0x2E00 && cp <= 0x2E7F) ||
           (cp >= 0x3000 && cp <= 0x303F) ||   // CJK punctuation
           (cp >= 0xFE10 && cp <= 0xFE6F) ||
           (cp >= 0xFF00 && cp <= 0xFF65) ||   // fullwidth / halfwidth punctuation
           (cp >= 0x1F000 && cp <= 0x1FAFF);   // emoji
}

inline bool vela_is_letter(std::uint32_t cp) {
    if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) return true;
    if (cp < 0x80) return false;
    if (vela_is_space(cp) || vela_is_number(cp) || vela_is_punct_or_symbol(cp)) return false;
    return true;  // 组合符号、CJK、假名、西里尔等统一归入字母连续段
}

class VelaTokenizer {
public:
    static VelaTokenizer load(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("vela tokenizer: cannot open " + path);
        nlohmann::json j;
        in >> j;
        VelaTokenizer tok;
        const auto& model = j.at("model");
        if (model.value("type", "") != "BPE") {
            throw std::runtime_error("vela tokenizer: expected a BPE model");
        }
        for (auto it = model.at("vocab").begin(); it != model.at("vocab").end(); ++it) {
            tok.vocab_[it.key()] = it.value().get<std::int32_t>();
        }
        std::int32_t rank = 0;
        for (const auto& merge : model.at("merges")) {
            if (merge.is_array() && merge.size() == 2) {
                tok.ranks_[merge[0].get<std::string>() + '\x1f' + merge[1].get<std::string>()] = rank++;
            } else if (merge.is_string()) {
                const std::string text = merge.get<std::string>();
                const auto space = text.find(' ');
                if (space != std::string::npos) {
                    tok.ranks_[text.substr(0, space) + '\x1f' + text.substr(space + 1)] = rank++;
                }
            }
        }
        tok.build_bytes();
        return tok;
    }

    std::vector<std::int32_t> encode(std::string_view text) const {
        std::vector<std::uint32_t> cps;
        cps.reserve(text.size());
        std::size_t index = 0;
        while (index < text.size()) cps.push_back(vela_decode_utf8(text, index));

        std::vector<std::int32_t> out;
        std::size_t pos = 0;
        while (pos < cps.size()) {
            const std::size_t begin = pos;
            // GPT-2 收缩词：'s 't 're 've 'm 'll 'd
            if (cps[pos] == '\'' && pos + 1 < cps.size()) {
                std::string next;
                std::size_t q = pos + 1;
                while (q < cps.size() && q < pos + 4 && cps[q] >= 'a' && cps[q] <= 'z') {
                    next.push_back(static_cast<char>(cps[q]));
                    ++q;
                }
                if (next == "s" || next == "t" || next == "m" || next == "d" ||
                    next == "re" || next == "ve" || next == "ll") {
                    pos = q;
                    encode_piece(cps, begin, pos, out);
                    continue;
                }
            }

            const bool prefix_space = cps[pos] == ' ' && pos + 1 < cps.size();
            const std::size_t head = prefix_space ? pos + 1 : pos;
            if (head < cps.size() && vela_is_letter(cps[head])) {
                std::size_t q = head;
                while (q < cps.size() && vela_is_letter(cps[q])) ++q;
                pos = q;
                encode_piece(cps, begin, pos, out);
                continue;
            }
            if (head < cps.size() && vela_is_number(cps[head])) {
                std::size_t q = head;
                while (q < cps.size() && vela_is_number(cps[q])) ++q;
                pos = q;
                encode_piece(cps, begin, pos, out);
                continue;
            }
            if (head < cps.size() && !vela_is_space(cps[head])) {
                std::size_t q = head;
                while (q < cps.size() && !vela_is_space(cps[q]) &&
                       !vela_is_letter(cps[q]) && !vela_is_number(cps[q])) {
                    ++q;
                }
                pos = q;
                encode_piece(cps, begin, pos, out);
                continue;
            }

            // 空白：\s+(?!\S) 吃掉除最后一个以外的空白；最后一个留给下一轮作为词前缀
            std::size_t q = pos;
            while (q < cps.size() && vela_is_space(cps[q])) ++q;
            pos = (q < cps.size() && q - pos > 1) ? q - 1 : q;
            encode_piece(cps, begin, pos, out);
        }
        return out;
    }

private:
    std::unordered_map<std::string, std::int32_t> vocab_;
    std::unordered_map<std::string, std::int32_t> ranks_;  // key: left\x1fright
    std::array<std::string, 256> byte_char_{};
    std::array<std::int32_t, 256> byte_id_{};

    void build_bytes() {
        std::array<bool, 256> in_base{};
        for (int b = '!'; b <= '~'; ++b) in_base[static_cast<std::size_t>(b)] = true;
        for (int b = 0xA1; b <= 0xAC; ++b) in_base[static_cast<std::size_t>(b)] = true;
        for (int b = 0xAE; b <= 0xFF; ++b) in_base[static_cast<std::size_t>(b)] = true;
        std::int32_t extra = 0;
        for (int b = 0; b < 256; ++b) {
            const auto idx = static_cast<std::size_t>(b);
            const std::uint32_t cp = in_base[idx] ? static_cast<std::uint32_t>(b)
                                                  : static_cast<std::uint32_t>(256 + extra++);
            vela_append_utf8(cp, byte_char_[idx]);
        }
        byte_id_.fill(-1);
        for (int b = 0; b < 256; ++b) {
            auto it = vocab_.find(byte_char_[static_cast<std::size_t>(b)]);
            if (it != vocab_.end()) byte_id_[static_cast<std::size_t>(b)] = it->second;
        }
    }

    static std::vector<std::string> split_symbols(const std::string& text) {
        std::vector<std::string> out;
        std::size_t index = 0;
        while (index < text.size()) {
            const std::size_t begin = index;
            vela_decode_utf8(text, index);
            if (index <= begin) break;
            out.push_back(text.substr(begin, index - begin));
        }
        return out;
    }

    void encode_piece(const std::vector<std::uint32_t>& cps, std::size_t begin, std::size_t end,
                      std::vector<std::int32_t>& out) const {
        std::string raw;
        raw.reserve((end - begin) * 3);
        for (std::size_t i = begin; i < end; ++i) {
            if (cps[i] < 0x80) {
                raw.push_back(static_cast<char>(cps[i]));
            } else {
                vela_append_utf8(cps[i], raw);
            }
        }

        std::string mapped;
        mapped.reserve(raw.size() * 2);
        for (unsigned char byte : raw) mapped += byte_char_[static_cast<std::size_t>(byte)];
        auto symbols = split_symbols(mapped);
        if (symbols.empty()) return;

        while (symbols.size() > 1) {
            std::int32_t best_rank = INT32_MAX;
            std::size_t best_index = symbols.size();
            for (std::size_t i = 0; i + 1 < symbols.size(); ++i) {
                auto it = ranks_.find(symbols[i] + '\x1f' + symbols[i + 1]);
                if (it != ranks_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_index = i;
                }
            }
            if (best_index == symbols.size()) break;
            symbols[best_index] += symbols[best_index + 1];
            symbols.erase(symbols.begin() + static_cast<std::ptrdiff_t>(best_index) + 1);
        }

        for (const auto& symbol : symbols) {
            auto it = vocab_.find(symbol);
            if (it != vocab_.end()) {
                out.push_back(it->second);
            } else {
                // 理论上不应发生：GPT-2 词表覆盖所有单字节。退化为逐字节 id。
                for (unsigned char byte : symbol) {
                    const std::int32_t id = byte_id_[static_cast<std::size_t>(byte)];
                    out.push_back(id >= 0 ? id : 0);
                }
            }
        }
    }
};

}  // namespace lode_vela
