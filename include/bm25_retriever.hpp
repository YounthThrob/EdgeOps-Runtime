#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cctype>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

struct KbDoc {
    std::string id;
    std::string title;
    std::string symptoms;
    std::string root_cause;
    std::string commands;
};

struct RetrievalResult {
    KbDoc doc;
    double score = 0.0;
    double latency_ms = 0.0;
    bool hit = false;
};

// 纯 C++17 轻量中英混合 BM25 检索引擎（零外部依赖，适合受限边缘端）
class LocalBm25Retriever {
public:
    bool load_tsv(const std::string& path) {
        std::ifstream ifs(path);
        if (!ifs) return false;

        docs_.clear();
        doc_tfs_.clear();
        df_.clear();
        doc_lens_.clear();

        std::string line;
        double total_len = 0.0;
        while (std::getline(ifs, line)) {
            if (line.empty()) continue;
            std::vector<std::string> cols;
            std::stringstream ss(line);
            std::string cell;
            while (std::getline(ss, cell, '\t')) {
                cols.push_back(cell);
            }
            if (cols.size() < 5) continue;

            KbDoc doc{cols[0], cols[1], cols[2], cols[3], cols[4]};
            std::string full_text = doc.title + " " + doc.symptoms + " " + doc.root_cause + " " + doc.commands;
            auto tokens = tokenize_mixed(full_text);

            std::unordered_map<std::string, int> tf;
            for (const auto& t : tokens) tf[t]++;
            for (const auto& kv : tf) df_[kv.first]++;

            total_len += static_cast<double>(tokens.size());
            doc_lens_.push_back(tokens.size());
            doc_tfs_.push_back(std::move(tf));
            docs_.push_back(std::move(doc));
        }

        avg_doc_len_ = docs_.empty() ? 1.0 : (total_len / docs_.size());
        return !docs_.empty();
    }

    RetrievalResult search_top1(const std::string& query, double k1 = 1.5, double b = 0.75) const {
        auto t0 = std::chrono::steady_clock::now();
        RetrievalResult best;
        if (docs_.empty()) return best;

        auto q_tokens = tokenize_mixed(query);
        double N = static_cast<double>(docs_.size());

        size_t best_idx = 0;
        double best_score = 0.0;

        for (size_t i = 0; i < docs_.size(); ++i) {
            double score = 0.0;
            const auto& tf_map = doc_tfs_[i];
            double dl = static_cast<double>(doc_lens_[i]);

            for (const auto& qt : q_tokens) {
                auto tf_it = tf_map.find(qt);
                if (tf_it == tf_map.end()) continue;
                auto df_it = df_.find(qt);
                double df = (df_it != df_.end()) ? static_cast<double>(df_it->second) : 0.0;
                double idf = std::log((N - df + 0.5) / (df + 0.5) + 1.0);
                double f = static_cast<double>(tf_it->second);
                score += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / avg_doc_len_));
            }
            if (score > best_score) {
                best_score = score;
                best_idx = i;
            }
        }

        auto t1 = std::chrono::steady_clock::now();
        best.latency_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        best.score = best_score;
        if (best_score > 0.0) {
            best.doc = docs_[best_idx];
            best.hit = true;
        }
        return best;
    }

private:
    // 中英文混合分词：英文按词转小写，UTF-8 中文按单字 + 2-gram 切分
    static std::vector<std::string> tokenize_mixed(const std::string& text) {
        std::vector<std::string> tokens;
        std::vector<std::string> zh_chars;
        std::string ascii_buf;

        auto flush_ascii = [&]() {
            if (ascii_buf.size() >= 2) {
                tokens.push_back(ascii_buf);
            }
            ascii_buf.clear();
        };

        for (size_t i = 0; i < text.size(); ) {
            unsigned char c = static_cast<unsigned char>(text[i]);
            if (c < 0x80) {
                if (std::isalnum(c) || c == '-' || c == '_') {
                    ascii_buf.push_back(static_cast<char>(std::tolower(c)));
                } else {
                    flush_ascii();
                }
                i += 1;
            } else if ((c & 0xE0) == 0xC0 && i + 1 < text.size()) {
                flush_ascii();
                i += 2;
            } else if ((c & 0xF0) == 0xE0 && i + 2 < text.size()) {
                flush_ascii();
                std::string ch = text.substr(i, 3);
                // 跳过常见中文标点
                if (ch != "，" && ch != "。" && ch != "、" && ch != "（" && ch != "）" && ch != "：") {
                    tokens.push_back(ch);
                    zh_chars.push_back(ch);
                }
                i += 3;
            } else {
                flush_ascii();
                i += 1;
            }
        }
        flush_ascii();

        // 追加中文 2-gram 提升短语精确匹配能力
        for (size_t i = 0; i + 1 < zh_chars.size(); ++i) {
            tokens.push_back(zh_chars[i] + zh_chars[i + 1]);
        }
        return tokens;
    }

    std::vector<KbDoc> docs_;
    std::vector<std::unordered_map<std::string, int>> doc_tfs_;
    std::unordered_map<std::string, int> df_;
    std::vector<size_t> doc_lens_;
    double avg_doc_len_ = 1.0;
};
