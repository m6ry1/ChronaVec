#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "types.hpp"

namespace chronavec {

// Okapi BM25 Inverted Index with MVCC snapshot visibility filtering.
// Pairs with HNSW vector search via Reciprocal Rank Fusion (RRF) so AI agents
// get exact lexical precision (IDs, code symbols, error codes) + semantic recall.
class BM25Index {
public:
    explicit BM25Index(float k1 = 1.5f, float b = 0.75f) : k1_(k1), b_(b) {}

    static std::vector<std::string> tokenize(const std::string& text) {
        std::vector<std::string> tokens;
        std::string cur;
        for (unsigned char ch : text) {
            if (std::isalnum(ch) || ch == '_') {
                cur.push_back(static_cast<char>(std::tolower(ch)));
            } else if (!cur.empty()) {
                if (cur.size() >= 2) tokens.push_back(std::move(cur));
                cur.clear();
            }
        }
        if (cur.size() >= 2) tokens.push_back(std::move(cur));
        return tokens;
    }

    void add_version(DocId doc_id, SeqNum seq, const std::string& text) {
        auto tokens = tokenize(text);
        if (tokens.empty()) return;

        std::unordered_map<std::string, std::uint32_t> tf;
        for (const auto& t : tokens) {
            ++tf[t];
        }

        const std::uint32_t doc_len = static_cast<std::uint32_t>(tokens.size());
        total_len_ += doc_len;
        ++version_count_;

        for (const auto& [term, freq] : tf) {
            postings_[term].push_back(Posting{doc_id, seq, freq, doc_len});
        }
    }

    template <typename VisibilityFn>
    std::vector<std::pair<DocId, float>> search(
        const std::string& query, std::size_t k, VisibilityFn&& is_visible) const {
        if (query.empty() || version_count_ == 0 || k == 0) return {};

        const auto q_terms = tokenize(query);
        if (q_terms.empty()) return {};

        const float avg_dl = static_cast<float>(total_len_) / static_cast<float>(version_count_);
        const float N      = static_cast<float>(version_count_);

        std::unordered_map<DocId, float> scores;
        for (const auto& term : q_terms) {
            auto it = postings_.find(term);
            if (it == postings_.end()) continue;

            // Count visible postings for IDF accuracy at this time-travel snapshot.
            std::vector<const Posting*> visible;
            visible.reserve(it->second.size());
            for (const auto& p : it->second) {
                if (is_visible(p.doc_id, p.seq)) {
                    visible.push_back(&p);
                }
            }
            if (visible.empty()) continue;

            const float df  = static_cast<float>(visible.size());
            const float idf = std::log(1.0f + (N - df + 0.5f) / (df + 0.5f));

            for (const Posting* p : visible) {
                const float tf_f  = static_cast<float>(p->tf);
                const float dl_f  = static_cast<float>(p->doc_len);
                const float numer = tf_f * (k1_ + 1.0f);
                const float denom = tf_f + k1_ * (1.0f - b_ + b_ * (dl_f / std::max(1.0f, avg_dl)));
                scores[p->doc_id] += idf * (numer / denom);
            }
        }

        std::vector<std::pair<DocId, float>> ranked(scores.begin(), scores.end());
        std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
            return a.second > b.second;
        });
        if (ranked.size() > k) ranked.resize(k);
        return ranked;
    }

private:
    struct Posting {
        DocId         doc_id{0};
        SeqNum        seq{0};
        std::uint32_t tf{0};
        std::uint32_t doc_len{0};
    };

    float                                              k1_;
    float                                              b_;
    std::uint64_t                                      total_len_{0};
    std::uint64_t                                      version_count_{0};
    std::unordered_map<std::string, std::vector<Posting>> postings_;
};

} // namespace chronavec
