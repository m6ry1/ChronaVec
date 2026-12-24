#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "types.hpp"

namespace chronavec {

// Multi-Layer Hierarchical Navigable Small World (HNSW) ANN Vector Index.
// Based on Malkov & Yashunin (2018), implemented in zero-dependency C++20.
// Supports MVCC time-travel filtering via an arbitrary visibility predicate.
class HNSWIndex {
public:
    struct Candidate {
        float         dist{0.0f};
        std::uint32_t node_idx{0};
    };

    struct MaxCmp {
        bool operator()(const Candidate& a, const Candidate& b) const noexcept {
            return a.dist < b.dist;
        }
    };

    struct MinCmp {
        bool operator()(const Candidate& a, const Candidate& b) const noexcept {
            return a.dist > b.dist;
        }
    };

    HNSWIndex(std::size_t dim,
              Metric metric = Metric::Cosine,
              std::size_t M = 16,
              std::size_t ef_construction = 128,
              std::uint64_t seed = 42)
        : dim_(dim),
          metric_(metric),
          M_(std::max<std::size_t>(4, M)),
          M_max0_(std::max<std::size_t>(8, M * 2)),
          ef_construction_(std::max<std::size_t>(16, ef_construction)),
          level_mult_(1.0 / std::log(static_cast<double>(M_))),
          rng_(seed) {
        if (dim == 0) {
            throw std::invalid_argument("HNSW dimension must be > 0");
        }
    }

    std::size_t dim() const noexcept { return dim_; }
    std::size_t size() const noexcept { return nodes_.size(); }
    int max_level() const noexcept { return max_level_; }

    void insert(DocId doc_id, SeqNum seq, const std::vector<float>& vec) {
        if (vec.size() != dim_) {
            throw std::invalid_argument("Embedding dimension mismatch");
        }

        const std::uint32_t new_idx = static_cast<std::uint32_t>(nodes_.size());
        const int lvl = sample_level();

        Node node{};
        node.doc_id = doc_id;
        node.seq    = seq;
        node.level  = lvl;
        node.vec    = vec;
        node.neighbors.resize(static_cast<std::size_t>(lvl + 1));
        nodes_.push_back(std::move(node));

        if (entry_point_ == INVALID) {
            entry_point_ = new_idx;
            max_level_   = lvl;
            return;
        }

        std::uint32_t cur_obj  = entry_point_;
        float         cur_dist = dist_to(cur_obj, vec.data());

        // Phase 1: Greedy descent through upper layers above new node's level.
        for (int lc = max_level_; lc > lvl; --lc) {
            bool changed = true;
            while (changed) {
                changed = false;
                for (std::uint32_t nb : nodes_[cur_obj].neighbors[static_cast<std::size_t>(lc)]) {
                    const float d = dist_to(nb, vec.data());
                    if (d < cur_dist) {
                        cur_dist = d;
                        cur_obj  = nb;
                        changed  = true;
                    }
                }
            }
        }

        // Phase 2: Beam search & bidirectional edge linking from min(lvl, max_level_) -> 0.
        const int start_lc = std::min(lvl, max_level_);
        for (int lc = start_lc; lc >= 0; --lc) {
            auto candidates = search_layer(vec.data(), cur_obj, ef_construction_, lc);
            const std::size_t max_deg = (lc == 0) ? M_max0_ : M_;
            auto selected = select_neighbors_simple(candidates, max_deg);

            nodes_[new_idx].neighbors[static_cast<std::size_t>(lc)] = selected;

            for (std::uint32_t nb : selected) {
                auto& nb_links = nodes_[nb].neighbors[static_cast<std::size_t>(lc)];
                nb_links.push_back(new_idx);
                if (nb_links.size() > max_deg) {
                    // Prune farthest edges to keep degree bounded.
                    std::vector<Candidate> scored;
                    scored.reserve(nb_links.size());
                    for (std::uint32_t cand_id : nb_links) {
                        scored.push_back({dist_to(cand_id, nodes_[nb].vec.data()), cand_id});
                    }
                    std::sort(scored.begin(), scored.end(),
                              [](const Candidate& a, const Candidate& b) { return a.dist < b.dist; });
                    nb_links.clear();
                    for (std::size_t i = 0; i < max_deg; ++i) {
                        nb_links.push_back(scored[i].node_idx);
                    }
                }
            }

            if (!candidates.empty()) {
                cur_obj = candidates.front().node_idx;
            }
        }

        if (lvl > max_level_) {
            entry_point_ = new_idx;
            max_level_   = lvl;
        }
    }

    // Search top-K approximate nearest neighbors visible at a given MVCC snapshot predicate.
    // `is_visible(doc_id, seq)` returns true iff that exact (doc_id, seq) node is the live
    // version at the requested time-travel sequence number.
    template <typename VisibilityFn>
    std::vector<std::pair<DocId, float>> search(
        const std::vector<float>& query,
        std::size_t k,
        std::size_t ef_search,
        VisibilityFn&& is_visible) const {
        if (query.size() != dim_ || entry_point_ == INVALID || k == 0) {
            return {};
        }

        std::uint32_t cur_obj  = entry_point_;
        float         cur_dist = dist_to(cur_obj, query.data());

        for (int lc = max_level_; lc >= 1; --lc) {
            bool changed = true;
            while (changed) {
                changed = false;
                for (std::uint32_t nb : nodes_[cur_obj].neighbors[static_cast<std::size_t>(lc)]) {
                    const float d = dist_to(nb, query.data());
                    if (d < cur_dist) {
                        cur_dist = d;
                        cur_obj  = nb;
                        changed  = true;
                    }
                }
            }
        }

        const std::size_t ef = std::max(ef_search, k * 4);
        auto raw_candidates = search_layer(query.data(), cur_obj, ef, 0);

        std::vector<std::pair<DocId, float>> out;
        out.reserve(k);
        for (const auto& c : raw_candidates) {
            const Node& n = nodes_[c.node_idx];
            if (!is_visible(n.doc_id, n.seq)) continue;
            out.emplace_back(n.doc_id, c.dist);
            if (out.size() >= k) break;
        }
        return out;
    }

    void clear() {
        nodes_.clear();
        entry_point_ = INVALID;
        max_level_   = -1;
    }

private:
    static constexpr std::uint32_t INVALID = std::numeric_limits<std::uint32_t>::max();

    struct Node {
        DocId                                   doc_id{0};
        SeqNum                                  seq{0};
        int                                     level{0};
        std::vector<float>                      vec;
        std::vector<std::vector<std::uint32_t>> neighbors;
    };

    int sample_level() {
        std::uniform_real_distribution<double> uni(1e-12, 1.0);
        return static_cast<int>(-std::log(uni(rng_)) * level_mult_);
    }

    float dist_to(std::uint32_t idx, const float* query) const noexcept {
        return compute_distance(nodes_[idx].vec.data(), query, dim_, metric_);
    }

    std::vector<Candidate> search_layer(
        const float* query, std::uint32_t ep, std::size_t ef, int layer) const {
        std::unordered_set<std::uint32_t> visited;
        visited.reserve(ef * 2);

        std::priority_queue<Candidate, std::vector<Candidate>, MinCmp> candidates;
        std::priority_queue<Candidate, std::vector<Candidate>, MaxCmp> results;

        const float d0 = dist_to(ep, query);
        visited.insert(ep);
        candidates.push({d0, ep});
        results.push({d0, ep});

        while (!candidates.empty()) {
            const Candidate curr = candidates.top();
            candidates.pop();

            if (curr.dist > results.top().dist && results.size() >= ef) {
                break;
            }

            const auto& links = nodes_[curr.node_idx].neighbors[static_cast<std::size_t>(layer)];
            for (std::uint32_t nb : links) {
                if (!visited.insert(nb).second) continue;
                const float d = dist_to(nb, query);
                if (results.size() < ef || d < results.top().dist) {
                    candidates.push({d, nb});
                    results.push({d, nb});
                    if (results.size() > ef) {
                        results.pop();
                    }
                }
            }
        }

        std::vector<Candidate> sorted;
        sorted.reserve(results.size());
        while (!results.empty()) {
            sorted.push_back(results.top());
            results.pop();
        }
        std::reverse(sorted.begin(), sorted.end());
        return sorted;
    }

    static std::vector<std::uint32_t> select_neighbors_simple(
        const std::vector<Candidate>& sorted, std::size_t max_count) {
        std::vector<std::uint32_t> out;
        out.reserve(std::min(max_count, sorted.size()));
        for (std::size_t i = 0; i < sorted.size() && i < max_count; ++i) {
            out.push_back(sorted[i].node_idx);
        }
        return out;
    }

    std::size_t       dim_;
    Metric            metric_;
    std::size_t       M_;
    std::size_t       M_max0_;
    std::size_t       ef_construction_;
    double            level_mult_;
    std::mt19937_64   rng_;
    std::vector<Node> nodes_;
    std::uint32_t     entry_point_{INVALID};
    int               max_level_{-1};
};

} // namespace chronavec
