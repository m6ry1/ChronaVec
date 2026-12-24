#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "bm25.hpp"
#include "hnsw.hpp"
#include "types.hpp"
#include "wal.hpp"

namespace chronavec {

// Unified ChronaVec AI Memory Engine:
//   - Multi-layer HNSW Vector Index (Cosine / L2 / Inner Product)
//   - Okapi BM25 Inverted Index (exact lexical recall)
//   - Reciprocal Rank Fusion (RRF) Hybrid Search
//   - MVCC Time-Travel Timeline (O(log V) point-in-time queries, go_back(N), diff, rollback)
//   - Optional CRC32-protected Binary WAL for crash recovery
class ChronaVecEngine {
public:
    explicit ChronaVecEngine(std::size_t dim,
                             Metric metric = Metric::Cosine,
                             std::size_t M = 16,
                             std::size_t ef_construction = 128,
                             std::string wal_path = "")
        : dim_(dim),
          hnsw_(dim, metric, M, ef_construction),
          wal_path_(std::move(wal_path)) {
        if (!wal_path_.empty()) {
            wal_.emplace(wal_path_);
            recover_from_wal();
        }
    }

    SeqNum current_seq() const noexcept { return current_seq_; }
    std::size_t dim() const noexcept { return dim_; }
    std::size_t total_versions() const noexcept { return total_versions_; }
    std::size_t unique_docs() const noexcept { return timeline_.size(); }

    // Insert or update a document version at a new monotonic sequence number.
    SeqNum upsert(DocId doc_id,
                  std::vector<float> embedding,
                  std::string text,
                  std::string metadata = "") {
        const SeqNum seq = ++current_seq_;
        DocVersion v{doc_id, seq, EditKind::Upsert, std::move(text), std::move(metadata), std::move(embedding)};

        if (wal_) wal_->append(v);
        apply_version(v);
        return seq;
    }

    // Soft-delete a document via a tombstone version (older snapshots still see it!).
    SeqNum remove(DocId doc_id) {
        const SeqNum seq = ++current_seq_;
        DocVersion v{doc_id, seq, EditKind::Delete, "", "", {}};
        if (wal_) wal_->append(v);
        timeline_[doc_id].push_back(std::move(v));
        ++total_versions_;
        return seq;
    }

    // Retrieve the exact version of `doc_id` visible at `as_of_seq` (default: HEAD).
    // Uses O(log V) binary search across the document's version timeline.
    const DocVersion* get(DocId doc_id, std::optional<SeqNum> as_of_seq = std::nullopt) const noexcept {
        const SeqNum target = as_of_seq.value_or(current_seq_);
        auto it = timeline_.find(doc_id);
        if (it == timeline_.end()) return nullptr;
        const auto& vers = it->second;
        // Find last version with seq <= target.
        auto ub = std::upper_bound(vers.begin(), vers.end(), target,
                                   [](SeqNum s, const DocVersion& dv) { return s < dv.seq; });
        if (ub == vers.begin()) return nullptr;
        const DocVersion& found = *std::prev(ub);
        return (found.kind == EditKind::Upsert) ? &found : nullptr;
    }

    // True iff `seq` is the exact latest visible version of `doc_id` at snapshot `as_of_seq`.
    bool is_visible_at(DocId doc_id, SeqNum seq, SeqNum as_of_seq) const noexcept {
        const DocVersion* v = get(doc_id, as_of_seq);
        return v != nullptr && v->seq == seq;
    }

    // Pure HNSW semantic vector search at HEAD or any historical sequence number.
    std::vector<SearchHit> search_vector(const std::vector<float>& query_vec,
                                         std::size_t k = 10,
                                         std::size_t ef_search = 64,
                                         std::optional<SeqNum> as_of_seq = std::nullopt) const {
        const SeqNum snap = as_of_seq.value_or(current_seq_);
        auto raw = hnsw_.search(query_vec, k, ef_search, [&](DocId id, SeqNum seq) {
            return is_visible_at(id, seq, snap);
        });
        std::vector<SearchHit> hits;
        hits.reserve(raw.size());
        for (const auto& [doc_id, dist] : raw) {
            const DocVersion* v = get(doc_id, snap);
            if (!v) continue;
            hits.push_back(SearchHit{
                .doc_id      = doc_id,
                .version_seq = v->seq,
                .score       = 1.0f / (1.0f + std::max(0.0f, dist)),
                .vector_dist = dist,
                .bm25_score  = 0.0f,
                .text        = v->text,
                .metadata    = v->metadata,
            });
        }
        return hits;
    }

    // Hybrid RAG Search combining HNSW Vector + Okapi BM25 via Reciprocal Rank Fusion (RRF).
    // Supports exact time-travel snapshots via `as_of_seq`.
    std::vector<SearchHit> search_hybrid(const std::vector<float>& query_vec,
                                         const std::string& query_text,
                                         std::size_t k = 10,
                                         std::optional<SeqNum> as_of_seq = std::nullopt,
                                         std::size_t ef_search = 64,
                                         float rrf_k = 60.0f) const {
        const SeqNum snap = as_of_seq.value_or(current_seq_);
        const std::size_t fetch_k = std::max<std::size_t>(k * 3, 20);

        auto vec_hits = hnsw_.search(query_vec, fetch_k, ef_search, [&](DocId id, SeqNum seq) {
            return is_visible_at(id, seq, snap);
        });
        auto bm25_hits = bm25_.search(query_text, fetch_k, [&](DocId id, SeqNum seq) {
            return is_visible_at(id, seq, snap);
        });

        struct Agg {
            float rrf{0.0f};
            float vdist{0.0f};
            float bm25{0.0f};
        };
        std::unordered_map<DocId, Agg> fused;

        for (std::size_t r = 0; r < vec_hits.size(); ++r) {
            auto& a = fused[vec_hits[r].first];
            a.rrf  += 1.0f / (rrf_k + static_cast<float>(r + 1));
            a.vdist = vec_hits[r].second;
        }
        for (std::size_t r = 0; r < bm25_hits.size(); ++r) {
            auto& a = fused[bm25_hits[r].first];
            a.rrf += 1.0f / (rrf_k + static_cast<float>(r + 1));
            a.bm25 = bm25_hits[r].second;
        }

        std::vector<std::pair<DocId, Agg>> ranked(fused.begin(), fused.end());
        std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
            return a.second.rrf > b.second.rrf;
        });

        std::vector<SearchHit> out;
        out.reserve(std::min(k, ranked.size()));
        for (std::size_t i = 0; i < ranked.size() && i < k; ++i) {
            const DocVersion* v = get(ranked[i].first, snap);
            if (!v) continue;
            out.push_back(SearchHit{
                .doc_id      = ranked[i].first,
                .version_seq = v->seq,
                .score       = ranked[i].second.rrf,
                .vector_dist = ranked[i].second.vdist,
                .bm25_score  = ranked[i].second.bm25,
                .text        = v->text,
                .metadata    = v->metadata,
            });
        }
        return out;
    }

    // Time-travel helper: query relative to HEAD ("go back 500 or 1,000,000 edits").
    SeqNum seq_steps_ago(SeqNum steps) const noexcept {
        return (steps >= current_seq_) ? 0 : (current_seq_ - steps);
    }

    // Non-destructive rollback: appends inverse MVCC versions so history itself is preserved!
    // Allows auditing or even rolling FORWARD again if desired.
    SeqNum rollback_to(SeqNum target_seq) {
        if (target_seq >= current_seq_) return current_seq_;

        std::vector<std::pair<DocId, DocVersion>> to_restore;
        std::vector<DocId> to_delete;

        for (const auto& [doc_id, _] : timeline_) {
            const DocVersion* cur = get(doc_id, current_seq_);
            const DocVersion* old = get(doc_id, target_seq);
            if (old == nullptr && cur != nullptr) {
                to_delete.push_back(doc_id);
            } else if (old != nullptr && (cur == nullptr || cur->seq != old->seq)) {
                to_restore.emplace_back(doc_id, *old);
            }
        }

        for (DocId id : to_delete) {
            remove(id);
        }
        for (auto& [id, old_v] : to_restore) {
            upsert(id, old_v.embedding, old_v.text, old_v.metadata);
        }
        return current_seq_;
    }

    // Compute exact added/updated/deleted diff between two time-travel sequence points.
    TimeDiff diff(SeqNum from_seq, SeqNum to_seq) const {
        TimeDiff d{from_seq, to_seq, {}, {}, {}};
        for (const auto& [doc_id, _] : timeline_) {
            const DocVersion* a = get(doc_id, from_seq);
            const DocVersion* b = get(doc_id, to_seq);
            if (a == nullptr && b != nullptr) {
                d.added.push_back(doc_id);
            } else if (a != nullptr && b == nullptr) {
                d.deleted.push_back(doc_id);
            } else if (a != nullptr && b != nullptr && a->seq != b->seq) {
                d.updated.push_back(doc_id);
            }
        }
        return d;
    }

    // Return full chronological audit trail for a single AI memory document.
    std::vector<const DocVersion*> history(DocId doc_id) const {
        std::vector<const DocVersion*> out;
        auto it = timeline_.find(doc_id);
        if (it == timeline_.end()) return out;
        out.reserve(it->second.size());
        for (const auto& v : it->second) {
            out.push_back(&v);
        }
        return out;
    }

private:
    void apply_version(DocVersion& v) {
        hnsw_.insert(v.doc_id, v.seq, v.embedding);
        bm25_.add_version(v.doc_id, v.seq, v.text);
        timeline_[v.doc_id].push_back(std::move(v));
        ++total_versions_;
    }

    void recover_from_wal() {
        auto records = wal_->replay();
        for (auto& rec : records) {
            if (rec.seq > current_seq_) current_seq_ = rec.seq;
            if (rec.kind == EditKind::Upsert) {
                apply_version(rec);
            } else {
                timeline_[rec.doc_id].push_back(std::move(rec));
                ++total_versions_;
            }
        }
    }

    std::size_t                                         dim_;
    HNSWIndex                                           hnsw_;
    BM25Index                                           bm25_;
    std::string                                         wal_path_;
    std::optional<BinaryWAL>                            wal_;
    std::unordered_map<DocId, std::vector<DocVersion>>  timeline_;
    SeqNum                                              current_seq_{0};
    std::size_t                                         total_versions_{0};
};

} // namespace chronavec
