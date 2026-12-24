#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace chronavec {

using DocId  = std::uint64_t;
using SeqNum = std::uint64_t;

enum class Metric : std::uint8_t {
    Cosine       = 0,
    L2           = 1,
    InnerProduct = 2,
};

enum class EditKind : std::uint8_t {
    Upsert = 1,
    Delete = 2,
};

inline float dot_product(const float* a, const float* b, std::size_t dim) noexcept {
    float acc = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) {
        acc += a[i] * b[i];
    }
    return acc;
}

inline float l2_distance_sq(const float* a, const float* b, std::size_t dim) noexcept {
    float acc = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) {
        const float d = a[i] - b[i];
        acc += d * d;
    }
    return acc;
}

inline float cosine_distance(const float* a, const float* b, std::size_t dim) noexcept {
    float dot = 0.0f, na = 0.0f, nb = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) {
        dot += a[i] * b[i];
        na  += a[i] * a[i];
        nb  += b[i] * b[i];
    }
    const float denom = std::sqrt(na) * std::sqrt(nb);
    if (denom < 1e-12f) return 1.0f;
    return 1.0f - (dot / denom);
}

inline float compute_distance(const float* a, const float* b, std::size_t dim, Metric metric) noexcept {
    switch (metric) {
        case Metric::Cosine:       return cosine_distance(a, b, dim);
        case Metric::L2:           return l2_distance_sq(a, b, dim);
        case Metric::InnerProduct: return -dot_product(a, b, dim);
    }
    return 1.0f;
}

// Single immutable version entry stored in the MVCC time-travel timeline.
struct DocVersion {
    DocId              doc_id{0};
    SeqNum             seq{0};
    EditKind           kind{EditKind::Upsert};
    std::string        text;
    std::string        metadata;
    std::vector<float> embedding;
};

struct SearchHit {
    DocId       doc_id{0};
    SeqNum      version_seq{0};
    float       score{0.0f};      // Unified relevance score (higher = better)
    float       vector_dist{0.0f};
    float       bm25_score{0.0f};
    std::string text;
    std::string metadata;
};

struct TimeDiff {
    SeqNum             from_seq{0};
    SeqNum             to_seq{0};
    std::vector<DocId> added;
    std::vector<DocId> updated;
    std::vector<DocId> deleted;
};

} // namespace chronavec
