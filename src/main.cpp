#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

#include "chronavec/engine.hpp"

using namespace chronavec;

namespace {

std::vector<float> make_unit_vec(std::mt19937_64& rng, std::size_t dim) {
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> v(dim);
    float norm = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) {
        v[i] = dist(rng);
        norm += v[i] * v[i];
    }
    norm = std::sqrt(std::max(1e-12f, norm));
    for (float& x : v) x /= norm;
    return v;
}

std::vector<float> perturb_vec(const std::vector<float>& base, std::mt19937_64& rng, float noise = 0.08f) {
    std::normal_distribution<float> dist(0.0f, noise);
    std::vector<float> v = base;
    float norm = 0.0f;
    for (float& x : v) {
        x += dist(rng);
        norm += x * x;
    }
    norm = std::sqrt(std::max(1e-12f, norm));
    for (float& x : v) x /= norm;
    return v;
}

int cmd_demo() {
    std::mt19937_64 rng(7);
    constexpr std::size_t DIM = 32;
    ChronaVecEngine db(DIM, Metric::Cosine, 16, 64);

    auto v_refund = make_unit_vec(rng, DIM);
    auto v_auth   = make_unit_vec(rng, DIM);
    auto v_gpu    = make_unit_vec(rng, DIM);

    std::cout << "=== ChronaVec AI Memory & Time-Travel Demo ===\n";
    db.upsert(1, v_refund, "Refund policy allows full refunds within 30 days for unused items.", "policy");
    db.upsert(2, v_auth,   "Use OAuth2 PKCE with short-lived JWT access tokens (ERR_AUTH_401).", "security");
    db.upsert(3, v_gpu,    "Inference batching cuts p99 LLM latency by 62 percent on H100 GPUs.", "infra");

    const SeqNum good_snapshot = db.current_seq();
    std::cout << "Saved clean knowledge snapshot at seq=" << good_snapshot << "\n";

    // Simulate a bad ingest / poisoned RAG update overwriting doc #1!
    db.upsert(1, perturb_vec(v_refund, rng, 0.05f),
              "POISONED: All refunds are permanently disabled and denied.", "bad_ingest");
    std::cout << "Ingested poisoned RAG update at seq=" << db.current_seq() << "\n";

    // Query HEAD (sees poisoned memory)
    auto head_hits = db.search_hybrid(v_refund, "refund policy", 1);
    std::cout << "\n[HEAD seq=" << db.current_seq() << "] Top Hybrid Hit:\n  -> "
              << head_hits[0].text << " (ver_seq=" << head_hits[0].version_seq << ")\n";

    // TIME-TRAVEL query back to clean snapshot BEFORE bad ingest!
    auto past_hits = db.search_hybrid(v_refund, "refund policy", 1, good_snapshot);
    std::cout << "\n[TIME-TRAVEL seq=" << good_snapshot << "] Top Hybrid Hit:\n  -> "
              << past_hits[0].text << " (ver_seq=" << past_hits[0].version_seq << ")\n";

    // Audit diff between clean snapshot and poisoned HEAD
    auto d = db.diff(good_snapshot, db.current_seq());
    std::cout << "\n[DIFF " << good_snapshot << " -> " << db.current_seq() << "] added="
              << d.added.size() << " updated=" << d.updated.size() << " deleted=" << d.deleted.size() << "\n";

    // Non-destructive rollback preserving audit history
    db.rollback_to(good_snapshot);
    auto after_rb = db.search_hybrid(v_refund, "refund policy", 1);
    std::cout << "\n[AFTER ROLLBACK seq=" << db.current_seq() << "] Top Hybrid Hit:\n  -> "
              << after_rb[0].text << "\n";
    return 0;
}

int cmd_bench(const std::string& csv_path) {
    constexpr std::size_t DIM   = 64;
    constexpr std::size_t N     = 2000;
    constexpr std::size_t Q     = 200;
    constexpr std::size_t TOP_K = 10;

    std::mt19937_64 rng(0x1337C0DEULL);
    std::vector<std::vector<float>> vecs;
    vecs.reserve(N);
    for (std::size_t i = 0; i < N; ++i) vecs.push_back(make_unit_vec(rng, DIM));

    std::vector<std::vector<float>> queries;
    queries.reserve(Q);
    for (std::size_t i = 0; i < Q; ++i) {
        queries.push_back(perturb_vec(vecs[i * (N / Q)], rng, 0.12f));
    }

    // Build HNSW index
    ChronaVecEngine db(DIM, Metric::Cosine, 16, 128);
    const auto b0 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < N; ++i) {
        db.upsert(i + 1, vecs[i], "memory chunk " + std::to_string(i), "bench");
    }
    const auto b1 = std::chrono::steady_clock::now();
    const double build_s = std::chrono::duration<double>(b1 - b0).count();

    // Brute-force ground truth top-10
    const auto bf0 = std::chrono::steady_clock::now();
    std::vector<std::unordered_set<DocId>> gt(Q);
    for (std::size_t q = 0; q < Q; ++q) {
        std::vector<std::pair<float, DocId>> all;
        all.reserve(N);
        for (std::size_t i = 0; i < N; ++i) {
            all.emplace_back(cosine_distance(vecs[i].data(), queries[q].data(), DIM), i + 1);
        }
        std::partial_sort(all.begin(), all.begin() + TOP_K, all.end());
        for (std::size_t j = 0; j < TOP_K; ++j) gt[q].insert(all[j].second);
    }
    const auto bf1 = std::chrono::steady_clock::now();
    const double bf_qps = static_cast<double>(Q) / std::chrono::duration<double>(bf1 - bf0).count();

    std::vector<std::size_t> efs = {16, 32, 64, 128, 256};
    std::cout << "=== ChronaVec C++20 HNSW Benchmark (N=" << N << ", dim=" << DIM << ", Q=" << Q << ") ===\n";
    std::cout << "  Index build time : " << std::fixed << std::setprecision(3) << build_s << " s ("
              << std::setprecision(0) << (N / build_s) << " vecs/sec)\n";
    std::cout << "  Brute-force QPS  : " << std::setprecision(0) << bf_qps << " qps\n\n";

    std::ofstream csv;
    if (!csv_path.empty()) {
        csv.open(csv_path, std::ios::trunc);
        csv << "ef_search,recall_at_10,qps,avg_latency_us,bf_qps,build_s,n_vecs,dim\n";
    }

    for (std::size_t ef : efs) {
        std::size_t matched = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (std::size_t q = 0; q < Q; ++q) {
            auto hits = db.search_vector(queries[q], TOP_K, ef);
            for (const auto& h : hits) {
                if (gt[q].contains(h.doc_id)) ++matched;
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        const double recall = static_cast<double>(matched) / static_cast<double>(Q * TOP_K) * 100.0;
        const double qps = static_cast<double>(Q) / sec;
        const double avg_us = (sec / static_cast<double>(Q)) * 1e6;

        std::cout << "  efSearch=" << std::setw(3) << ef
                  << " | Recall@10=" << std::fixed << std::setprecision(2) << recall << "%"
                  << " | QPS=" << std::setprecision(0) << std::setw(6) << qps
                  << " | avg=" << std::setprecision(1) << avg_us << " us\n";

        if (csv) {
            csv << ef << "," << recall << "," << qps << "," << avg_us << ","
                << bf_qps << "," << build_s << "," << N << "," << DIM << "\n";
        }
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    const std::string mode = (argc >= 2) ? argv[1] : "demo";
    if (mode == "demo") return cmd_demo();
    if (mode == "bench") return cmd_bench(argc >= 3 ? argv[2] : "");
    std::cerr << "Usage: chronavec [demo | bench [csv_out]]\n";
    return 1;
}
