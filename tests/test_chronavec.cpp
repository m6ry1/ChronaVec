#include <cassert>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

#include "chronavec/engine.hpp"

using namespace chronavec;

static void test_time_travel_and_go_back() {
    ChronaVecEngine db(4, Metric::Cosine);

    // Perform 600 sequential edits to doc 1 so we can jump back 500 edits cleanly.
    for (int i = 1; i <= 600; ++i) {
        std::vector<float> v = {static_cast<float>(i), 1.0f, 0.0f, 0.0f};
        db.upsert(1, v, "version_" + std::to_string(i), "edit");
    }
    assert(db.current_seq() == 600);
    assert(db.get(1)->text == "version_600");

    // Go back exactly 500 edits -> seq 100!
    const SeqNum seq_500_ago = db.seq_steps_ago(500);
    assert(seq_500_ago == 100);
    assert(db.get(1, seq_500_ago)->text == "version_100");
    assert(db.history(1).size() == 600);
    std::cout << "[PASS] test_time_travel_and_go_back (600 versions, exact jump -500)\n";
}

static void test_hybrid_rrf_and_delete_visibility() {
    ChronaVecEngine db(3, Metric::Cosine);
    const SeqNum s1 = db.upsert(10, {1.0f, 0.0f, 0.0f}, "Error ERR_CUDA_OOM during Llama fine-tuning", "gpu");
    db.upsert(20, {0.98f, 0.1f, 0.0f}, "Standard Kubernetes pod scheduling guide", "k8s");

    auto hits = db.search_hybrid({0.95f, 0.05f, 0.0f}, "ERR_CUDA_OOM", 2);
    assert(!hits.empty() && hits[0].doc_id == 10);

    // Delete doc 10 -> invisible at HEAD, still visible at snapshot s1!
    db.remove(10);
    assert(db.get(10) == nullptr);
    assert(db.get(10, s1) != nullptr);

    auto past_hits = db.search_hybrid({0.95f, 0.05f, 0.0f}, "ERR_CUDA_OOM", 2, s1);
    assert(!past_hits.empty() && past_hits[0].doc_id == 10);
    std::cout << "[PASS] test_hybrid_rrf_and_delete_visibility\n";
}

static void test_non_destructive_rollback_and_diff() {
    ChronaVecEngine db(3, Metric::L2);
    db.upsert(1, {0.0f, 0.0f, 0.0f}, "clean doc A");
    db.upsert(2, {1.0f, 0.0f, 0.0f}, "clean doc B");
    const SeqNum snap = db.current_seq();

    db.upsert(1, {0.1f, 0.0f, 0.0f}, "corrupted doc A");
    db.upsert(3, {2.0f, 0.0f, 0.0f}, "spurious doc C");
    db.remove(2);

    auto d = db.diff(snap, db.current_seq());
    assert(d.added.size() == 1 && d.updated.size() == 1 && d.deleted.size() == 1);

    db.rollback_to(snap);
    assert(db.get(1)->text == "clean doc A");
    assert(db.get(2)->text == "clean doc B");
    assert(db.get(3) == nullptr);
    std::cout << "[PASS] test_non_destructive_rollback_and_diff\n";
}

static void test_crc32_wal_persistence_and_torn_tail() {
    const std::string wal_path = "/tmp/chronavec_test.cwal";
    std::remove(wal_path.c_str());

    {
        ChronaVecEngine db(3, Metric::Cosine, 16, 64, wal_path);
        db.upsert(100, {1.0f, 0.0f, 0.0f}, "persistent AI memory one", "m1");
        db.upsert(200, {0.0f, 1.0f, 0.0f}, "persistent AI memory two", "m2");
    }

    // Inject garbage torn tail simulating sudden power loss
    {
        std::ofstream bad(wal_path, std::ios::binary | std::ios::app);
        bad.write("\xDE\xAD\xBE\xEF\x01\x02", 6);
    }

    {
        ChronaVecEngine recovered(3, Metric::Cosine, 16, 64, wal_path);
        assert(recovered.unique_docs() == 2);
        assert(recovered.get(100)->text == "persistent AI memory one");
        assert(recovered.get(200)->text == "persistent AI memory two");
    }
    std::remove(wal_path.c_str());
    std::cout << "[PASS] test_crc32_wal_persistence_and_torn_tail\n";
}

int main() {
    test_time_travel_and_go_back();
    test_hybrid_rrf_and_delete_visibility();
    test_non_destructive_rollback_and_diff();
    test_crc32_wal_persistence_and_torn_tail();
    std::cout << "\nALL 4/4 CHRONAVEC C++20 TEST SUITES PASSED.\n";
    return 0;
}
