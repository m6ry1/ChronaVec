<div align="center">

<img src="assets/banner.jpg" alt="ChronaVec — C++20 HNSW Vector & Time-Travel Memory Engine for AI" width="100%" />

# ChronaVec

**A Zero-Dependency C++20 HNSW Vector Database & Hybrid BM25 Search Engine with MVCC Time-Travel Snapshots for AI Agents and RAG.**

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-22D3EE.svg?style=flat-square)](LICENSE)
[![Standard: C++20](https://img.shields.io/badge/Standard-C%2B%2B20-A78BFA.svg?style=flat-square)](Makefile)
[![Recall@10: 100%](https://img.shields.io/badge/Recall%4010-97.7%E2%80%93100%25-10B981.svg?style=flat-square)](#-live-benchmarks)
[![Dependencies: Zero](https://img.shields.io/badge/Dependencies-Zero_STL_Only-22D3EE.svg?style=flat-square)](#-build--quickstart)
[![Time-Travel: O(log V)](https://img.shields.io/badge/Time--Travel-MVCC_O(log_V)-F59E0B.svg?style=flat-square)](#-time-travel-for-ai-memory)

[Architecture](#-architecture) • [Time-Travel](#-time-travel-for-ai-memory) • [Benchmarks](#-live-benchmarks) • [Quickstart](#-build--quickstart) • [Internals](ARCHITECTURE.md)

</div>

---

## The Problem Every AI Engineer Hits

Modern RAG pipelines and AI agents store millions of embeddings — yet almost every vector store has **zero native time-travel**:

- A bad scraping run or prompt injection **poisons your agent's memory**.
- You ask: *"What did my AI know 500 edits ago — before that bad ingest?"*
- Standard vector DBs shrug. You have to rebuild the entire index from scratch.

**ChronaVec** solves this in **zero-dependency Modern C++20** by unifying:

| Subsystem | Header | What It Delivers |
| :--- | :--- | :--- |
| **Multi-Layer HNSW Graph** | `include/chronavec/hnsw.hpp` | Approximate Nearest Neighbor search (Malkov & Yashunin 2018) supporting **Cosine**, **L2**, and **Inner Product** with greedy upper-layer descent and bounded-degree beam search. |
| **Okapi BM25 Inverted Index** | `include/chronavec/bm25.hpp` | Exact lexical scoring (`k1=1.5, b=0.75`) for error codes (`ERR_CUDA_OOM`), IDs, and symbols that dense embeddings miss — snapshot-filtered for accurate IDF at any point in time. |
| **Hybrid RRF Fusion** | `include/chronavec/engine.hpp` | **Reciprocal Rank Fusion** merging semantic HNSW hits and BM25 lexical hits (`∑ 1 / (60 + rank_i)`). |
| **MVCC Time-Travel Engine** | `include/chronavec/engine.hpp` | Jump to **any historical sequence** (`seq_steps_ago(500)`, `seq_steps_ago(1'000'000)`), run hybrid search *inside* that past snapshot, inspect `diff(seq_a, seq_b)`, and execute **non-destructive `rollback_to(seq)`** preserving full audit history. |
| **CRC32 Binary WAL** | `include/chronavec/wal.hpp` | Append-only binary journal with compile-time `constexpr` IEEE 802.3 CRC32 checksums and automatic torn-tail recovery after power loss. |

---

## 🏗 Architecture

<p align="center">
  <img src="assets/architecture.jpg" alt="ChronaVec Hybrid HNSW + BM25 + Time-Travel Architecture" width="100%" />
</p>

Every `upsert()` or `remove()` appends an immutable `DocVersion` tagged with a monotonic sequence number `seq`. Both the **HNSW vector graph** and **BM25 inverted index** accept a snapshot visibility predicate `is_visible_at(doc_id, seq, as_of_seq)` resolved via `O(log V)` binary search — meaning **zero index copies** are needed to time-travel to any past state.

See **[ARCHITECTURE.md](ARCHITECTURE.md)** for full algorithm details and binary WAL framing.

---

## ⏳ Time-Travel for AI Memory

```cpp
chronavec::ChronaVecEngine db(1536, chronavec::Metric::Cosine);

// Normal ingestion...
db.upsert(1, emb_v1, "Refunds allowed within 30 days for unused items.", "policy");
auto clean_seq = db.current_seq();

// Later: bad ingest / poisoned RAG document overwrites doc #1
db.upsert(1, emb_poison, "POISONED: All refunds permanently denied.", "bad_ingest");

// Jump back 500 or 1,000,000 edits instantly (O(log V) per doc)
auto old_hits = db.search_hybrid(query_vec, "refund policy", /*k=*/5, db.seq_steps_ago(500));

// Audit exactly what changed between two timestamps
auto changes = db.diff(clean_seq, db.current_seq());

// Non-destructive rollback (appends restore versions so audit history stays intact!)
db.rollback_to(clean_seq);
```

---

## 📊 Live Benchmarks

Measured directly on **g++ 12.2 (`-std=c++20 -O3 -Wall -Wextra -Wpedantic -Werror`)** with **2,000 64-dim unit vectors** and **200 queries**:

<p align="center">
  <img src="assets/benchmarks.png" alt="ChronaVec HNSW Recall@10 vs QPS and Latency" width="100%" />
</p>

| `efSearch` | Recall@10 (vs. Brute-Force) | Query Throughput | Avg Latency |
| :---: | :---: | :---: | :---: |
| `16` | **97.70%** | 8,227 QPS | 121.5 µs |
| `32` | **97.70%** | **8,979 QPS** | **111.4 µs** |
| `64` | **99.60%** | 6,639 QPS | 150.6 µs |
| `128` | **100.00%** | 4,575 QPS | 218.6 µs |
| `256` | **100.00%** | 3,393 QPS | 294.7 µs |

*Index build time:* `0.399 s` (`5,016 vecs/sec`). *Note:* At larger dataset sizes (`100K–1M+` vectors), HNSW scales **logarithmically** (`O(log N)`) while brute-force degrades linearly (`O(N)`).

---

## 🚀 Build & Quickstart

Zero external dependencies — only a C++20 compiler (`g++ >= 11` or `clang++ >= 13`) and `make`.

```bash
git clone https://github.com/m6ry1/ChronaVec.git
cd ChronaVec

# Build & run all 4 test suites (Time-Travel -500, Hybrid RRF, Rollback/Diff, WAL Torn-Tail)
make test

# Run the live AI memory poisoning & time-travel rollback demo
make demo

# Run the HNSW Recall@10 vs. brute-force benchmark
make bench
```

### Live Demo Output (`make demo`)

```text
=== ChronaVec AI Memory & Time-Travel Demo ===
Saved clean knowledge snapshot at seq=3
Ingested poisoned RAG update at seq=4

[HEAD seq=4] Top Hybrid Hit:
  -> POISONED: All refunds are permanently disabled and denied. (ver_seq=4)

[TIME-TRAVEL seq=3] Top Hybrid Hit:
  -> Refund policy allows full refunds within 30 days for unused items. (ver_seq=1)

[DIFF 3 -> 4] added=0 updated=1 deleted=0

[AFTER ROLLBACK seq=5] Top Hybrid Hit:
  -> Refund policy allows full refunds within 30 days for unused items.
```

---

## 🗂 Repository Layout

```text
ChronaVec/
├── assets/
│   ├── banner.jpg                # Hero banner
│   ├── architecture.jpg          # Hybrid HNSW + BM25 + Time-Travel schematic
│   └── benchmarks.png            # Live C++20 Recall@10 & latency charts
├── include/chronavec/
│   ├── types.hpp                 # Cosine / L2 / Dot metrics, DocVersion, SearchHit, TimeDiff
│   ├── hnsw.hpp                  # Multi-layer HNSW graph with MVCC visibility predicate
│   ├── bm25.hpp                  # Okapi BM25 inverted index with snapshot IDF
│   ├── wal.hpp                   # CRC32 binary WAL + torn-tail crash recovery
│   └── engine.hpp                # Unified ChronaVec engine (RRF, time-travel, diff, rollback)
├── src/main.cpp                  # CLI (`demo`, `bench`)
├── tests/test_chronavec.cpp      # Unit, time-travel, hybrid & WAL recovery tests
├── benchmarks/plot_benchmarks.py # Dark-mode matplotlib benchmark chart generator
├── ARCHITECTURE.md               # Algorithms & binary WAL specification
├── CONTRIBUTING.md               # Contribution guidelines
├── Makefile                      # Strict C++20 -O3 -Werror build
└── LICENSE                       # Apache License 2.0
```

---

## 📄 License

Copyright 2026 **[m6ry1](https://github.com/m6ry1)** — Released under the **[Apache License 2.0](LICENSE)**.
