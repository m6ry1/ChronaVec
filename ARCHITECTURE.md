# ChronaVec Architecture & Internals

## 1. Multi-Layer HNSW Graph (`include/chronavec/hnsw.hpp`)

- Level sampling follows an exponential decay distribution:
  `level = floor(-ln(U(0, 1)) * (1 / ln(M)))`
- Upper layers (`max_level .. 1`) perform greedy hill-climbing descent to jump close to the query neighborhood.
- Layer `0` executes bounded beam search (`efSearch`) using a min-heap of unexpanded candidates and a max-heap of top-`ef` results.
- Every graph node carries `(doc_id, seq)`. During search, a caller-supplied predicate `is_visible(doc_id, seq)` filters out stale/overwritten/deleted versions for the exact requested time-travel snapshot.

## 2. Okapi BM25 + Reciprocal Rank Fusion (`bm25.hpp`, `engine.hpp`)

- Tokenizer lowercases and extracts alphanumeric/underscore tokens (`length >= 2`), preserving exact technical identifiers such as `ERR_CUDA_OOM`.
- Snapshot-aware IDF computes document frequency strictly across postings visible at `as_of_seq`.
- Hybrid ranking fuses HNSW vector hits and BM25 keyword hits using RRF:
  `RRF(d) = 1 / (60 + rank_vec(d)) + 1 / (60 + rank_bm25(d))`

## 3. MVCC Time-Travel Timeline

Each `DocId` maintains a sorted append-only `std::vector<DocVersion>` ordered by monotonic `SeqNum`.
- `get(doc_id, as_of_seq)` runs `std::upper_bound` in **O(log V)** time.
- `remove(doc_id)` appends an `EditKind::Delete` tombstone so older snapshots remain intact.
- `rollback_to(target_seq)` is **non-destructive**: it appends restoring `Upsert` / `Delete` versions at new sequence numbers, preserving a complete audit trail.

## 4. Binary WAL Frame Format (`include/chronavec/wal.hpp`)

```text
+---------------+---------------+-----------------------------------------------+
| payload_len   | crc32 (IEEE)  | payload (doc_id, seq, kind, text, meta, vec)  |
| uint32 (4B)   | uint32 (4B)   | variable length, little-endian                |
+---------------+---------------+-----------------------------------------------+
```

On startup, `BinaryWAL::replay()` verifies the CRC32 of every frame and halts cleanly on any truncated or corrupted tail record.
