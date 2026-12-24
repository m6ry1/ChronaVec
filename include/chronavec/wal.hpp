#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "types.hpp"

namespace chronavec {

constexpr std::array<std::uint32_t, 256> make_crc32_table() noexcept {
    std::array<std::uint32_t, 256> table{};
    for (std::uint32_t i = 0; i < 256; ++i) {
        std::uint32_t c = i;
        for (int j = 0; j < 8; ++j) {
            c = (c & 1U) ? (0xEDB88320U ^ (c >> 1U)) : (c >> 1U);
        }
        table[i] = c;
    }
    return table;
}

inline constexpr auto CRC32_TABLE = make_crc32_table();

inline std::uint32_t compute_crc32(const std::uint8_t* data, std::size_t len) noexcept {
    std::uint32_t crc = 0xFFFFFFFFU;
    for (std::size_t i = 0; i < len; ++i) {
        crc = CRC32_TABLE[(crc ^ data[i]) & 0xFFU] ^ (crc >> 8U);
    }
    return crc ^ 0xFFFFFFFFU;
}

// Append-only CRC32-protected binary WAL for crash-safe AI memory persistence.
class BinaryWAL {
public:
    explicit BinaryWAL(std::string path) : path_(std::move(path)) {}

    bool append(const DocVersion& v) const {
        std::vector<std::uint8_t> payload;
        auto push_pod = [&](const auto& val) {
            const auto* p = reinterpret_cast<const std::uint8_t*>(&val);
            payload.insert(payload.end(), p, p + sizeof(val));
        };
        const std::uint8_t kind_b = static_cast<std::uint8_t>(v.kind);
        const std::uint32_t tlen  = static_cast<std::uint32_t>(v.text.size());
        const std::uint32_t mlen  = static_cast<std::uint32_t>(v.metadata.size());
        const std::uint32_t dim   = static_cast<std::uint32_t>(v.embedding.size());

        push_pod(v.doc_id);
        push_pod(v.seq);
        push_pod(kind_b);
        push_pod(tlen);
        payload.insert(payload.end(), v.text.begin(), v.text.end());
        push_pod(mlen);
        payload.insert(payload.end(), v.metadata.begin(), v.metadata.end());
        push_pod(dim);
        if (dim > 0) {
            const auto* fp = reinterpret_cast<const std::uint8_t*>(v.embedding.data());
            payload.insert(payload.end(), fp, fp + dim * sizeof(float));
        }

        const std::uint32_t plen = static_cast<std::uint32_t>(payload.size());
        const std::uint32_t crc  = compute_crc32(payload.data(), payload.size());

        std::ofstream out(path_, std::ios::binary | std::ios::app);
        if (!out) return false;
        out.write(reinterpret_cast<const char*>(&plen), sizeof(plen));
        out.write(reinterpret_cast<const char*>(&crc), sizeof(crc));
        out.write(reinterpret_cast<const char*>(payload.data()),
                  static_cast<std::streamsize>(payload.size()));
        return out.good();
    }

    // Recovers all valid records from disk, stopping gracefully on any torn/corrupted tail.
    std::vector<DocVersion> replay() const {
        std::vector<DocVersion> out;
        std::ifstream in(path_, std::ios::binary);
        if (!in) return out;

        while (true) {
            std::uint32_t plen = 0, stored_crc = 0;
            if (!in.read(reinterpret_cast<char*>(&plen), sizeof(plen))) break;
            if (!in.read(reinterpret_cast<char*>(&stored_crc), sizeof(stored_crc))) break;

            std::vector<std::uint8_t> payload(plen);
            if (!in.read(reinterpret_cast<char*>(payload.data()),
                         static_cast<std::streamsize>(plen))) {
                break; // Torn tail
            }
            if (compute_crc32(payload.data(), payload.size()) != stored_crc) {
                break; // Corrupted frame
            }

            std::size_t off = 0;
            auto read_pod = [&](auto& val) -> bool {
                if (off + sizeof(val) > payload.size()) return false;
                std::memcpy(&val, payload.data() + off, sizeof(val));
                off += sizeof(val);
                return true;
            };

            DocVersion v{};
            std::uint8_t kind_b = 0;
            std::uint32_t tlen = 0, mlen = 0, dim = 0;
            if (!read_pod(v.doc_id) || !read_pod(v.seq) || !read_pod(kind_b) || !read_pod(tlen)) break;
            v.kind = static_cast<EditKind>(kind_b);
            if (off + tlen > payload.size()) break;
            v.text.assign(reinterpret_cast<const char*>(payload.data() + off), tlen);
            off += tlen;

            if (!read_pod(mlen) || off + mlen > payload.size()) break;
            v.metadata.assign(reinterpret_cast<const char*>(payload.data() + off), mlen);
            off += mlen;

            if (!read_pod(dim) || off + dim * sizeof(float) > payload.size()) break;
            v.embedding.resize(dim);
            if (dim > 0) {
                std::memcpy(v.embedding.data(), payload.data() + off, dim * sizeof(float));
            }
            out.push_back(std::move(v));
        }
        return out;
    }

private:
    std::string path_;
};

} // namespace chronavec
