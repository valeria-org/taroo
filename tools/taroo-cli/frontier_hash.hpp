#pragma once

// SHA-256 of a vmeval frontier snapshot, for the CLI's resume protocol: a
// resume request names the hash of the exact frontier JSON bytes it answers,
// so a request written for an older frontier is ignored.
//
// Providers: BCrypt on Windows, OpenSSL when TAROO_CLI_HASH_OPENSSL is
// defined, else LLVM's SHA256. LLVM 21's SHA256 loses the high bits of the
// message length at 512 MiB (also with chunked updates), so that fallback
// refuses inputs of that size or more instead of returning a wrong digest.

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <bcrypt.h>
#elif defined(TAROO_CLI_HASH_OPENSSL)
#include <openssl/evp.h>
#else
#include <llvm/ADT/ArrayRef.h>
#include <llvm/Support/SHA256.h>
#endif

namespace taroo::cli {

// Incremental SHA-256 over exactly the bytes passed to update().
//
// Errors are sticky: once update() fails (the provider failed, the total
// length would overflow the 64-bit bit count, or the LLVM fallback reached
// 512 MiB) the hasher is poisoned, and every later update() and finish()
// fails too. finish() can be called once.
class FrontierHasher {
public:
    FrontierHasher() {
#if defined(_WIN32)
        ULONG object_bytes = 0, written = 0;
        valid_ = BCryptOpenAlgorithmProvider(&algorithm_, BCRYPT_SHA256_ALGORITHM, nullptr, 0) >= 0;
        if (valid_)
            valid_ = BCryptGetProperty(algorithm_, BCRYPT_OBJECT_LENGTH, reinterpret_cast<PUCHAR>(&object_bytes),
                                       sizeof(object_bytes), &written, 0) >= 0;
        if (valid_) {
            object_.resize(object_bytes);
            valid_ = BCryptCreateHash(algorithm_, &hash_, object_.data(), object_bytes, nullptr, 0, 0) >= 0;
        }
#elif defined(TAROO_CLI_HASH_OPENSSL)
        context_ = EVP_MD_CTX_new();
        valid_ = context_ && EVP_DigestInit_ex(context_, EVP_sha256(), nullptr) == 1;
#endif
    }
    FrontierHasher(const FrontierHasher &) = delete;
    FrontierHasher &operator=(const FrontierHasher &) = delete;
    ~FrontierHasher() {
#if defined(_WIN32)
        if (hash_) BCryptDestroyHash(hash_);
        if (algorithm_) BCryptCloseAlgorithmProvider(algorithm_, 0);
#elif defined(TAROO_CLI_HASH_OPENSSL)
        if (context_) EVP_MD_CTX_free(context_);
#endif
    }

    // Hashes `input` after everything passed before. False (and poisoned)
    // on failure, or when already poisoned or finished.
    bool update(std::string_view input) {
        if (!valid_ || finished_) return false;
        if (input.size() > std::numeric_limits<std::uint64_t>::max() / 8 - bytes_) return valid_ = false;
        bytes_ += input.size();
#if defined(_WIN32)
        while (!input.empty()) {
            const auto count = std::min<std::size_t>(input.size(), kBCryptChunk);
            valid_ = BCryptHashData(hash_, reinterpret_cast<PUCHAR>(const_cast<char *>(input.data())),
                                    static_cast<ULONG>(count), 0) >= 0;
            if (!valid_) return false;
            input.remove_prefix(count);
        }
#elif defined(TAROO_CLI_HASH_OPENSSL)
        valid_ = EVP_DigestUpdate(context_, input.data(), input.size()) == 1;
#else
        if (bytes_ >= kLlvmSha256Limit) return valid_ = false;
        hash_.update(llvm::ArrayRef(reinterpret_cast<const std::uint8_t *>(input.data()), input.size()));
#endif
        return valid_;
    }

    // The digest as 64 lowercase hex digits; nullopt when poisoned, on a
    // provider failure, or on a second call.
    std::optional<std::string> finish() {
        if (!valid_ || finished_) return std::nullopt;
        finished_ = true;
        std::array<unsigned char, 32> digest{};
#if defined(_WIN32)
        valid_ = BCryptFinishHash(hash_, digest.data(), static_cast<ULONG>(digest.size()), 0) >= 0;
#elif defined(TAROO_CLI_HASH_OPENSSL)
        unsigned size = 0;
        valid_ = EVP_DigestFinal_ex(context_, digest.data(), &size) == 1 && size == digest.size();
#else
        digest = hash_.final();
#endif
        if (!valid_) return std::nullopt;
        constexpr char hex[] = "0123456789abcdef";
        std::string result;
        result.reserve(2 * digest.size());
        for (auto value : digest) {
            result.push_back(hex[value >> 4]);
            result.push_back(hex[value & 15]);
        }
        return result;
    }

private:
#if defined(_WIN32)
    // BCryptHashData takes a ULONG length: feed large inputs in 64 MiB pieces.
    static constexpr std::size_t kBCryptChunk = std::size_t{1} << 26;
#elif !defined(TAROO_CLI_HASH_OPENSSL)
    // 512 MiB: where LLVM's SHA256 length bookkeeping goes wrong.
    static constexpr std::uint64_t kLlvmSha256Limit = std::uint64_t{1} << 29;
#endif

    bool valid_ = true, finished_ = false;
    std::uint64_t bytes_ = 0; // hashed so far
#if defined(_WIN32)
    BCRYPT_ALG_HANDLE algorithm_ = nullptr;
    BCRYPT_HASH_HANDLE hash_ = nullptr;
    std::vector<unsigned char> object_; // BCrypt's hash state
#elif defined(TAROO_CLI_HASH_OPENSSL)
    EVP_MD_CTX *context_ = nullptr;
#else
    llvm::SHA256 hash_;
#endif
};

// SHA-256 of `bytes` as lowercase hex; nullopt if the provider fails or
// refuses the size.
inline std::optional<std::string> frontier_sha256(std::string_view bytes) {
    FrontierHasher hash;
    if (!hash.update(bytes)) return std::nullopt;
    return hash.finish();
}

} // namespace taroo::cli
