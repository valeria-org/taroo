// Exception-handler discovery: parses the language-specific data that unwind
// entries name, to find code only the unwinder reaches (see exceptions.hpp).
// One Parser per image handles every scheme: PE SEH scope tables, MSVC C++
// FuncInfo (FH3 and the compressed FH4), and Itanium LSDA call-site tables.
// The record layouts follow MSVC's ehdata.h / ehdata4.h and the Itanium C++
// ABI LSDA format.

#include "taroo/discover/exceptions.hpp"

#include "taroo/image/image.hpp"

#include <algorithm>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>

namespace taroo::discover {

std::string_view to_string(HandlerKind kind) noexcept {
    switch (kind) {
    case HandlerKind::Except: return "except";
    case HandlerKind::Filter: return "filter";
    case HandlerKind::Finally: return "finally";
    case HandlerKind::Catch: return "catch";
    case HandlerKind::Cleanup: return "cleanup";
    case HandlerKind::Continuation: return "continuation";
    case HandlerKind::LandingPad: return "landing-pad";
    }
    return "?";
}

std::string_view to_string(HandlerScheme scheme) noexcept {
    switch (scheme) {
    case HandlerScheme::Seh: return "seh";
    case HandlerScheme::CxxFH3: return "fh3";
    case HandlerScheme::CxxFH4: return "fh4";
    case HandlerScheme::Lsda: return "lsda";
    }
    return "?";
}

namespace {

// DWARF EH pointer encoding (DW_EH_PE_*) bits above the value format: how
// the value is applied, and whether it addresses the pointer instead.
constexpr std::uint8_t kEhApplicationMask = 0x70;
constexpr std::uint8_t kEhAbsolute = 0x00;   // DW_EH_PE_absptr
constexpr std::uint8_t kEhPcRelative = 0x10; // DW_EH_PE_pcrel
constexpr std::uint8_t kEhIndirect = 0x80;   // DW_EH_PE_indirect
constexpr std::uint8_t kEhOmit = 0xff;       // DW_EH_PE_omit: the field is absent

// Sanity limits on counts read from (possibly hostile) handler data: a table
// claiming more entries than this is taken as not being one.
constexpr std::uint32_t kMaxScopes = 1024;       // SEH scopes, catches per try
constexpr std::uint32_t kMaxStates = 100000;     // unwind states, try blocks
constexpr std::uint32_t kMaxIpEntries = 1000000; // IP-to-state entries

// FuncInfo (FH3) magic numbers: 0x19930520..0x19930522 in the low 29 bits.
constexpr std::uint32_t kFH3MagicMask = 0x1fffffff;
constexpr std::uint32_t kFH3MagicFirst = 0x19930520;
constexpr std::uint32_t kFH3MagicLast = 0x19930522;
// FH3 record sizes on x64 (every field 4 bytes).
constexpr std::uint64_t kFH3UnwindEntrySize = 8;   // UnwindMapEntry {toState, action}
constexpr std::uint64_t kFH3UnwindActionOffset = 4; // UnwindMapEntry::action
constexpr std::uint64_t kFH3TryBlockSize = 20;     // TryBlockMapEntry
constexpr std::uint64_t kFH3HandlerTypeSize = 20;  // HandlerType
constexpr std::uint64_t kFH3HandlerOffset = 12;    // HandlerType::dispOfHandler

// FuncInfo4 (FH4) header bits.
constexpr std::uint8_t kFH4IsSeparated = 0x02; // per-segment IP-to-state maps
constexpr std::uint8_t kFH4HasBBT = 0x04;      // BBT flags field present
constexpr std::uint8_t kFH4HasUnwindMap = 0x08;
constexpr std::uint8_t kFH4HasTryMap = 0x10;
constexpr std::uint8_t kFH4UnknownFlag = 0x80; // a header this parser does not know
// HandlerType4 flag bits.
constexpr std::uint8_t kFH4HandlerHasAdjectives = 0x01;
constexpr std::uint8_t kFH4HandlerHasType = 0x02;
constexpr std::uint8_t kFH4HandlerHasCatchObject = 0x04;
constexpr std::uint8_t kFH4HandlerContinuationIsRva = 0x08;
constexpr unsigned kFH4HandlerContinuationShift = 4; // continuation count in bits 4-5
// UnwindMapEntry4 type (low two bits): 0 is a no-op entry, 3 has no object.
constexpr std::uint32_t kFH4UnwindTypeMask = 3;
constexpr std::uint32_t kFH4UnwindNoOp = 0;
constexpr std::uint32_t kFH4UnwindNoObject = 3;

// Sequential little-endian reads from the image; `ok` drops on any unmapped
// byte and stays down.
class Cursor {
public:
    Cursor(const image::BinaryImage &image, std::uint64_t at) : image_(image), at_(at) {}

    std::uint64_t at() const noexcept { return at_; }
    bool ok() const noexcept { return ok_; }

    std::uint8_t u8() { return take<std::uint8_t>(); }
    std::uint32_t u32() { return take<std::uint32_t>(); }
    std::int32_t i32() { return static_cast<std::int32_t>(take<std::uint32_t>()); }

    std::uint64_t uleb() {
        std::uint64_t value = 0;
        for (unsigned shift = 0; shift < 64 && ok_; shift += 7) {
            std::uint8_t byte = u8();
            value |= static_cast<std::uint64_t>(byte & 0x7f) << shift;
            if (!(byte & 0x80)) break;
        }
        return value;
    }

    std::int64_t sleb() {
        std::int64_t value = 0;
        unsigned shift = 0;
        std::uint8_t byte = 0;
        do {
            byte = u8();
            value |= static_cast<std::int64_t>(byte & 0x7f) << shift;
            shift += 7;
        } while ((byte & 0x80) && shift < 64 && ok_);
        if (shift < 64 && (byte & 0x40)) value |= -(std::int64_t{1} << shift);
        return value;
    }

    // FH4 compressed unsigned: the low bits of the first byte give the
    // length (1..5 bytes); the value sits above them.
    std::uint32_t fh4_unsigned() {
        static constexpr std::uint8_t kLength[16] = {1, 2, 1, 3, 1, 2, 1, 4, 1, 2, 1, 3, 1, 2, 1, 5};
        auto first = image_.read_value<std::uint8_t>(at_);
        if (!first) return fail();
        unsigned length = kLength[*first & 0x0f];
        if (length == 5) {
            ++at_;
            return u32();
        }
        std::uint32_t value = 0;
        for (unsigned i = 0; i < length; ++i) value |= static_cast<std::uint32_t>(u8()) << (8 * i);
        return value >> length;
    }

    // A DWARF EH pointer (DW_EH_PE_*): the low nibble is the value format,
    // the high bits how it applies (absolute or pc-relative only).
    std::uint64_t encoded(std::uint8_t encoding) {
        std::uint64_t field = at_;
        std::uint64_t value = 0;
        switch (encoding & 0x0f) {
        case 0x00: value = take<std::uint64_t>(); break; // absptr (64-bit targets)
        case 0x01: value = uleb(); break;                // uleb128
        case 0x02: value = take<std::uint16_t>(); break; // udata2
        case 0x03: value = u32(); break;                 // udata4
        case 0x04: value = take<std::uint64_t>(); break; // udata8
        case 0x09: value = static_cast<std::uint64_t>(sleb()); break; // sleb128
        case 0x0a: value = static_cast<std::uint64_t>(static_cast<std::int16_t>(take<std::uint16_t>())); break;
        case 0x0b: value = static_cast<std::uint64_t>(static_cast<std::int64_t>(i32())); break;
        case 0x0c: value = take<std::uint64_t>(); break; // sdata8
        default: return fail();
        }
        switch (encoding & kEhApplicationMask) {
        case kEhAbsolute: break;
        case kEhPcRelative: value += field; break;
        // textrel / datarel / funcrel / aligned: not supported, and reading
        // them as absolute would invent addresses.
        default: return fail();
        }
        if ((encoding & kEhIndirect) && ok_) {
            auto pointer = image_.read_pointer(value);
            if (!pointer) return fail();
            value = *pointer;
        }
        return value;
    }

private:
    template <class T>
    T take() {
        auto value = image_.read_value<T>(at_);
        if (!value) return static_cast<T>(fail());
        at_ += sizeof(T);
        return *value;
    }
    std::uint32_t fail() {
        ok_ = false;
        return 0;
    }

    const image::BinaryImage &image_;
    std::uint64_t at_;
    bool ok_ = true;
};

// Import or symbol name of a PE handler routine, looking through a
// `jmp [rip+slot]` import thunk.
std::string routine_name(const image::BinaryImage &image, std::uint64_t routine) {
    std::uint8_t bytes[6];
    if (image.read(routine, bytes) && bytes[0] == 0xff && bytes[1] == 0x25) {
        std::int32_t disp = static_cast<std::int32_t>(bytes[2] | bytes[3] << 8 | bytes[4] << 16 |
                                                      static_cast<std::uint32_t>(bytes[5]) << 24);
        if (const image::Import *import = image.import_at_slot(routine + 6 + disp)) return import->name;
    }
    if (const image::Import *import = image.import_at_stub(routine)) return import->name;
    if (const image::Symbol *symbol = image.symbol_at(routine)) return symbol->name;
    return {};
}

std::optional<HandlerScheme> scheme_named(std::string_view name) {
    if (name.ends_with("C_specific_handler") || name.ends_with("C_specific_handler_noexcept") ||
        name == "__GSHandlerCheck_SEH")
        return HandlerScheme::Seh;
    if (name == "__CxxFrameHandler3" || name == "__CxxFrameHandler2" || name == "__GSHandlerCheck_EH")
        return HandlerScheme::CxxFH3;
    if (name == "__CxxFrameHandler4" || name == "__GSHandlerCheck_EH4") return HandlerScheme::CxxFH4;
    return std::nullopt;
}

// Interprets the handler data of unwind entries, appending what each names
// to `out`. Each parser returns whether the data had the expected shape.
class Parser {
public:
    Parser(const image::BinaryImage &image, std::vector<ExceptionHandler> &out)
        : image_(image), base_(image.image_base()), out_(out) {}

    // SEH scope table: {count, {begin, end, handler, target}[count]}, RVAs.
    // With `strict`, rejects the whole table unless every entry is plausible.
    bool seh(const image::UnwindHandler &entry, bool strict) {
        Cursor c(image_, entry.data);
        std::uint32_t count = c.u32();
        if (!c.ok() || count == 0 || count > kMaxScopes) return false;
        struct Scope {
            std::uint32_t begin, end, handler, target;
        };
        std::vector<Scope> scopes;
        for (std::uint32_t i = 0; i < count; ++i) {
            Scope s{c.u32(), c.u32(), c.u32(), c.u32()};
            if (!c.ok()) return false;
            bool plausible = s.begin < s.end && executable(s.begin) && executable(s.end - 1) &&
                             (s.target == 0 || executable(s.target)) &&
                             (s.target != 0 ? true : executable(s.handler));
            if (!plausible) {
                if (strict) return false;
                continue;
            }
            scopes.push_back(s);
        }
        for (const Scope &s : scopes) {
            ExceptionHandler h = make(entry, HandlerScheme::Seh);
            h.try_begin = base_ + s.begin;
            h.try_end = base_ + s.end;
            if (s.target != 0) {
                h.kind = HandlerKind::Except;
                h.target = base_ + s.target;
                out_.push_back(h);
                // Otherwise a constant filter (EXCEPTION_EXECUTE_HANDLER).
                if (executable(s.handler)) {
                    h.kind = HandlerKind::Filter;
                    h.target = base_ + s.handler;
                    out_.push_back(h);
                }
            } else {
                h.kind = HandlerKind::Finally;
                h.target = base_ + s.handler;
                out_.push_back(h);
            }
        }
        return true;
    }

    // __CxxFrameHandler3 FuncInfo (x64: every field 4 bytes, maps by RVA).
    bool fh3(const image::UnwindHandler &entry) {
        auto rva = image_.read_value<std::uint32_t>(entry.data);
        if (!rva) return false;
        // Funclets name their parent's FuncInfo: interpret it once, for the
        // parent (the first entry in address order).
        if (seen_.contains(*rva)) return true;
        Cursor c(image_, base_ + *rva);
        std::uint32_t magic = c.u32() & kFH3MagicMask;
        if (magic < kFH3MagicFirst || magic > kFH3MagicLast) return false;
        std::int32_t max_state = c.i32();
        std::uint32_t unwind_map = c.u32();
        std::uint32_t try_count = c.u32();
        std::uint32_t try_map = c.u32();
        std::uint32_t ip_count = c.u32();
        std::uint32_t ip_map = c.u32();
        if (!c.ok() || max_state < 0 || std::uint32_t(max_state) > kMaxStates || try_count > kMaxStates ||
            ip_count > kMaxIpEntries)
            return false;
        // Only a valid FuncInfo is remembered: unnamed SEH scope tables are
        // tried as FH3 first, and their first dword (the scope count) must
        // not make later tables with the same count look already parsed.
        seen_.insert(*rva);

        for (std::int32_t s = 0; s < max_state && unwind_map != 0; ++s) {
            auto action = image_.read_value<std::int32_t>(base_ + unwind_map + kFH3UnwindEntrySize * s + kFH3UnwindActionOffset);
            if (action && *action != 0 && executable(static_cast<std::uint32_t>(*action)))
                push(entry, HandlerScheme::CxxFH3, HandlerKind::Cleanup,
                     base_ + static_cast<std::uint32_t>(*action), {});
        }

        std::vector<std::pair<std::uint64_t, std::int32_t>> states;
        Cursor ip(image_, base_ + ip_map);
        for (std::uint32_t i = 0; i < ip_count && ip_map != 0; ++i) {
            std::uint32_t at = ip.u32();
            std::int32_t state = ip.i32();
            if (!ip.ok()) break;
            states.emplace_back(base_ + at, state);
        }

        for (std::uint32_t t = 0; t < try_count; ++t) {
            Cursor tc(image_, base_ + try_map + kFH3TryBlockSize * t);
            std::int32_t low = tc.i32(), high = tc.i32();
            tc.i32(); // catchHigh
            std::uint32_t catches = tc.u32();
            std::uint32_t handlers = tc.u32();
            if (!tc.ok() || catches > kMaxScopes) continue;
            auto range = try_range(entry, states, low, high);
            for (std::uint32_t k = 0; k < catches; ++k) {
                auto handler = image_.read_value<std::uint32_t>(base_ + handlers + kFH3HandlerTypeSize * k + kFH3HandlerOffset);
                if (handler && executable(*handler))
                    push(entry, HandlerScheme::CxxFH3, HandlerKind::Catch, base_ + *handler, range);
            }
        }
        return true;
    }

    // __CxxFrameHandler4 FuncInfo4: a header byte, then compressed fields.
    bool fh4(const image::UnwindHandler &entry) {
        auto rva = image_.read_value<std::uint32_t>(entry.data);
        if (!rva) return false;
        Cursor c(image_, base_ + *rva);
        std::uint8_t header = c.u8();
        bool separated = header & kFH4IsSeparated;
        if (header & kFH4HasBBT) c.fh4_unsigned(); // BBT flags
        std::int32_t unwind_map = (header & kFH4HasUnwindMap) ? c.i32() : 0;
        std::int32_t try_map = (header & kFH4HasTryMap) ? c.i32() : 0;
        std::int32_t ip_map = c.i32();
        if (!c.ok() || (header & kFH4UnknownFlag)) return false;

        if (unwind_map != 0) {
            Cursor u(image_, base_ + static_cast<std::uint32_t>(unwind_map));
            std::uint32_t count = u.fh4_unsigned();
            for (std::uint32_t i = 0; i < count && i < kMaxStates && u.ok(); ++i) {
                std::uint32_t type = u.fh4_unsigned() & kFH4UnwindTypeMask;
                if (type == kFH4UnwindNoOp) continue;
                std::int32_t action = u.i32();
                if (type != kFH4UnwindNoObject) u.fh4_unsigned(); // object offset
                if (u.ok() && action != 0 && executable(static_cast<std::uint32_t>(action)))
                    push(entry, HandlerScheme::CxxFH4, HandlerKind::Cleanup,
                         base_ + static_cast<std::uint32_t>(action), {});
            }
        }

        // IP-to-state: cumulative IP offsets from the function start, states
        // stored plus one. Separated functions (per-segment maps) skipped.
        std::vector<std::pair<std::uint64_t, std::int32_t>> states;
        if (!separated && ip_map != 0) {
            Cursor ip(image_, base_ + static_cast<std::uint32_t>(ip_map));
            std::uint32_t count = ip.fh4_unsigned();
            std::uint64_t at = entry.begin;
            for (std::uint32_t i = 0; i < count && i < kMaxIpEntries && ip.ok(); ++i) {
                at += ip.fh4_unsigned();
                std::int32_t state = static_cast<std::int32_t>(ip.fh4_unsigned()) - 1;
                states.emplace_back(at, state);
            }
        }

        if (try_map != 0) {
            Cursor t(image_, base_ + static_cast<std::uint32_t>(try_map));
            std::uint32_t count = t.fh4_unsigned();
            for (std::uint32_t i = 0; i < count && i < kMaxStates && t.ok(); ++i) {
                auto low = static_cast<std::int32_t>(t.fh4_unsigned());
                auto high = static_cast<std::int32_t>(t.fh4_unsigned());
                t.fh4_unsigned(); // catchHigh
                std::int32_t handlers = t.i32();
                if (!t.ok()) break;
                auto range = try_range(entry, states, low, high);
                Cursor h(image_, base_ + static_cast<std::uint32_t>(handlers));
                std::uint32_t catches = h.fh4_unsigned();
                for (std::uint32_t k = 0; k < catches && k < kMaxScopes && h.ok(); ++k) {
                    std::uint8_t flags = h.u8();
                    if (flags & kFH4HandlerHasAdjectives) h.fh4_unsigned();
                    if (flags & kFH4HandlerHasType) h.i32(); // type descriptor RVA
                    if (flags & kFH4HandlerHasCatchObject) h.fh4_unsigned();
                    std::int32_t funclet = h.i32();
                    if (!h.ok()) break;
                    if (executable(static_cast<std::uint32_t>(funclet)))
                        push(entry, HandlerScheme::CxxFH4, HandlerKind::Catch,
                             base_ + static_cast<std::uint32_t>(funclet), range);
                    // Continuations: RVAs, or offsets from the function start.
                    for (unsigned n = 0; n < ((flags >> kFH4HandlerContinuationShift) & 3u); ++n) {
                        std::uint64_t target = (flags & kFH4HandlerContinuationIsRva)
                                                   ? base_ + static_cast<std::uint32_t>(h.i32())
                                                   : entry.begin + h.fh4_unsigned();
                        if (h.ok() && image_.is_executable(target))
                            push(entry, HandlerScheme::CxxFH4, HandlerKind::Continuation, target, range);
                    }
                }
            }
        }
        return true;
    }

    // Itanium LSDA: header, then the call-site table of
    // {start, length, landing pad, action} relative to the function start.
    bool lsda(const image::UnwindHandler &entry) {
        Cursor c(image_, entry.data);
        std::uint8_t lp_encoding = c.u8();
        std::uint64_t lp_start = entry.begin;
        if (lp_encoding != kEhOmit) lp_start = c.encoded(lp_encoding);
        std::uint8_t ttype_encoding = c.u8();
        if (ttype_encoding != kEhOmit) c.uleb(); // type table offset
        std::uint8_t cs_encoding = c.u8();
        std::uint64_t cs_end = c.uleb();
        cs_end += c.at();
        if (!c.ok()) return false;
        while (c.at() < cs_end && c.ok()) {
            std::uint64_t start = c.encoded(cs_encoding);
            std::uint64_t length = c.encoded(cs_encoding);
            std::uint64_t pad = c.encoded(cs_encoding);
            c.uleb(); // action
            if (!c.ok() || pad == 0) continue;
            std::uint64_t target = lp_start + pad;
            if (image_.is_executable(target))
                push(entry, HandlerScheme::Lsda, HandlerKind::LandingPad, target,
                     {entry.begin + start, entry.begin + start + length});
        }
        return c.ok();
    }

private:
    bool executable(std::uint32_t rva) const { return rva != 0 && image_.is_executable(base_ + rva); }

    ExceptionHandler make(const image::UnwindHandler &entry, HandlerScheme scheme) const {
        ExceptionHandler h;
        h.function = entry.begin;
        h.function_end = entry.end;
        h.scheme = scheme;
        return h;
    }

    void push(const image::UnwindHandler &entry, HandlerScheme scheme, HandlerKind kind,
              std::uint64_t target, std::pair<std::uint64_t, std::uint64_t> range) {
        ExceptionHandler h = make(entry, scheme);
        h.kind = kind;
        h.target = target;
        h.try_begin = range.first;
        h.try_end = range.second;
        out_.push_back(h);
    }

    // The hull of the IP ranges whose state lies in [low, high], clipped to
    // the unwind entry.
    static std::pair<std::uint64_t, std::uint64_t>
    try_range(const image::UnwindHandler &entry,
              const std::vector<std::pair<std::uint64_t, std::int32_t>> &states, std::int32_t low,
              std::int32_t high) {
        std::uint64_t begin = ~0ull, end = 0;
        for (std::size_t i = 0; i < states.size(); ++i) {
            if (states[i].second < low || states[i].second > high) continue;
            std::uint64_t from = std::max(states[i].first, entry.begin);
            std::uint64_t to = i + 1 < states.size() ? states[i + 1].first : entry.end;
            to = std::min(to, entry.end);
            if (from >= to) continue;
            begin = std::min(begin, from);
            end = std::max(end, to);
        }
        if (begin >= end) return {0, 0};
        return {begin, end};
    }

    const image::BinaryImage &image_;
    std::uint64_t base_;
    std::vector<ExceptionHandler> &out_;
    std::set<std::uint32_t> seen_; // FH3 FuncInfo RVAs already interpreted
};

} // namespace

std::vector<ExceptionHandler> exception_handlers(const image::BinaryImage &image) {
    std::vector<ExceptionHandler> out;
    Parser parser(image, out);
    for (const image::UnwindHandler &entry : image.unwind_handlers()) {
        if (image.format() != image::Format::PE) {
            parser.lsda(entry);
            continue;
        }
        std::optional<HandlerScheme> scheme = scheme_named(routine_name(image, entry.routine));
        if (!scheme) {
            // Unnamed (static CRT, stripped): recognise the data's shape.
            if (!parser.fh3(entry)) parser.seh(entry, true);
            continue;
        }
        switch (*scheme) {
        case HandlerScheme::Seh: parser.seh(entry, false); break;
        case HandlerScheme::CxxFH3: parser.fh3(entry); break;
        case HandlerScheme::CxxFH4: parser.fh4(entry); break;
        case HandlerScheme::Lsda: break; // never named on PE
        }
    }
    // One record per (function, kind, target, range).
    auto key = [](const ExceptionHandler &h) {
        return std::tuple(h.function, h.target, h.kind, h.try_begin, h.try_end);
    };
    std::ranges::sort(out, {}, key);
    auto dup = std::ranges::unique(out, {}, key);
    out.erase(dup.begin(), dup.end());
    return out;
}

} // namespace taroo::discover
