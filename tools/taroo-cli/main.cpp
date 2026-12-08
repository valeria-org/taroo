// taroo command-line driver: one cmd_<name> function per subcommand, picked
// by main(). usage() lists every command and its flags.
//
// Most commands take a binary: parse_file_args() collects its path, the
// positionals after it and every '-'-prefixed flag, which each command then
// queries with has_flag() / flag_value(). Commands that work on raw bytes
// (disasm, lift, difftest, ...) parse their own arguments. Bytes may be given
// as separate tokens ("48 01 d8") or joined ("4801d8"); addresses are hex;
// counts are decimal.
//
// Command groups, in file order: inspection (version, disasm, info, cfg),
// VM devirtualization (vmeval, vmlift, vmregion), expressions and registers
// (simplify, state, regcheck), lifting (lift, lift-fn, optstats), whole
// programs (discover, cleantest, lift-clean, lift-program, analyze) and the
// differential tests (fndifftest, difftest).
//
// Exit codes: 0 success, 1 an error or a failing test, 2 a usage error (and
// vmeval --explore with some path left unresolved).

#include "taroo/analysis/clean.hpp"
#include "taroo/analysis/export.hpp"
#include "taroo/analysis/facts.hpp"
#include "taroo/analysis/program_module.hpp"
#include "taroo/devirt/eval.hpp"
#include "taroo/devirt/explore.hpp"
#include "taroo/devirt/lift.hpp"
#include "taroo/devirt/region.hpp"
#include "taroo/devirt/summary.hpp"
#include "taroo/discover/program.hpp"
#include "taroo/expr/bitwright.hpp"
#include "taroo/image/loader.hpp"
#include "taroo/lift/module.hpp"
#include "taroo/sem/dump.hpp"
#include "taroo/sem/lifter.hpp"
#include "taroo/sem/registers.hpp"
#include "taroo/lift/state.hpp"
#include "taroo/lift/translator.hpp"
#include "taroo/lift/function.hpp"
#include "taroo/lift/optimize.hpp"
#include "taroo/testing/analysis_difftest.hpp"
#include "taroo/testing/clean_difftest.hpp"
#include "taroo/testing/difftest.hpp"

#include "frontier_hash.hpp"

#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/Config/llvm-config.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/Signals.h>
#include <llvm/Support/JSON.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/ADT/StringExtras.h>
#include <llvm/Support/raw_ostream.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <random>
#include <set>
#include <print>
#include <span>
#include <string_view>
#include <thread>
#include <tuple>
#include <vector>

namespace {

bool write_file(const std::string &path, std::string_view contents);

int usage() {
    std::println(stderr,
                 "usage:\n"
                 "  taroo version\n"
                 "  taroo disasm [--raw] [--addr <hex>] <x86-64|aarch64> <hex bytes...>\n"
                 "  taroo info <file> [--arch <a>] [--seeds|--imports|--exports|--all]\n"
                 "  taroo cfg <file> [<hex address|symbol>] [--arch <a>] [--raw] [--nodes]\n"
                 "  taroo simplify [--width <bits>] [--deobfuscate] <expression>\n"
                 "  taroo state <x86-64|aarch64>\n"
                 "  taroo regcheck <arch> [--random <n>] [--seed <s>] [--file <path>] [--raw]\n"
                 "  taroo lift <arch> <hex bytes...>\n"
                 "  taroo lift-fn <file> [<hex address|symbol>] [--opt] [--abi] [--raw] [--stats]\n"
                 "  taroo optstats <file> [--limit=<n>]\n"
                 "  taroo vmregion <file> <hex address|symbol> [<hex instruction budget>] [--no-calls] [--summary] [--raw]\n"
                 "  taroo vmlift <file> <hex address|symbol> [--set=rsp=<hex>,r9=<hex>] [--no-opt] [--no-deobfuscate] [--stats] [--module] [--close-calls|--inline-helpers] [--fold-carry-loops]\n"
                 "  taroo vmeval <file> <hex address|symbol> [--set=rsp=<hex>,r8=<hex>] [--unknown-memory=<hex>:<bytes>] [--observe-memory=<hex>:<bytes>] [--observe-each-region] [--take-at=<hex>:<0|1>] [--inline-helpers] [--prove-constants] [--semantics-json=<path>] [--frontier-json=<path>]\n"
                 "               [--chain=N] [--take=01] [--fork-reads] [--pick=0,1] [--normalize-state]\n"
                 "               [--summary [--program]] (summarize the walk's handlers, or print them as a program)\n"
                 "               [--constant-proofs-from=<JSON array of SMT-LIB queries>] (with --prove-constants)\n"
                 "               [--constant-proof-rounds=N] [--constant-root-timeout-ms=N] [--arena-nodes=N]\n"
                 "               [--dispatch-at=<hex native address>:<hex target>]\n"
                 "               [--memory-at=<hex native address>:<hex memory address>]\n"
                 "               [--branch-to=<hex native address>:<hex successor>]\n"
                 "               [--resume-file=<hash-bound live control JSON>]\n"
                 "               [--trace-branch-at=<hex native address>]\n"
                 "               [--fold-carry-loops] (optimize IR and summarize pure carry loops)\n"
                 "               [--fold-carry-loops-at=<hex region entry>] (linear walks only)\n"
                 "               [--explore] [--max-paths=N] [--max-evals=N] [--max-cache=N]\n"
                 "               [--tree-json=<path>] [--tree-dot=<path>]\n"
                 "  taroo discover <file> [--stripped] [--list] [--no-jump-tables] [--extent-scan]\n"
                 "  taroo lift-program <file> [-o=<out.ll|out.bc>] [--no-opt] [--faithful] [--markers] [--promote-stack] [--extent-scan]\n"
                 "  taroo lift-clean <file> [-o=<out.ll>] [--no-opt] [--no-deobfuscate] [--extent-scan]\n"
                 "  taroo cleantest <file> [--extent-scan]\n"
                 "  taroo analyze <file> [--json=<path>] [--dot=<path>] [--cfg=<fn>@<path>] [--extent-scan]\n"
                 "  taroo fndifftest <file> [<address|symbol>...] [--opt] [--abi] [--raw] "
                 "[--limit=<n>] [--states=<n>]\n"
                 "  taroo analysis-difftest [--seed=<s>] [--cases=<n>] [--runs=<n>] [--target=<abi>] "
                 "[--opt=<0,1,2>] [--clang=<path>] [--keep=<dir>]\n"
                 "  taroo difftest <arch> [--random <n>] [--seed <s>] [--raw] [--states <n>] "
                 "[<hex bytes>...]");
    return 2;
}

std::optional<std::uint64_t> parse_hex(std::string_view text) {
    if (text.starts_with("0x") || text.starts_with("0X")) text.remove_prefix(2);
    std::uint64_t value = 0;
    auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value, 16);
    if (ec != std::errc{} || end != text.data() + text.size()) return std::nullopt;
    return value;
}

// A whole token in decimal; nullopt for an empty token, trailing characters
// ("1e6", "8x"), a sign, or a value out of range for T.
template <class T>
std::optional<T> parse_decimal(std::string_view text) {
    T value{};
    auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (ec != std::errc{} || end != text.data() + text.size()) return std::nullopt;
    return value;
}

bool append_bytes(std::string_view token, std::vector<std::uint8_t> &out) {
    if (token.size() % 2 != 0) return false;
    for (std::size_t i = 0; i < token.size(); i += 2) {
        auto byte = parse_hex(token.substr(i, 2));
        if (!byte) return false;
        out.push_back(static_cast<std::uint8_t>(*byte));
    }
    return true;
}

int cmd_version() {
    std::println("taroo 0.1.0");
    std::println("  LLVM        {}", LLVM_VERSION_STRING);
    std::println("  archsem ABI header v{}, library v{} ({})", ARCHSEM_ABI_VERSION,
                 archsem_abi_version(), taroo::sem::abi_compatible() ? "compatible" : "MISMATCH");
    std::println("  bitwright   {}", taroo::expr::bitwright_version());

    llvm::LLVMContext context;
    auto module = taroo::lift::create_module(context, "self-check", taroo::Arch::X86_64);
    bool broken = llvm::verifyModule(*module, &llvm::errs());
    std::println("  LLVM module self-check: {}", broken ? "FAILED" : "ok");
    return broken || !taroo::sem::abi_compatible() ? 1 : 0;
}

int cmd_disasm(std::span<char *const> args) {
    bool optimize = true;
    std::uint64_t address = 0x1000;
    std::size_t i = 0;
    for (; i < args.size(); ++i) {
        std::string_view arg = args[i];
        if (arg == "--raw") {
            optimize = false;
        } else if (arg == "--addr" && i + 1 < args.size()) {
            auto value = parse_hex(args[++i]);
            if (!value) return usage();
            address = *value;
        } else {
            break;
        }
    }
    if (args.size() - i < 2) return usage();

    auto arch = taroo::parse_arch(args[i++]);
    if (!arch) return usage();

    std::vector<std::uint8_t> bytes;
    for (; i < args.size(); ++i)
        if (!append_bytes(args[i], bytes)) return usage();

    auto lifter = taroo::sem::Lifter::create(*arch, {.optimize = optimize});
    if (!lifter) {
        std::println(stderr, "error: {}: {}", taroo::to_string(lifter.error().code),
                     lifter.error().message);
        return 1;
    }

    // Lift sequentially until the bytes run out.
    std::span<const std::uint8_t> rest(bytes);
    while (!rest.empty()) {
        auto fragment = lifter->lift_instruction(rest, address);
        if (!fragment) {
            std::println(stderr, "error: {}: {}", taroo::to_string(fragment.error().code),
                         fragment.error().message);
            return 1;
        }
        std::print("{}", taroo::sem::dump(*fragment));
        std::uint32_t length = fragment->length();
        if (length == 0 || length > rest.size()) break;
        rest = rest.subspan(length);
        address += length;
    }
    return 0;
}

// ─── info / cfg ─────────────────────────────────────────────────────────────

struct FileArgs {
    std::string path;
    taroo::image::LoadOptions options;
    std::vector<std::string_view> rest;
    std::vector<std::string_view> flags;
};

std::optional<FileArgs> parse_file_args(std::span<char *const> args) {
    FileArgs out;
    for (std::size_t i = 0; i < args.size(); ++i) {
        std::string_view arg = args[i];
        if (arg == "--arch" && i + 1 < args.size()) {
            auto arch = taroo::parse_arch(args[++i]);
            if (!arch) return std::nullopt;
            out.options.arch = *arch;
        } else if (arg == "--no-eh-frame") {
            out.options.unwind_seeds = false;
        } else if (arg.starts_with("-")) {
            out.flags.push_back(arg);
        } else if (out.path.empty()) {
            out.path = arg;
        } else {
            out.rest.push_back(arg);
        }
    }
    if (out.path.empty()) return std::nullopt;
    return out;
}

bool has_flag(const FileArgs &args, std::string_view flag) {
    return std::ranges::find(args.flags, flag) != args.flags.end();
}

// Register values from every --set=<reg>=<hex>,<reg>=<hex>,... flag, by
// register name. Items without '=' or with a value that is not hex are
// ignored; the first value given for a register wins.
std::map<std::string, std::uint64_t> parse_register_assignments(const FileArgs &args) {
    std::map<std::string, std::uint64_t> by_name;
    for (std::string_view flag : args.flags) {
        if (!flag.starts_with("--set=")) continue;
        std::string_view list = flag.substr(6);
        while (!list.empty()) {
            const std::size_t comma = list.find(',');
            std::string_view item = list.substr(0, comma);
            const std::size_t eq = item.find('=');
            if (eq != std::string_view::npos)
                if (auto value = parse_hex(item.substr(eq + 1)))
                    by_name.emplace(std::string(item.substr(0, eq)), *value);
            if (comma == std::string_view::npos) break;
            list = list.substr(comma + 1);
        }
    }
    return by_name;
}

std::optional<taroo::image::BinaryImage> load_or_report(const FileArgs &args) {
    auto image = taroo::image::load_file(args.path, args.options);
    if (!image) {
        std::println(stderr, "error: {}: {}", taroo::to_string(image.error().code),
                     image.error().message);
        return std::nullopt;
    }
    return std::move(*image);
}

// Program discovery for the whole-program commands (--extent-scan widens
// jump-table extents); prints the error on failure.
std::optional<taroo::discover::Program> discover_or_report(const taroo::image::BinaryImage &image,
                                                           const FileArgs &args) {
    taroo::discover::DiscoveryOptions options;
    options.jump_tables.extent_scan = has_flag(args, "--extent-scan");
    auto program = taroo::discover::discover_program(image, options);
    if (!program) {
        std::println(stderr, "error: {}", program.error().message);
        return std::nullopt;
    }
    return std::move(*program);
}

int cmd_info(std::span<char *const> raw_args) {
    auto args = parse_file_args(raw_args);
    if (!args) return usage();
    auto image = load_or_report(*args);
    if (!image) return 1;
    bool all = has_flag(*args, "--all");

    std::println("{}: {} {}", image->name(), taroo::image::to_string(image->format()),
                 taroo::to_string(image->arch()));
    std::println("  base   0x{:x}", image->image_base());
    if (auto entry = image->entry_point()) std::println("  entry  0x{:x}", *entry);
    std::println("  segments:");
    for (const auto &segment : image->segments())
        std::println("    {:<12} 0x{:012x}-0x{:012x} {} file=0x{:x}", segment.name,
                     segment.address, segment.end(), taroo::image::perm_string(segment.perms),
                     segment.data.size());
    std::println("  symbols {}, imports {}, exports {}, pointer slots {}, seeds {}, unwind handlers {}, "
                 "function chunks {}",
                 image->symbols().size(), image->imports().size(), image->exports().size(),
                 image->pointer_slots().size(), image->seeds().size(), image->unwind_handlers().size(),
                 image->function_chunks().size());
    if (!image->needed_libraries().empty()) {
        auto needed = image->needed_libraries();
        std::size_t shown = all ? needed.size() : std::min<std::size_t>(needed.size(), 8);
        std::print("  needs:");
        for (std::size_t i = 0; i < shown; ++i) std::print(" {}", needed[i]);
        if (shown < needed.size()) std::print(" ... (+{})", needed.size() - shown);
        std::println("");
    }

    if (all || has_flag(*args, "--imports")) {
        std::println("  imports:");
        for (const auto &import : image->imports()) {
            std::string name = import.name.empty() && import.ordinal
                                   ? std::format("#{}", *import.ordinal)
                                   : import.name;
            std::print("    slot 0x{:x}", import.slot);
            if (import.stub) std::print(" stub 0x{:x}", *import.stub);
            std::println("  {}!{}{}", import.module, name, import.delay_loaded ? " (delay)" : "");
        }
    }
    if (all || has_flag(*args, "--exports")) {
        std::println("  exports:");
        for (const auto &exp : image->exports())
            std::println("    0x{:x} {}{}", exp.address, exp.name,
                         exp.forwarder.empty() ? "" : " -> " + exp.forwarder);
    }
    if (all || has_flag(*args, "--seeds")) {
        std::println("  seeds:");
        for (const auto &seed : image->seeds())
            std::println("    0x{:x}{} [{}] {}", seed.address,
                         seed.size ? std::format(" +0x{:x}", *seed.size) : "",
                         taroo::image::seed_sources_string(seed.sources),
                         image->name_for(seed.address).value_or(""));
    } else {
        std::uint32_t counts[32] = {};
        for (const auto &seed : image->seeds())
            for (unsigned bit = 0; bit < 32; ++bit)
                if (seed.sources & (1u << bit)) ++counts[bit];
        std::print("  seed sources:");
        for (unsigned bit = 0; bit < 32; ++bit)
            if (counts[bit])
                std::print(" {}={}", taroo::image::seed_sources_string(1u << bit), counts[bit]);
        std::println("");
    }
    return 0;
}

std::optional<std::uint64_t> resolve_address(const taroo::image::BinaryImage &image,
                                             std::string_view text) {
    if (auto value = parse_hex(text)) return value;
    for (const auto &symbol : image.symbols())
        if (symbol.name == text) return symbol.address;
    if (const auto *exp = image.export_named(text); exp && exp->address) return exp->address;
    return std::nullopt;
}

int cmd_cfg(std::span<char *const> raw_args) {
    auto args = parse_file_args(raw_args);
    if (!args) return usage();
    auto image = load_or_report(*args);
    if (!image) return 1;

    std::optional<std::uint64_t> entry = image->entry_point();
    if (!args->rest.empty()) entry = resolve_address(*image, args->rest.front());
    if (!entry) {
        std::println(stderr, "error: no such address or symbol");
        return 1;
    }

    auto lifter = taroo::sem::Lifter::create(image->arch(), {.optimize = !has_flag(*args, "--raw")});
    if (!lifter) {
        std::println(stderr, "error: {}", lifter.error().message);
        return 1;
    }
    auto function = lifter->discover(*image, *entry);
    if (!function) {
        std::println(stderr, "error: {}: {}", taroo::to_string(function.error().code),
                     function.error().message);
        return 1;
    }

    bool verbose = has_flag(*args, "--nodes");
    std::size_t instructions = 0;
    for (taroo::sem::Block block : function->blocks()) {
        std::println("block {} @ 0x{:x} -> {}", block.id(), block.start_address(),
                     archsem::to_string(block.terminator().kind()));
        for (taroo::sem::FragmentRef fragment : block.fragments()) {
            ++instructions;
            if (verbose)
                std::print("{}", taroo::sem::dump(fragment));
            else
                std::println("  0x{:x}  {}", fragment.address().value_or(0),
                             fragment.disassembly());
        }
    }
    std::println("{} blocks, {} instructions, complete: {}", function->blocks().size(),
                 instructions, function->complete() ? "yes" : "no");
    return 0;
}

// ─── vmeval / vmlift / vmregion ─────────────────────────────────────────────

// The native address a lifted block stands for: from its "i_<hex>" name, else
// from the first taroo.pc metadata in it.
std::optional<std::uint64_t> native_block_address(const llvm::BasicBlock &block) {
    const auto name=block.getName();
    if (name.starts_with("i_")) {
        const auto suffix=name.drop_front(2);
        const auto hex=suffix.take_while([](char ch) {
            return (ch>='0' && ch<='9') || (ch>='a' && ch<='f') || (ch>='A' && ch<='F');
        });
        if (!hex.empty()) if (auto address=parse_hex(hex.str())) return address;
    }
    for (const auto &instruction:block)
        if (const auto *pc=instruction.getMetadata("taroo.pc");pc && pc->getNumOperands()==1)
            if (const auto *value=llvm::mdconst::dyn_extract<llvm::ConstantInt>(pc->getOperand(0)))
                return value->getZExtValue();
    return std::nullopt;
}

// The native successors (taken, not taken) of the one conditional branch at
// native `address` in `function`; nullopt when there is none, or more than
// one (a cloned location is ambiguous).
std::optional<std::array<std::optional<std::uint64_t>,2>> native_branch_targets(
        const llvm::Function &function,std::uint64_t address) {
    std::optional<std::array<std::optional<std::uint64_t>,2>> result;
    for (const auto &block:function) {
        const auto *branch=llvm::dyn_cast<llvm::BranchInst>(block.getTerminator());
        if (!branch || !branch->isConditional()) continue;
        const auto *pc=branch->getMetadata("taroo.pc");
        const auto *value=pc && pc->getNumOperands()==1 ?
            llvm::mdconst::dyn_extract<llvm::ConstantInt>(pc->getOperand(0)) : nullptr;
        if (!value || value->getZExtValue()!=address) continue;
        if (result) return std::nullopt; // Cloned ambiguous native location.
        result=std::array{native_block_address(*branch->getSuccessor(0)),
                          native_block_address(*branch->getSuccessor(1))};
    }
    return result;
}

enum class ResumeKind { Branch, NativeBranch, Memory, Dispatch, Stop };
// Completed-region index, region entry, native PC, conditional visit.
using BranchVisitKey=std::tuple<std::uint64_t,std::uint64_t,std::uint64_t,std::uint64_t>;
struct ResumeChoice {
    ResumeKind kind;
    std::uint64_t instruction = 0, value = 0, visit = 0;
};

// The vmeval resume protocol: polls `path` until it holds a valid request
// for this frontier (schema taroo.vmeval.resume.v1, the frontier's SHA-256 and
// `generation`) that does not conflict with the choices already made, and
// returns it. Invalid or stale requests are reported on stderr and ignored.
ResumeChoice wait_for_resume(const std::string &path, std::string_view frontier_hash,
                             std::uint64_t generation, const taroo::devirt::EvalOptions &base,
                             const std::map<std::uint64_t,std::uint64_t> &native_choices,
                             const std::map<BranchVisitKey,std::uint64_t> &native_visits,
                             const std::map<BranchVisitKey,bool> &boolean_visits,
                             std::uint64_t step,std::uint64_t region,
                             const taroo::devirt::EvalResult &frontier) {
    std::string previous;
    for (;;) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        auto buffer=llvm::MemoryBuffer::getFile(path);
        if (!buffer) continue;
        const auto contents=(*buffer)->getBuffer().str();
        if (contents==previous) continue;
        previous=contents;
        auto document=llvm::json::parse(contents);
        if (!document) {
            llvm::consumeError(document.takeError());
            std::println(stderr,"resume request ignored: incomplete or invalid JSON");
            continue;
        }
        const auto *object=document->getAsObject();
        const auto schema=object ? object->getString("schema") : std::nullopt;
        const auto hash=object ? object->getString("frontier_sha256") : std::nullopt;
        const auto requested_generation=object ? object->getInteger("generation") : std::nullopt;
        if (!object || !schema || *schema!="taroo.vmeval.resume.v1" || !hash ||
            hash->str()!=frontier_hash || !requested_generation ||
            *requested_generation<0 || static_cast<std::uint64_t>(*requested_generation)!=generation) {
            std::println(stderr,"resume request ignored: schema, frontier hash or generation mismatch");
            continue;
        }
        if (auto action=object->getString("action"); action && *action=="stop")
            return {ResumeKind::Stop};
        const auto kind=object->getString("kind"), instruction=object->getString("instruction");
        const auto pc=instruction ? parse_hex(instruction->str()) : std::nullopt;
        if (!kind || !pc) {
            std::println(stderr,"resume request ignored: kind and hexadecimal instruction are required");
            continue;
        }
        if (*kind=="branch") {
            const auto requested_visit=object->getInteger("visit");
            if (!frontier.branch_address || *frontier.branch_address!=*pc || !frontier.branch_visit ||
                (object->get("visit") && (!requested_visit || *requested_visit<=0 ||
                    static_cast<std::uint64_t>(*requested_visit)!=*frontier.branch_visit))) {
                std::println(stderr,"resume request ignored: branch instruction or dynamic visit does not match the frontier");
                continue;
            }
            const BranchVisitKey key{step,region,*pc,*frontier.branch_visit};
            if (const auto destination=object->getString("successor")) {
                const auto target=parse_hex(destination->str());
                if (!target || (base.branch_choices_at.contains(*pc) && !native_choices.contains(*pc)) ||
                    (native_choices.contains(*pc) && native_choices.at(*pc)!=*target) ||
                    boolean_visits.contains(key) || (native_visits.contains(key) && native_visits.at(key)!=*target)) {
                    std::println(stderr,"resume request ignored: invalid or conflicting native successor");
                    continue;
                }
                return {ResumeKind::NativeBranch,*pc,*target,*frontier.branch_visit};
            }
            const auto take=object->getBoolean("take");
            if (!take || native_choices.contains(*pc) || native_visits.contains(key) ||
                (boolean_visits.contains(key) && boolean_visits.at(key)!=*take) ||
                (base.branch_choices_at.contains(*pc) && base.branch_choices_at.at(*pc)!=*take)) {
                std::println(stderr,"resume request ignored: invalid or conflicting branch choice");
                continue;
            }
            return {ResumeKind::Branch,*pc,static_cast<std::uint64_t>(*take),*frontier.branch_visit};
        }
        const auto target_text=object->getString("target");
        const auto target=target_text ? parse_hex(target_text->str()) : std::nullopt;
        if ((*kind!="memory" && *kind!="dispatch") || !target) {
            std::println(stderr,"resume request ignored: memory/dispatch requires a hexadecimal target");
            continue;
        }
        const auto &choices=*kind=="memory" ? base.memory_choices_at : base.dispatch_choices_at;
        if (*kind=="dispatch" && (!frontier.dispatch_address || *frontier.dispatch_address!=*pc ||
                                    !frontier.unresolved_target.exact())) {
            std::println(stderr,"resume request ignored: dispatch instruction does not match the frontier");
            continue;
        }
        if (choices.contains(*pc) && choices.at(*pc)!=*target) {
            std::println(stderr,"resume request ignored: conflicting target choice");
            continue;
        }
        return {*kind=="memory" ? ResumeKind::Memory : ResumeKind::Dispatch,*pc,*target};
    }
}

// Evaluates VM handler regions from a concrete VM state, one after another:
// the bookkeeping comes out as numbers (including the next handler), the
// guest's data stays unknown, and a branch the evaluator cannot decide is the
// guest's own conditional. --explore forks at those branches instead.
int cmd_vmeval(std::span<char *const> raw_args) {
    auto args = parse_file_args(raw_args);
    if (!args) return usage();
    auto image = load_or_report(*args);
    if (!image) return 1;
    if (args->rest.empty()) {
        std::println(stderr, "error: an entry address or symbol is required");
        return 1;
    }
    auto entry = resolve_address(*image, args->rest.front());
    if (!entry) {
        std::println(stderr, "error: no such address or symbol");
        return 1;
    }
    const std::map<std::string, std::uint64_t> by_name = parse_register_assignments(*args);

    auto lifter = taroo::sem::Lifter::create(image->arch());
    if (!lifter) {
        std::println(stderr, "error: {}", lifter.error().message);
        return 1;
    }
    llvm::LLVMContext context;
    taroo::lift::StateLayout layout(context, taroo::arch::RegisterFile::get(image->arch()));
    // Keep raw IR by default. The explicit carry-loop option first promotes
    // the inlined working State and optimizes IR so pure recurrences become
    // visible; guest memory remains in callbacks resolved by the evaluator.
    taroo::devirt::RegionLiftOptions lift_options;
    lift_options.fold_carry_loops = has_flag(*args, "--fold-carry-loops");
    lift_options.optimize = lift_options.fold_carry_loops;
    lift_options.fold_image_reads = false;
    lift_options.stack_memory = false;
    const bool inline_helpers = has_flag(*args, "--inline-helpers");
    lift_options.inline_small_calls = inline_helpers;
    lift_options.preserve_static_frontiers = inline_helpers;
    const bool explore = has_flag(*args, "--explore");
    std::set<std::uint64_t> carry_loop_entries;
    for (std::string_view flag : args->flags) {
        if (!flag.starts_with("--fold-carry-loops-at=")) continue;
        auto address = parse_hex(flag.substr(22));
        if (!address || explore) {
            std::println(stderr, "error: --fold-carry-loops-at requires a hex region entry and a linear walk");
            return 1;
        }
        carry_loop_entries.insert(*address);
    }
    if (explore && std::ranges::any_of(args->flags,[](std::string_view flag) {
            return flag.starts_with("--branch-to=");
        })) {
        std::println(stderr,"error: --branch-to requires a linear walk");
        return 1;
    }
    std::optional<std::string> semantics_json, frontier_json, resume_file;
    for (std::string_view flag : args->flags) {
        if (flag.starts_with("--semantics-json=")) semantics_json = flag.substr(17);
        if (flag.starts_with("--frontier-json=")) frontier_json = flag.substr(16);
        if (flag.starts_with("--resume-file=")) resume_file = flag.substr(14);
    }
    if (semantics_json && (semantics_json->empty() || explore)) {
        std::println(stderr, "error: --semantics-json requires a nonempty path and a linear walk");
        return 1;
    }
    if (frontier_json && (frontier_json->empty() || explore ||
                          (semantics_json && *frontier_json == *semantics_json))) {
        std::println(stderr, "error: --frontier-json requires a nonempty path, a linear walk, and a path distinct from --semantics-json");
        return 1;
    }
    const bool observe_each_region = has_flag(*args, "--observe-each-region");
    if (resume_file && (resume_file->empty() || !frontier_json || semantics_json || explore ||
                       has_flag(*args,"--summary") || *resume_file==*frontier_json)) {
        std::println(stderr,"error: --resume-file requires frontier-only linear evaluation and a distinct nonempty control path");
        return 1;
    }
    if (observe_each_region && !semantics_json) {
        std::println(stderr, "error: --observe-each-region requires --semantics-json");
        return 1;
    }
    if (explore && inline_helpers) {
        std::println(stderr, "error: --inline-helpers currently supports linear vmeval walks only");
        return 1;
    }
    std::optional<std::string> tree_json, tree_dot;
    for (std::string_view flag : args->flags) {
        if (flag.starts_with("--tree-json=")) tree_json = flag.substr(12);
        if (flag.starts_with("--tree-dot=")) tree_dot = flag.substr(11);
    }
    if ((tree_json || tree_dot) && (!explore || tree_json == "" || tree_dot == "")) {
        std::println(stderr, "error: tree export requires --explore and a nonempty output path");
        return 1;
    }
    std::uint64_t chain = explore ? 4096 : 1; // handlers per path, in decimal
    for (std::string_view flag : args->flags) {
        if (!flag.starts_with("--chain=")) continue;
        std::string_view text = flag.substr(8);
        std::uint64_t value = 0;
        auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
        if (error != std::errc{} || end != text.data() + text.size() || value == 0) {
            std::println(stderr, "error: --chain requires a positive decimal integer");
            return 1;
        }
        chain = value;
    }

    taroo::devirt::EvalOptions options;
    options.capture_semantics = semantics_json.has_value() || frontier_json.has_value();
    options.capture_memory_effects = options.capture_semantics;
    for (std::string_view flag:args->flags) {
        constexpr std::string_view prefix="--trace-branch-at=";
        if (!flag.starts_with(prefix)) continue;
        const auto pc=parse_hex(flag.substr(prefix.size()));
        if (!pc || !options.capture_semantics || explore) {
            std::println(stderr,"error: --trace-branch-at requires a hex address and a linear JSON export");
            return 1;
        }
        options.trace_branch_addresses.insert(*pc);
    }
    options.trace_dispatch_dependencies = options.capture_semantics;
    std::vector<taroo::devirt::ConstantProof> constant_proofs;
    options.prove_constants = has_flag(*args, "--prove-constants");
    if (options.prove_constants && !taroo::devirt::constant_proving_available()) {
        std::println(stderr,"error: --prove-constants requires a build with TAROO_WITH_Z3=ON");
        return 1;
    }
    taroo::devirt::ConstantProofCache proof_cache;
    bool use_proof_cache = false;
    std::size_t rejected_cache_queries = 0;
    for (std::string_view flag : args->flags) {
        constexpr std::string_view prefix="--constant-proofs-from=";
        if (!flag.starts_with(prefix)) continue;
        if (!options.prove_constants) {
            std::println(stderr,"error: --constant-proofs-from requires --prove-constants");
            return 1;
        }
        auto buffer=llvm::MemoryBuffer::getFile(std::string(flag.substr(prefix.size())));
        if (!buffer) {
            std::println(stderr,"error: cannot read constant proof cache: {}",buffer.getError().message());
            return 1;
        }
        auto document=llvm::json::parse((*buffer)->getBuffer());
        if (!document) {
            std::println(stderr,"error: invalid constant proof cache JSON: {}",llvm::toString(document.takeError()));
            return 1;
        }
        const auto *queries=document->getAsArray();
        if (!queries) {
            std::println(stderr,"error: constant proof cache must be an array of SMT-LIB strings");
            return 1;
        }
        use_proof_cache=true;
        for (std::size_t index=0;index<queries->size();++index) {
            auto text=(*queries)[index].getAsString();
            if (!text) {
                std::println(stderr,"error: constant proof cache entry {} is not a string",index);
                return 1;
            }
            if (!proof_cache.validate(std::string_view(text->data(),text->size()))) ++rejected_cache_queries;
            if (index%1000==0) std::println(stderr,"constant proof cache: {} checked, {} verified",index+1,proof_cache.size());
        }
    }
    if (use_proof_cache) {
        options.constant_proof_cache=&proof_cache;
        std::println(stderr,"constant proof cache: {} verified, {} rejected",proof_cache.size(),rejected_cache_queries);
    }
    options.normalize_expressions = inline_helpers || options.prove_constants;
    options.normalize_state_at_boundaries = has_flag(*args, "--normalize-state");
    unsigned arena_nodes = 1u<<20;
    for (std::string_view flag : args->flags) {
        const bool rounds = flag.starts_with("--constant-proof-rounds=");
        const bool timeout = flag.starts_with("--constant-root-timeout-ms=");
        const bool capacity = flag.starts_with("--arena-nodes=");
        if (!rounds && !timeout && !capacity) continue;
        const auto text = flag.substr(flag.find('=') + 1);
        unsigned value = 0;
        const auto [end, error] = std::from_chars(text.data(), text.data()+text.size(), value);
        const unsigned low = capacity ? 1024u : 1u;
        const unsigned high = rounds ? 4u : timeout ? 300000u : 1u<<28;
        if (error != std::errc{} || end != text.data()+text.size() || value<low || value>high) {
            std::println(stderr,"error: {} requires a decimal integer in {}..{}",flag.substr(0,flag.find('=')),low,high);
            return 1;
        }
        if (rounds) options.constant_proof_rounds = value;
        else if (timeout) options.constant_root_timeout_ms = value;
        else { arena_nodes = value; taroo::devirt::set_symbolic_arena_capacity(value); }
    }

    // One byte store for the whole walk: it holds the State and the virtual
    // stack, so what one handler left is what the next one sees.
    taroo::devirt::ByteStore memory(&*image);
    std::vector<std::pair<std::uint64_t, unsigned>> unknown_memory;
    std::vector<std::pair<std::uint64_t, unsigned>> observed_memory;
    for (std::string_view flag : args->flags) {
        const bool unknown = flag.starts_with("--unknown-memory=");
        if (!unknown && !flag.starts_with("--observe-memory=")) continue;
        const auto text = flag.substr(17);
        const auto colon = text.find(':');
        const auto address = parse_hex(text.substr(0, colon));
        const auto count_text = colon == std::string_view::npos ? text.substr(text.size()) : text.substr(colon + 1);
        unsigned count = 0;
        const auto [end, error] = std::from_chars(count_text.data(), count_text.data() + count_text.size(), count);
        if (!address || error != std::errc{} || end != count_text.data() + count_text.size() ||
            count == 0 || count > (unknown ? 4096u : 64u) || *address > UINT64_MAX - (count - 1)) {
            std::println(stderr, "error: {} requires a hex address and 1..{} decimal bytes",
                unknown ? "--unknown-memory" : "--observe-memory", unknown ? 4096 : 64);
            return 1;
        }
        if (unknown) {
            memory.forget(*address, count, "explicit symbolic memory input");
            unknown_memory.emplace_back(*address, count);
        } else observed_memory.emplace_back(*address, count);
    }
    options.constant_proofs = &constant_proofs;
    options.registers = taroo::devirt::concrete_registers(layout, by_name);
    options.fork_indexed_reads = has_flag(*args, "--fork-reads");
    for (std::string_view flag : args->flags) {
        if (!flag.starts_with("--pick=")) continue;
        options.fork_indexed_reads = true;
        std::string_view list = flag.substr(7);
        do {
            const auto comma = list.find(',');
            const auto item = list.substr(0, comma);
            unsigned choice = 0;
            auto [end, error] = std::from_chars(item.data(), item.data() + item.size(), choice);
            if (error != std::errc{} || end != item.data() + item.size()) {
                std::println(stderr, "error: --pick requires comma-separated nonnegative indices");
                return 1;
            }
            options.indexed_choices.push_back(choice);
            if (comma == std::string_view::npos) break;
            list.remove_prefix(comma + 1);
        } while (true);
    }
    // --take=0110: which arm to follow at each branch on the guest's data.
    for (std::string_view flag : args->flags)
        if (flag.starts_with("--take="))
            for (char c : flag.substr(7))
                if (c == '0' || c == '1') options.branch_choices.push_back(c == '1');
    for (std::string_view flag : args->flags) {
        if (!flag.starts_with("--take-at=")) continue;
        const auto item = flag.substr(10);
        const auto colon = item.find(':');
        auto address = parse_hex(item.substr(0, colon));
        if (explore || !address || colon == std::string_view::npos ||
            (item.substr(colon + 1) != "0" && item.substr(colon + 1) != "1")) {
            std::println(stderr, "error: --take-at requires <hex native address>:<0|1> and a linear walk");
            return 1;
        }
        const bool take = item.substr(colon + 1) == "1";
        auto [found, inserted] = options.branch_choices_at.emplace(*address, take);
        if (!inserted && found->second != take) {
            std::println(stderr, "error: conflicting --take-at choices for {:#x}", *address);
            return 1;
        }
    }
    for (std::string_view flag : args->flags) {
        const bool memory_choice = flag.starts_with("--memory-at=");
        if (!memory_choice && !flag.starts_with("--dispatch-at=")) continue;
        const auto option_name = memory_choice ? "--memory-at" : "--dispatch-at";
        const auto item=flag.substr(memory_choice ? 12 : 14);
        const auto colon=item.find(':');
        auto pc=parse_hex(item.substr(0,colon));
        auto target=colon==std::string_view::npos ? std::nullopt : parse_hex(item.substr(colon+1));
        if (explore || !pc || !target) {
            std::println(stderr,"error: {} requires <hex native address>:<hex target> and a linear walk", option_name);
            return 1;
        }
        auto &choices = memory_choice ? options.memory_choices_at : options.dispatch_choices_at;
        auto [found,inserted]=choices.emplace(*pc,*target);
        if (!inserted && found->second!=*target) {
            std::println(stderr,"error: conflicting {} choices for {:#x}",option_name,*pc);
            return 1;
        }
    }
    if (explore) {
        if (!taroo::devirt::symbolic_evaluation_available()) {
            std::println(stderr, "error: --explore requires the bitwright expression backend");
            return 1;
        }
        if (has_flag(*args, "--summary") || has_flag(*args, "--program")) {
            std::println(stderr, "error: --explore cannot be combined with --summary or --program");
            return 1;
        }
        taroo::devirt::ExploreOptions walk;
        walk.eval = options;
        walk.eval.fork_indexed_reads = true;
        walk.max_handlers_per_path = chain;
        for (std::string_view flag : args->flags) {
            const auto equal = flag.find('=');
            const auto name = flag.substr(0, equal);
            if (name != "--max-paths" && name != "--max-evals" && name != "--max-cache") continue;
            const auto text = flag.substr(equal == std::string_view::npos ? flag.size() : equal + 1);
            std::uint64_t value = 0;
            auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
            if (error != std::errc{} || end != text.data() + text.size() || !value) {
                std::println(stderr, "error: {} requires a positive decimal integer", name);
                return 1;
            }
            if (name == "--max-paths") walk.max_paths = value;
            else if (name == "--max-cache") walk.max_cached_handlers = value;
            else walk.max_evaluations = value;
        }
        std::size_t number = 0;
        walk.on_path = [&](const taroo::devirt::ExploredPath &path) {
            std::string take, pick;
            for (bool choice : path.branch_choices) take += choice ? '1' : '0';
            for (unsigned choice : path.indexed_choices) {
                if (!pick.empty()) pick += ',';
                pick += std::to_string(choice);
            }
            std::println("path {}: {} handlers -> {} at {:#x}  --take={} --pick={}",
                ++number, path.handlers, taroo::devirt::to_string(path.result.stop),
                path.address, take, pick);
            if (!path.result.detail.empty()) std::println("    {}", path.result.detail);
            for (auto candidate : path.result.read_choices)
                std::println("    unresolved candidate: {:#x}", candidate);
            std::fflush(stdout);
        };
        auto walked = taroo::devirt::explore_paths(*lifter, *image, *entry, std::move(memory), walk);
        if (!walked) {
            std::println(stderr, "error: {}", walked.error().message);
            return 1;
        }
        const auto returned = std::ranges::count_if(walked->paths, [](const auto &path) {
            return path.result.stop == taroo::devirt::EvalStop::Returned;
        });
        if (tree_json && !write_file(*tree_json, taroo::devirt::exploration_json(*walked))) return 1;
        if (tree_dot && !write_file(*tree_dot, taroo::devirt::exploration_dot(*walked))) return 1;
        std::println("{} paths, {} returned, {} unresolved; {} forks, {} evaluations, {} cached handlers{}",
            walked->paths.size(), returned, walked->paths.size() - returned, walked->forks,
            walked->evaluations, walked->cached_handlers, walked->truncated ? "; budget exhausted" : "");
        std::println("Candidate path feasibility is not proved; handler addresses do not merge states.");
        return returned == static_cast<std::ptrdiff_t>(walked->paths.size()) ? 0 : 2;
    }
    std::uint64_t at = *entry;
    const bool summarize = has_flag(*args, "--summary");
    // Summarizing needs the whole walk before it can say which memory the VM
    // carries, so the steps are kept and read at the end.
    std::vector<taroo::devirt::WalkStep> steps;
    // These choices name a native destination, independent of LLVM's choice
    // of predicate polarity or successor numbering in a separately lifted IR.
    std::map<std::uint64_t,std::uint64_t> native_branch_choices;
    std::map<BranchVisitKey,std::uint64_t> resumed_native_visits;
    std::map<BranchVisitKey,bool> resumed_boolean_visits;
    for (std::string_view flag:args->flags) {
        constexpr std::string_view prefix="--branch-to=";
        if (!flag.starts_with(prefix)) continue;
        const auto spec=flag.substr(prefix.size());
        const auto colon=spec.find(':');
        const auto pc=parse_hex(spec.substr(0,colon));
        const auto target=colon==std::string_view::npos ? std::nullopt : parse_hex(spec.substr(colon+1));
        if (!pc || !target || options.branch_choices_at.contains(*pc) ||
            (native_branch_choices.contains(*pc) && native_branch_choices.at(*pc)!=*target)) {
            std::println(stderr,"error: --branch-to requires distinct hex instruction:successor choices");
            return 1;
        }
        native_branch_choices.emplace(*pc,*target);
    }
    std::map<std::uint32_t, std::uint64_t> before = options.registers;
    std::optional<taroo::devirt::EvalResult> result;
    std::map<std::uint64_t, std::uint64_t> seen; // handler -> times walked
    const auto supplied_branch_choices = options.branch_choices;
    const auto supplied_indexed_choices = options.indexed_choices;
    std::vector<taroo::devirt::SemanticExpression> walk_guards;
    llvm::json::Array walk_records;
    llvm::json::Array walk_accesses;
    llvm::json::Array walk_gaps;
    bool walk_trace_complete = true;
    struct RegionSnapshot {
        taroo::devirt::ByteStore memory;
        std::map<std::uint32_t, taroo::devirt::SemanticExpression> registers;
        std::size_t guard_count;
        std::size_t memory_access_count;
        std::size_t semantic_gap_count;
    };
    std::vector<RegionSnapshot> region_snapshots;
    std::string frontier_digest;
    std::uint64_t resume_generation=0;
    std::optional<std::array<std::optional<std::uint64_t>,2>> frontier_branch_targets;
    auto publish_frontier=[&]() -> bool {
        if (!frontier_json) return true;
        // Publish a complete terminal or waiting frontier before observation proving.
        // This is deliberately a distinct schema, not a complete ABI snapshot.
        std::string text;
        llvm::raw_string_ostream stream(text);
        llvm::json::OStream json(stream, 2);
        json.object([&] {
            json.attribute("schema", "taroo.vmeval.frontier.v1");
            json.attribute("frontier_only", true);
            json.attribute("observations_exported", false);
            json.attribute("entry", *entry);
            if (resume_file) json.attribute("resume_generation", resume_generation);
            if (!resumed_native_visits.empty() || !resumed_boolean_visits.empty()) json.attributeArray("resumed_branch_visits",[&] {
                for (const auto &[key,target]:resumed_native_visits) {
                    const auto [index,region,pc,visit]=key;
                    json.value(llvm::json::Object{{"walk_index",index},{"region",region},{"instruction",pc},{"visit",visit},{"successor",target}});
                }
                for (const auto &[key,take]:resumed_boolean_visits) {
                    const auto [index,region,pc,visit]=key;
                    json.value(llvm::json::Object{{"walk_index",index},{"region",region},{"instruction",pc},{"visit",visit},{"take",take}});
                }
            });
            json.attributeArray("walk", [&] {
                for (const auto &record : walk_records) json.value(record);
            });
            json.attributeArray("memory_accesses", [&] {
                for (const auto &access : walk_accesses) json.value(access);
            });
            json.attribute("memory_access_values_omitted", true);
            json.attribute("memory_trace_complete", walk_trace_complete);
            json.attributeArray("semantic_gaps", [&] {
                for (const auto &gap : walk_gaps) json.value(gap);
            });
            json.attribute("stop", std::string(taroo::devirt::to_string(result->stop)));
            json.attribute("detail", result->detail);
            if (result->branch_address) json.attribute("branch_address", *result->branch_address);
            if (result->dispatch_address) json.attribute("dispatch_address", *result->dispatch_address);
            if (result->branch_visit) json.attribute("branch_visit", *result->branch_visit);
            if (frontier_branch_targets) json.attributeArray("branch_successors",[&] {
                for (auto target:*frontier_branch_targets)
                    if (target) json.value(*target); else json.value(nullptr);
            });
            if (result->next) json.attribute("next", *result->next);
            json.attributeObject("initial_registers", [&] {
                for (const auto &[name,value] : by_name) json.attribute(name,std::format("{:#x}",value));
            });
            json.attributeArray("unknown_memory_inputs", [&] {
                for (const auto &[address,bytes] : unknown_memory)
                    json.value(llvm::json::Object{{"address",std::format("{:#x}",address)},{"bytes",bytes}});
            });
            json.attribute("candidate_path_only", true);
            json.attributeArray("guards", [&] {
                for (const auto &guard : walk_guards) guard.write_json(json);
            });
            json.attributeBegin("fork_expression");
            result->fork_expression.write_json(json);
            json.attributeEnd();
            json.attributeBegin("unresolved_address");
            result->unresolved_address.write_json(json);
            json.attributeEnd();
            json.attributeBegin("unresolved_target");
            result->unresolved_target.write_json(json);
            json.attributeEnd();
            json.attributeObject("registers", [&] {
                for (const auto &[reg,expression] : result->register_expressions) {
                    json.attributeBegin(layout.registers().registers()[reg].name);
                    expression.write_json(json);
                    json.attributeEnd();
                }
            });
            json.attributeArray("constant_proofs", [&] {
                for (const auto &proof : constant_proofs)
                    json.value(llvm::json::Object{{"node",proof.node},{"width",proof.width},
                        {"value",proof.value},{"counterexample_query",proof.query},{"result","unsat"}});
            });
        });
        if (!write_file(*frontier_json, text)) return false;
        std::println("wrote terminal frontier to {}", *frontier_json);
        std::fflush(stdout);
        const auto digest=taroo::cli::frontier_sha256(text);
        if (!digest) {
            std::println(stderr,"error: this build could not calculate the exact frontier SHA256");
            return false;
        }
        frontier_digest=*digest;
        return true;
    };
    struct ReplayCheckpoint {
        taroo::devirt::ByteStore memory;
        taroo::devirt::EvalOptions options;
        std::map<std::uint32_t,std::uint64_t> before;
        std::size_t guards, accesses, gaps, records;
        bool trace_complete;
    };
    for (std::uint64_t step = 0; step < chain;) {
        std::optional<ReplayCheckpoint> checkpoint;
        if (resume_file) checkpoint.emplace(ReplayCheckpoint{memory,options,before,
            walk_guards.size(),walk_accesses.size(),walk_gaps.size(),walk_records.size(),walk_trace_complete});

        taroo::devirt::RegionOptions discovery;
        discovery.retain_fragments = inline_helpers;
        auto walked = inline_helpers
            ? taroo::devirt::recover_call_region(*lifter, *image, at, discovery)
            : taroo::devirt::recover_region(*lifter, *image, at, discovery);
        if (!walked) {
            std::println("  {:#x}: {}", at, walked.error().message);
            break;
        }
        llvm::LLVMContext step_context;
        auto step_module = taroo::lift::create_module(step_context, image->name(), image->arch());
        taroo::lift::StateLayout step_layout(step_context,
                                             taroo::arch::RegisterFile::get(image->arch()));
        auto step_lift_options = lift_options;
        if (carry_loop_entries.contains(at)) {
            step_lift_options.fold_carry_loops = true;
            step_lift_options.optimize = true;
        }
        auto step_fn = taroo::devirt::lift_region(*step_module, step_layout, *lifter, *image,
                                                  *walked, std::format("region_{:x}", at),
                                                  step_lift_options);
        if (!step_fn) {
            std::println("  {:#x}: {}", at, step_fn.error().message);
            break;
        }
        for (const auto &[pc,target]:native_branch_choices) {
            // A previously folded branch may be absent from this region. Never
            // retain an old Boolean when its native choice is being rebound.
            options.branch_choices_at.erase(pc);
            const auto targets=native_branch_targets(**step_fn,pc);
            if (!targets) continue;
            const bool first=(*targets)[0] && *(*targets)[0]==target;
            const bool second=(*targets)[1] && *(*targets)[1]==target;
            if (first==second) {
                std::println(stderr,"error: native successor {:#x} is not unique at branch {:#x}",target,pc);
                return 1;
            }
            options.branch_choices_at[pc]=first;
        }
        options.branch_choices_at_visit.clear();
        for (const auto &[key,take]:resumed_boolean_visits) {
            const auto [index,region,pc,visit]=key;
            if (index==step && region==at) options.branch_choices_at_visit[{pc,visit}]=take;
        }
        for (const auto &[key,target]:resumed_native_visits) {
            const auto [index,region,pc,visit]=key;
            if (index!=step || region!=at) continue;
            const auto targets=native_branch_targets(**step_fn,pc);
            if (!targets) continue;
            const bool first=(*targets)[0] && *(*targets)[0]==target;
            const bool second=(*targets)[1] && *(*targets)[1]==target;
            if (first==second) {
                std::println(stderr,"error: resumed successor {:#x} is not unique at branch {:#x} visit {}",target,pc,visit);
                return 1;
            }
            options.branch_choices_at_visit[{pc,visit}]=first;
        }
        auto stepped = taroo::devirt::evaluate(**step_fn, step_layout, memory, options);
        if (!stepped) {
            std::println(stderr, "error: {}", stepped.error().message);
            return 1;
        }
        if (semantics_json || frontier_json) {
            walk_guards.insert(walk_guards.end(), stepped->guards.begin(), stepped->guards.end());
            walk_trace_complete &= stepped->memory_trace_complete;
            for (const auto &gap : stepped->semantic_gaps) walk_gaps.push_back(gap);
            for (const auto &event : stepped->memory_accesses) {
                llvm::json::Object access;
                access["region"] = at;
                access["step"] = event.step;
                if (event.instruction) access["instruction"] = *event.instruction;
                if (event.call) {
                    access["kind"] = event.call->environment ? "environment" : "call";
                    access["function"] = event.call->function;
                    access["contract"] = event.call->contract;
                } else {
                    access["kind"] = event.write ? "write" : "read";
                    access["address"] = event.address;
                    access["bytes"] = event.bytes;
                    access["value_exact"] = event.value.exact();
                }
                walk_accesses.push_back(std::move(access));
            }
            llvm::json::Object record;
            record["entry"] = at;
            record["stop"] = std::string(taroo::devirt::to_string(stepped->stop));
            record["branch_choices_consumed"] = stepped->branches_taken;
            llvm::json::Array address_choices;
            for (const auto &[address, take] : stepped->address_choices_taken)
                address_choices.push_back(llvm::json::Object{{"address", address}, {"take", take}});
            record["address_choices_consumed"] = std::move(address_choices);
            if (!stepped->conditional_branch_trace.empty()) {
                llvm::json::Array trace;
                for (const auto &event:stepped->conditional_branch_trace) {
                    llvm::json::Object item{{"instruction",event.instruction},{"visit",event.visit},{"step",event.step}};
                    if (event.resolved) item["resolved"]=*event.resolved;
                    if (event.supplied) item["supplied"]=*event.supplied;
                    if (event.taken) item["taken"]=*event.taken;
                    if (event.guard_index) item["guard_index"]=walk_guards.size()-stepped->guards.size()+*event.guard_index;
                    if (event.condition.exact()) {
                        auto condition=llvm::json::parse(event.condition.json());
                        if (!condition) {llvm::consumeError(condition.takeError());return 1;}
                        item["condition"]=std::move(*condition);
                    }
                    trace.push_back(std::move(item));
                }
                record["conditional_branch_trace"]=std::move(trace);
                record["conditional_branch_trace_truncated"]=stepped->conditional_branch_trace_truncated;
            }
            llvm::json::Array dispatch_choices;
            for (const auto &[address,target] : stepped->dispatch_choices_taken)
                dispatch_choices.push_back(llvm::json::Object{{"address",address},{"target",target}});
            record["dispatch_choices_consumed"] = std::move(dispatch_choices);
            llvm::json::Array memory_choices;
            for (const auto &[address,target] : stepped->memory_choices_taken)
                memory_choices.push_back(llvm::json::Object{{"address",address},{"target",target}});
            record["memory_choices_consumed"] = std::move(memory_choices);
            record["indexed_choices_consumed"] = stepped->indexed_choices_taken;
            record["memory_trace_complete"] = stepped->memory_trace_complete;
            llvm::json::Array dispatch_sources;
            for (const auto &source : stepped->dispatch_sources) {
                llvm::json::Object origin{{"address", source.address}, {"bytes", source.bytes},
                                          {"state", source.state}, {"image", source.image}};
                if (source.value) origin["value"] = *source.value;
                if (source.instruction) origin["instruction"] = *source.instruction;
                llvm::json::Array address_reads;
                for (const auto &[address, bytes] : source.address_image_reads)
                    address_reads.push_back(llvm::json::Object{{"address", address}, {"bytes", bytes}});
                origin["address_image_reads"] = std::move(address_reads);
                dispatch_sources.push_back(std::move(origin));
            }
            record["dispatch_sources"] = std::move(dispatch_sources);
            if (stepped->next) record["next"] = *stepped->next;
            walk_records.push_back(std::move(record));
            if (observe_each_region)
                region_snapshots.push_back({memory, stepped->register_expressions, walk_guards.size(),
                                            walk_accesses.size(), walk_gaps.size()});
        }
        // The store carries the State from here on, and the caller's return
        // address was put in place by the first step.
        options.registers.clear();
        options.seed_return_address = false;
        // The choices are for the whole walk, so drop the ones used up.
        if (stepped->branches_taken > 0 &&
            stepped->branches_taken <= options.branch_choices.size())
            options.branch_choices.erase(options.branch_choices.begin(),
                                         options.branch_choices.begin() + stepped->branches_taken);
        options.indexed_choices.erase(options.indexed_choices.begin(),
            options.indexed_choices.begin() + stepped->indexed_choices_taken);
        const std::uint64_t count = ++seen[at];
        if (summarize) {
            steps.push_back({at, before, *stepped});
        } else {
            std::println("{:#x}: {} instructions, {} steps -> {}{}{}", at, walked->size(),
                         stepped->steps, taroo::devirt::to_string(stepped->stop),
                         stepped->next ? std::format(" {:#x}", *stepped->next) : "",
                         count > 1 ? std::format(" (seen {}x)", count) : "");
            std::fflush(stdout); // Preserve progress during long redirected walks.
        }
        before = stepped->registers;
        for (const auto &read : stepped->indexed_reads) {
            if (read.selected)
                std::println("    selected candidate {}: {:#x} for a {}-byte read",
                             *read.selected, read.addresses[*read.selected], read.bytes);
            else
                std::println("    joined {} possible addresses for a {}-byte read",
                             read.addresses.size(), read.bytes);
        }
        for (std::size_t i = 0; i < stepped->read_choices.size(); ++i)
            std::println("    candidate {}: {:#x}", i, stepped->read_choices[i]);
        if (!stepped->detail.empty()) std::println("    {}", stepped->detail);
        std::fflush(stdout);
        result = std::move(*stepped);
        frontier_branch_targets=result->branch_address ? native_branch_targets(**step_fn,*result->branch_address) : std::nullopt;
        if (resume_file && (result->stop==taroo::devirt::EvalStop::DataBranch ||
            (result->stop==taroo::devirt::EvalStop::Unknown &&
             (result->fork_expression.exact() || result->unresolved_address.exact() ||
              (result->dispatch_address && result->unresolved_target.exact()))))) {
            ++resume_generation;
            if (!publish_frontier()) return 1;
            std::println("waiting for resume generation {} at region {:#x}",resume_generation,at);
            std::fflush(stdout);
            const auto choice=wait_for_resume(*resume_file,frontier_digest,resume_generation,checkpoint->options,native_branch_choices,
                resumed_native_visits,resumed_boolean_visits,step,at,*result);
            if (choice.kind==ResumeKind::Stop) break;
            // Re-evaluate only this region from its entry. All partial writes,
            // consumed positional choices, guards and trace records roll back.
            // Immutable expression nodes and unconditional theorems may remain.
            memory=checkpoint->memory;
            options=checkpoint->options;
            before=checkpoint->before;
            walk_guards.resize(checkpoint->guards);
            while (walk_accesses.size()>checkpoint->accesses) walk_accesses.pop_back();
            while (walk_gaps.size()>checkpoint->gaps) walk_gaps.pop_back();
            while (walk_records.size()>checkpoint->records) walk_records.pop_back();
            walk_trace_complete=checkpoint->trace_complete;
            if (--seen[at]==0) seen.erase(at);
            if (choice.kind==ResumeKind::Branch) resumed_boolean_visits.emplace(BranchVisitKey{step,at,choice.instruction,choice.visit},choice.value!=0);
            else if (choice.kind==ResumeKind::NativeBranch) resumed_native_visits.emplace(BranchVisitKey{step,at,choice.instruction,choice.visit},choice.value);
            else if (choice.kind==ResumeKind::Memory) options.memory_choices_at.emplace(choice.instruction,choice.value);
            else options.dispatch_choices_at.emplace(choice.instruction,choice.value);
            result.reset();
            std::println("retrying region {:#x} from saved entry state",at);
            std::fflush(stdout);
            continue;
        }
        ++step;
        if (!result->next || result->stop != taroo::devirt::EvalStop::Dispatch) break;
        at = *result->next;
    }
    if (summarize) {
        const auto &file = taroo::arch::RegisterFile::get(image->arch());
        const auto summaries = taroo::devirt::summarize_walk(file, steps, &*image);
        const bool as_program = has_flag(*args, "--program");
        std::map<std::string_view, std::size_t> kinds;
        for (const auto &summary : summaries) {
            const auto op = taroo::devirt::classify(summary);
            ++kinds[taroo::devirt::to_string(op)];
            if (!as_program)
                std::println("{}", summary.line(file));
            else if (op != taroo::devirt::GuestOp::Decode)
                std::println("{}", taroo::devirt::program_line(summary));
        }
        if (as_program)
            for (const auto &[kind, count] : kinds) std::println("; {:>5}  {}", count, kind);
    }
    if (!result) return 1;
    if (!publish_frontier()) return 1;
    if (semantics_json) {
        std::string text;
        llvm::raw_string_ostream stream(text);
        llvm::json::OStream json(stream, 2);
        auto write_observations = [&](taroo::devirt::ByteStore &store, bool compact = false) {
            json.attributeArray("observed_memory", [&] {
                for (const auto &[address, bytes] : observed_memory) json.object([&] {
                    json.attribute("address", std::format("{:#x}", address));
                    json.attribute("bytes", bytes);
                    auto value = store.semantic_value(address, bytes);
                    if (compact) value = value.normalized();
                    json.attributeBegin("value");
                    value.write_json(json);
                    json.attributeEnd();
                    if (options.prove_constants) {
                        auto normalized = value.normalized();
                        json.attributeBegin("normalized_value");
                        normalized.write_json(json);
                        json.attributeEnd();
                        json.attributeBegin("proved_value");
                        normalized.proved_constants(&constant_proofs).write_json(json);
                        json.attributeEnd();
                    }
                });
            });
        };
        json.object([&] {
            json.attribute("schema", "taroo.vmeval.snapshot.v1");
            json.attribute("prove_constants",options.prove_constants);
            json.attribute("normalize_state_at_boundaries",options.normalize_state_at_boundaries);
            json.attribute("constant_proof_rounds",options.constant_proof_rounds);
            json.attribute("constant_root_timeout_ms",options.constant_root_timeout_ms);
            json.attribute("arena_nodes",arena_nodes);
            json.attribute("entry", *entry);
            json.attribute("walk", std::move(walk_records));
            json.attribute("memory_accesses", std::move(walk_accesses));
            json.attribute("memory_access_values_omitted", true);
            json.attribute("memory_trace_complete", walk_trace_complete);
            json.attribute("semantic_gaps", std::move(walk_gaps));
            json.attributeObject("initial_registers", [&] {
                for (const auto &[name, value] : by_name) json.attribute(name, std::format("{:#x}", value));
            });
            json.attributeArray("unknown_memory_inputs", [&] {
                for (const auto &[address, bytes] : unknown_memory) json.object([&] {
                    json.attribute("address", std::format("{:#x}", address));
                    json.attribute("bytes", bytes);
                });
            });
            write_observations(memory);
            if (observe_each_region) json.attributeArray("region_snapshots", [&] {
                for (std::size_t i = 0; i < region_snapshots.size(); ++i) json.object([&] {
                    auto &snapshot = region_snapshots[i];
                    json.attribute("walk_index", i);
                    json.attribute("guard_count", snapshot.guard_count);
                    json.attribute("memory_access_count", snapshot.memory_access_count);
                    json.attribute("semantic_gap_count", snapshot.semantic_gap_count);
                    json.attribute("expressions_normalized", true);
                    write_observations(snapshot.memory, true);
                    json.attributeObject("registers", [&] {
                        for (const auto &[reg, expression] : snapshot.registers) {
                            json.attributeBegin(layout.registers().registers()[reg].name);
                            expression.normalized().write_json(json);
                            json.attributeEnd();
                        }
                    });
                });
            });
            json.attributeArray("supplied_branch_choices", [&] {
                for (bool choice : supplied_branch_choices) json.value(choice);
            });
            json.attributeArray("supplied_address_choices", [&] {
                for (const auto &[address, take] : options.branch_choices_at) json.object([&] {
                    json.attribute("address", address);
                    json.attribute("take", take);
                });
            });
            json.attributeArray("supplied_indexed_choices", [&] {
                for (auto choice : supplied_indexed_choices) json.value(choice);
            });
            json.attributeArray("supplied_dispatch_choices", [&] {
                for (const auto &[address,target] : options.dispatch_choices_at)
                    json.value(llvm::json::Object{{"address",address},{"target",target}});
            });
            json.attributeArray("supplied_memory_choices", [&] {
                for (const auto &[address,target] : options.memory_choices_at)
                    json.value(llvm::json::Object{{"address",address},{"target",target}});
            });
            json.attributeArray("candidate_targets", [&] {
                for (auto address : result->read_choices) json.value(address);
            });
            json.attribute("stop", std::string(taroo::devirt::to_string(result->stop)));
            json.attribute("detail", result->detail);
            if (result->branch_address) json.attribute("branch_address", *result->branch_address);
            if (result->branch_visit) json.attribute("branch_visit", *result->branch_visit);
            if (result->next) json.attribute("next", *result->next);
            if (result->dispatch_address) json.attribute("dispatch_address", *result->dispatch_address);
            json.attribute("candidate_path_only", true);
            json.attributeArray("guards", [&] {
                for (const auto &guard : walk_guards) guard.write_json(json);
            });
            json.attributeBegin("fork_expression");
            result->fork_expression.write_json(json);
            json.attributeEnd();
            json.attributeBegin("unresolved_address");
            result->unresolved_address.write_json(json);
            json.attributeEnd();
            json.attributeBegin("unresolved_address_normalized");
            result->unresolved_address.normalized().write_json(json);
            json.attributeEnd();
            json.attributeBegin("unresolved_target");
            result->unresolved_target.write_json(json);
            json.attributeEnd();
            json.attributeObject("registers", [&] {
                for (const auto &[reg, expression] : result->register_expressions) {
                    json.attributeBegin(layout.registers().registers()[reg].name);
                    expression.write_json(json);
                    json.attributeEnd();
                }
            });
            // Observed output simplification above may append more theorems.
            json.attributeArray("constant_proofs",[&] {
                for (const auto &proof:constant_proofs) json.object([&] {
                    json.attribute("node",proof.node);
                    json.attribute("width",proof.width);
                    json.attribute("value",proof.value);
                    json.attribute("counterexample_query",proof.query);
                    json.attribute("result","unsat");
                });
            });
        });
        if (!write_file(*semantics_json, text)) return 1;
    }
    if (chain > 1) {
        if (use_proof_cache) std::println("constant proof cache: {} exact query hits",proof_cache.hits());
        std::println("{} handlers walked, {} distinct", seen.empty() ? 0 : [&] {
            std::uint64_t total = 0;
            for (const auto &[address, count] : seen) total += count;
            return total;
        }(), seen.size());
        return 0;
    }
    const auto &file = taroo::arch::RegisterFile::get(image->arch());
    for (std::string_view name : {"rsp", "rbp", "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "r8",
                                 "r9", "r10", "r11", "r12", "r13", "r14", "r15"})
        if (auto reg = file.find(name))
            {
                if (auto it = result->registers.find(*reg); it != result->registers.end())
                    std::println("  {:<4} {:#x}", name, it->second);
                else if (result->symbolic_registers.contains(*reg))
                    std::println("  {:<4} <guest data>", name);
            }
    for (const std::string &root : result->unknown_roots)
        std::println("  guest data from {}", root);
    if (!result->writes.empty()) std::println("  writes:");
    for (const auto &write : result->writes) {
        if (write.value)
            std::println("    [{:#x}] {} = {:#x}", write.address, write.bytes * 8, *write.value);
        else
            std::println("    [{:#x}] {} = guest data from {}", write.address, write.bytes * 8, write.symbolic);
    }
    if (!result->reads.empty()) {
        std::print("  reads:");
        for (const auto &[address, bytes] : result->reads)
            std::print(" {:#x}/{}", address, bytes * 8);
        std::println("");
    }
    return 0;
}

// A VM handler region as LLVM IR, with the VM's bookkeeping concrete:
// --set rsp=0x...,r9=0x... stores those registers before the body, which is
// what makes the decode arithmetic and the opaque predicates fold.
int cmd_vmlift(std::span<char *const> raw_args) {
    auto args = parse_file_args(raw_args);
    if (!args) return usage();
    auto image = load_or_report(*args);
    if (!image) return 1;
    if (args->rest.empty()) {
        std::println(stderr, "error: an entry address or symbol is required");
        return 1;
    }
    auto entry = resolve_address(*image, args->rest.front());
    if (!entry) {
        std::println(stderr, "error: no such address or symbol");
        return 1;
    }
    const std::map<std::string, std::uint64_t> by_name = parse_register_assignments(*args);

    auto lifter = taroo::sem::Lifter::create(image->arch());
    if (!lifter) {
        std::println(stderr, "error: {}", lifter.error().message);
        return 1;
    }
    taroo::devirt::RegionOptions region_options;
    const bool inline_helpers = has_flag(*args, "--inline-helpers");
    region_options.retain_fragments = has_flag(*args, "--close-calls") || inline_helpers;
    auto region = region_options.retain_fragments
        ? taroo::devirt::recover_call_region(*lifter, *image, *entry, region_options)
        : taroo::devirt::recover_region(*lifter, *image, *entry, region_options);
    if (!region) {
        std::println(stderr, "error: {}: {}", taroo::to_string(region.error().code),
                     region.error().message);
        return 1;
    }

    if (region_options.retain_fragments)
        std::println(stderr, "native call closure: {} instructions, {} dispatch sites, decode complete: {}",
            region->size(), region->dispatches().size(), region->complete());

    llvm::LLVMContext context;
    auto module = taroo::lift::create_module(context, image->name(), image->arch());
    taroo::lift::StateLayout layout(context, taroo::arch::RegisterFile::get(image->arch()));
    taroo::devirt::RegionLiftOptions options;
    options.concrete = taroo::devirt::concrete_registers(layout, by_name);
    options.optimize = !has_flag(*args, "--no-opt");
    options.deobfuscate = !has_flag(*args, "--no-deobfuscate");
    options.fold_carry_loops = has_flag(*args, "--fold-carry-loops");
    options.inline_small_calls = has_flag(*args, "--close-calls") || inline_helpers;
    options.preserve_static_frontiers = options.inline_small_calls;
    // The caller's return slot and arguments are live memory the callee may
    // write, and stack-window stores are never written back to guest memory,
    // so keep them out of the window.
    if (options.inline_small_calls) options.stack_above = 0;
    if (has_flag(*args, "--close-calls"))
        for (const auto &[at, step] : region->steps)
            if (step.synthetic_flow && step.retained &&
                step.retained->fragment->control().kind() == archsem::ControlKind::Call)
                options.internal_dispatch_targets.push_back(at + step.length);
    const std::string name = std::format("region_{:x}", *entry);
    auto fn = taroo::devirt::lift_region(*module, layout, *lifter, *image, *region, name, options);
    if (!fn) {
        std::println(stderr, "error: {}: {}", taroo::to_string(fn.error().code), fn.error().message);
        return 1;
    }
    if (llvm::verifyModule(*module, &llvm::errs())) return 1;
    if (has_flag(*args, "--stats")) {
        auto stats = taroo::lift::ir_stats(**fn);
        std::println("{}: region {} instructions, {} dispatches; LLVM {} instructions, {} blocks, "
                     "stores {}, loads {}",
                     name, region->size(), region->dispatches().size(), stats.instructions,
                     stats.blocks, stats.stores, stats.loads);
        return 0;
    }
    std::string text;
    llvm::raw_string_ostream stream(text);
    if (has_flag(*args, "--module")) module->print(stream, nullptr);
    else (*fn)->print(stream);
    std::print("{}", text);
    return 0;
}

// The native extent of one VM handler: every instruction reachable from an
// entry through statically known flow, up to the VM's own dispatch.
int cmd_vmregion(std::span<char *const> raw_args) {
    auto args = parse_file_args(raw_args);
    if (!args) return usage();
    auto image = load_or_report(*args);
    if (!image) return 1;
    if (args->rest.empty()) {
        std::println(stderr, "error: an entry address or symbol is required");
        return 1;
    }
    auto entry = resolve_address(*image, args->rest.front());
    if (!entry) {
        std::println(stderr, "error: no such address or symbol");
        return 1;
    }
    auto lifter = taroo::sem::Lifter::create(image->arch(), {.optimize = !has_flag(*args, "--raw")});
    if (!lifter) {
        std::println(stderr, "error: {}", lifter.error().message);
        return 1;
    }
    taroo::devirt::RegionOptions options;
    if (has_flag(*args, "--no-calls")) options.obfuscated_flow = false;
    // An optional second positional: the instruction budget, in hex.
    if (args->rest.size() > 1)
        if (auto limit = parse_hex(args->rest[1])) options.max_instructions = *limit;
    auto region = taroo::devirt::recover_region(*lifter, *image, *entry, options);
    if (!region) {
        std::println(stderr, "error: {}: {}", taroo::to_string(region.error().code),
                     region.error().message);
        return 1;
    }
    const bool quiet = has_flag(*args, "--summary");
    if (!quiet)
        for (const auto &[address, step] : region->steps) {
            std::string edges;
            for (std::uint64_t successor : step.successors)
                edges += std::format(" {:#x}", successor);
            if (auto exit = region->exits.find(address); exit != region->exits.end())
                edges += std::format(" [{}]", taroo::devirt::to_string(exit->second));
            std::println("  {:#x}  {:<36}{}{}", address, step.disassembly,
                         step.synthetic_flow ? " *" : "", edges);
        }
    std::println("{} instructions, {} exits, complete: {}", region->size(), region->exits.size(),
                 region->complete() ? "yes" : "no");
    std::map<std::string_view, std::size_t> reasons;
    for (const auto &[address, exit] : region->exits) ++reasons[taroo::devirt::to_string(exit)];
    for (const auto &[reason, count] : reasons) std::println("  {:>5}  {}", count, reason);
    for (std::uint64_t dispatch : region->dispatches()) std::println("  dispatch at {:#x}", dispatch);
    // An exit with no instruction of its own: nothing decoded there.
    for (const auto &[address, exit] : region->exits)
        if (!region->steps.contains(address))
            std::println("  {} at {:#x} (no instruction)", taroo::devirt::to_string(exit), address);
    return 0;
}

// ─── expressions, registers, single lifts ───────────────────────────────────

int cmd_simplify(std::span<char *const> args) {
    std::uint16_t width = 64;
    auto preset = taroo::expr::SimplifyPreset::Standard;
    std::string text;
    for (std::size_t i = 0; i < args.size(); ++i) {
        std::string_view arg = args[i];
        if (arg == "--width" && i + 1 < args.size()) {
            auto parsed = parse_decimal<std::uint16_t>(args[++i]);
            if (!parsed || *parsed == 0) return usage();
            width = *parsed;
        } else if (arg == "--deobfuscate") {
            preset = taroo::expr::SimplifyPreset::Deobfuscate;
        } else {
            if (!text.empty()) text += ' ';
            text += arg;
        }
    }
    if (text.empty()) return usage();
    auto result = taroo::expr::simplify(text, width, preset);
    if (!result) {
        std::println(stderr, "error: {}: {}", taroo::to_string(result.error().code),
                     result.error().message);
        return 1;
    }
    std::println("{}", *result);
    return 0;
}

int cmd_state(std::span<char *const> args) {
    if (args.size() != 1) return usage();
    auto arch = taroo::parse_arch(args[0]);
    if (!arch) return usage();
    const auto &file = taroo::arch::RegisterFile::get(*arch);
    llvm::LLVMContext context;
    taroo::lift::StateLayout layout(context, file);
    std::println("{}: {} registers, {} bytes", layout.type()->getName().str(),
                 file.registers().size(), layout.size());
    for (std::uint32_t i = 0; i < file.registers().size(); ++i) {
        const auto &reg = file.at(i);
        std::println("  [{:3}] +0x{:04x} {:<16} i{:<5} {:<12} bank={} role={} cid=0x{:x}", i,
                     layout.offset_of(i), reg.name, reg.bits, taroo::arch::to_string(reg.cls),
                     reg.key.bank, static_cast<unsigned>(reg.key.role), reg.key.cid);
    }
    return 0;
}

// Bytes regcheck sweeps from a seed whose symbol carries no size.
constexpr std::uint64_t kSeedSweepBytes = 256;

// Register-coverage sweep: lifts random encodings (and, with --file, every
// seed of a binary) and checks each fragment's register accesses against the
// register file.
int cmd_regcheck(std::span<char *const> raw_args) {
    if (raw_args.empty()) return usage();
    auto arch = taroo::parse_arch(raw_args[0]);
    if (!arch) return usage();
    std::uint64_t random = 0, seed = 1;
    std::string path;
    bool optimize = true;
    for (std::size_t i = 1; i < raw_args.size(); ++i) {
        std::string_view arg = raw_args[i];
        auto next_u64 = [&](std::uint64_t &out) {
            if (i + 1 >= raw_args.size()) return false;
            auto parsed = parse_decimal<std::uint64_t>(raw_args[++i]);
            if (parsed) out = *parsed;
            return parsed.has_value();
        };
        if (arg == "--random") {
            if (!next_u64(random)) return usage();
        } else if (arg == "--seed") {
            if (!next_u64(seed)) return usage();
        } else if (arg == "--file" && i + 1 < raw_args.size()) {
            path = raw_args[++i];
        } else if (arg == "--raw") {
            optimize = false;
        } else {
            return usage();
        }
    }
    if (random == 0 && path.empty()) random = 100000;

    auto lifter = taroo::sem::Lifter::create(*arch, {.optimize = optimize});
    if (!lifter) {
        std::println(stderr, "error: {}", lifter.error().message);
        return 1;
    }
    const auto &file = taroo::arch::RegisterFile::get(*arch);
    taroo::sem::RegisterSweep sweep(file);
    std::size_t attempted = 0;

    std::mt19937_64 rng(seed);
    for (std::uint64_t n = 0; n < random; ++n) {
        std::array<std::uint8_t, taroo::testing::kMaxX86InstructionBytes> bytes{};
        std::size_t len = bytes.size();
        if (*arch == taroo::Arch::X86_64) {
            taroo::testing::random_x86_encoding(rng, bytes);
        } else {
            std::uint32_t word = static_cast<std::uint32_t>(rng());
            std::memcpy(bytes.data(), &word, 4);
            len = 4;
        }
        ++attempted;
        if (auto fragment = lifter->lift_instruction({bytes.data(), len}, 0x100000))
            sweep.add(*fragment);
    }

    if (!path.empty()) {
        auto image = taroo::image::load_file(path, {.arch = *arch});
        if (!image) {
            std::println(stderr, "error: {}", image.error().message);
            return 1;
        }
        for (const auto &seed_entry : image->seeds()) {
            std::uint64_t address = seed_entry.address;
            // Bytes left to sweep, counted rather than compared against an
            // end address: a seed near 2^64 (or a huge symbol size) would
            // make that end wrap. 0 - address is the room left below 2^64.
            std::uint64_t remaining = seed_entry.size.value_or(kSeedSweepBytes);
            if (address != 0) remaining = std::min<std::uint64_t>(remaining, 0 - address);
            while (remaining > 0) {
                std::array<std::uint8_t, 16> bytes{};
                std::size_t len = static_cast<std::size_t>(std::min<std::uint64_t>(bytes.size(), remaining));
                if (!image->read(address, {bytes.data(), len})) break;
                ++attempted;
                auto fragment = lifter->lift_instruction({bytes.data(), len}, address);
                if (!fragment || fragment->length() == 0 || fragment->length() > remaining) break;
                sweep.add(*fragment);
                address += fragment->length();
                remaining -= fragment->length();
            }
        }
    }

    std::size_t touched = std::ranges::count(sweep.touched(), true);
    std::println("{}: {} candidates, {} lifted, {} register accesses, {}/{} registers touched",
                 taroo::to_string(*arch), attempted, sweep.fragments(), sweep.accesses_checked(),
                 touched, file.registers().size());
    std::print("  untouched:");
    for (std::uint32_t i = 0; i < file.registers().size(); ++i)
        if (!sweep.touched()[i]) std::print(" {}", file.at(i).name);
    std::println("");
    std::println("  issues: {}", sweep.issues().size());
    for (const auto &[issue, entry] : sweep.issues())
        std::println("    {:>7}x {}   (e.g. {})", entry.count, issue, entry.example);
    return sweep.issues().empty() ? 0 : 1;
}

int cmd_lift(std::span<char *const> args) {
    if (args.size() < 2) return usage();
    auto arch = taroo::parse_arch(args[0]);
    if (!arch) return usage();
    std::vector<std::uint8_t> bytes;
    for (std::size_t i = 1; i < args.size(); ++i)
        if (!append_bytes(args[i], bytes)) return usage();
    auto lifter = taroo::sem::Lifter::create(*arch);
    if (!lifter) {
        std::println(stderr, "error: {}", lifter.error().message);
        return 1;
    }
    auto fragment = lifter->lift_instruction(bytes, 0x1000);
    if (!fragment) {
        std::println(stderr, "error: {}", fragment.error().message);
        return 1;
    }
    llvm::LLVMContext context;
    auto module = taroo::lift::create_module(context, "lift", *arch);
    taroo::lift::StateLayout layout(context, taroo::arch::RegisterFile::get(*arch));
    auto fn = taroo::lift::build_instruction_function(*module, layout, *fragment, "insn");
    if (!fn) {
        std::println(stderr, "error: {}", fn.error().message);
        return 1;
    }
    std::string text;
    llvm::raw_string_ostream stream(text);
    (*fn)->print(stream);
    std::print("{}", text);
    return llvm::verifyFunction(**fn, &llvm::errs()) ? 1 : 0;
}

int cmd_lift_fn(std::span<char *const> raw_args) {
    auto args = parse_file_args(raw_args);
    if (!args) return usage();
    auto image = load_or_report(*args);
    if (!image) return 1;
    std::optional<std::uint64_t> entry = image->entry_point();
    if (!args->rest.empty()) entry = resolve_address(*image, args->rest.front());
    if (!entry) {
        std::println(stderr, "error: no such address or symbol");
        return 1;
    }
    auto lifter =
        taroo::sem::Lifter::create(image->arch(), {.optimize = !has_flag(*args, "--raw")});
    if (!lifter) {
        std::println(stderr, "error: {}", lifter.error().message);
        return 1;
    }
    auto function = lifter->discover(*image, *entry);
    if (!function) {
        std::println(stderr, "error: {}", function.error().message);
        return 1;
    }

    llvm::LLVMContext context;
    auto module = taroo::lift::create_module(context, image->name(), image->arch());
    taroo::lift::StateLayout layout(context, taroo::arch::RegisterFile::get(image->arch()));
    taroo::lift::FunctionOptions options;
    options.abi_flags_dead = has_flag(*args, "--abi");
    auto fn = taroo::lift::translate_function(*module, layout, *function, options);
    if (!fn) {
        std::println(stderr, "error: {}", fn.error().message);
        return 1;
    }
    if (llvm::verifyModule(*module, &llvm::errs())) return 1;
    auto before = taroo::lift::ir_stats(**fn);
    if (has_flag(*args, "--opt")) {
        taroo::lift::optimize(*module);
        if (llvm::verifyModule(*module, &llvm::errs())) return 1;
    }
    llvm::Function *result = module->getFunction(taroo::lift::function_name(*entry));
    if (has_flag(*args, "--stats")) {
        auto after = taroo::lift::ir_stats(*result);
        std::println("{}: {} blocks, {} instructions in archsem; LLVM {} -> {} instructions, "
                     "{} -> {} blocks, stores {} -> {}, loads {} -> {}",
                     result->getName().str(), function->blocks().size(),
                     [&] {
                         std::size_t n = 0;
                         for (auto block : function->blocks())
                             for ([[maybe_unused]] auto f : block.fragments()) ++n;
                         return n;
                     }(),
                     before.instructions, after.instructions, before.blocks, after.blocks,
                     before.stores, after.stores, before.loads, after.loads);
        return 0;
    }
    std::string text;
    llvm::raw_string_ostream stream(text);
    result->print(stream);
    std::print("{}", text);
    return 0;
}

// Lifts many functions of a binary and reports IR size before and after
// -O2, faithful vs. ABI flag liveness. Flag writes are `store i1` (flags are
// the State's 1-bit fields).
int cmd_optstats(std::span<char *const> raw_args) {
    auto args = parse_file_args(raw_args);
    if (!args) return usage();
    auto image = load_or_report(*args);
    if (!image) return 1;
    std::size_t limit = 500;
    for (std::string_view flag : args->flags) {
        if (!flag.starts_with("--limit=")) continue;
        auto parsed = parse_decimal<std::size_t>(flag.substr(8));
        if (!parsed) return usage();
        limit = *parsed;
    }

    auto lifter = taroo::sem::Lifter::create(image->arch());
    if (!lifter) {
        std::println(stderr, "error: {}", lifter.error().message);
        return 1;
    }
    std::vector<taroo::sem::Function> functions;
    std::size_t archsem_instructions = 0;
    for (const auto &seed : image->seeds()) {
        if (functions.size() >= limit) break;
        auto function = lifter->discover(*image, seed.address);
        if (!function || !function->complete()) continue;
        for (auto block : function->blocks())
            for ([[maybe_unused]] auto fragment : block.fragments()) ++archsem_instructions;
        functions.push_back(std::move(*function));
    }

    struct Totals {
        std::size_t translated = 0, instructions = 0, flag_stores = 0, calls = 0;
    };
    auto measure = [&](bool abi, bool opt) {
        llvm::LLVMContext context;
        auto module = taroo::lift::create_module(context, image->name(), image->arch());
        taroo::lift::StateLayout layout(context, taroo::arch::RegisterFile::get(image->arch()));
        taroo::lift::FunctionOptions options;
        options.abi_flags_dead = abi;
        Totals totals;
        for (const auto &function : functions)
            if (taroo::lift::translate_function(*module, layout, function, options))
                ++totals.translated;
        if (opt) taroo::lift::optimize(*module);
        for (llvm::Function &fn : *module) {
            if (fn.isDeclaration()) continue;
            for (llvm::BasicBlock &block : fn)
                for (llvm::Instruction &inst : block) {
                    ++totals.instructions;
                    if (auto *store = llvm::dyn_cast<llvm::StoreInst>(&inst))
                        if (store->getValueOperand()->getType()->isIntegerTy(1)) ++totals.flag_stores;
                    if (llvm::isa<llvm::CallInst>(inst)) ++totals.calls;
                }
        }
        return totals;
    };
    Totals raw = measure(false, false), faithful = measure(false, true), abi = measure(true, true);
    std::println("{}: {} functions ({} translated), {} instructions", image->name(),
                 functions.size(), raw.translated, archsem_instructions);
    std::println("  {:<16} {:>12} {:>12} {:>10}", "", "LLVM insts", "flag stores", "calls");
    std::println("  {:<16} {:>12} {:>12} {:>10}", "unoptimized", raw.instructions,
                 raw.flag_stores, raw.calls);
    std::println("  {:<16} {:>12} {:>12} {:>10}", "-O2 faithful", faithful.instructions,
                 faithful.flag_stores, faithful.calls);
    std::println("  {:<16} {:>12} {:>12} {:>10}", "-O2 ABI flags", abi.instructions,
                 abi.flag_stores, abi.calls);
    if (raw.flag_stores != 0)
        std::println("  ABI mode removes {:.1f}% of flag stores ({:.1f}% of instructions vs faithful)",
                     100.0 * (1.0 - double(abi.flag_stores) / double(raw.flag_stores)),
                     100.0 * (1.0 - double(abi.instructions) / double(faithful.instructions)));
    return 0;
}

// ─── whole programs ─────────────────────────────────────────────────────────

// Program-wide discovery. --stripped drops symbol / exception-table /
// unwind seeds and then scores the result against them as ground truth.
int cmd_discover(std::span<char *const> raw_args) {
    auto args = parse_file_args(raw_args);
    if (!args) return usage();
    auto image = load_or_report(*args);
    if (!image) return 1;
    using taroo::image::SeedSource;
    constexpr std::uint32_t truth_sources = static_cast<std::uint32_t>(SeedSource::Symbol) |
                                            static_cast<std::uint32_t>(SeedSource::ExceptionTable) |
                                            static_cast<std::uint32_t>(SeedSource::UnwindTable);
    bool stripped = has_flag(*args, "--stripped");
    taroo::discover::DiscoveryOptions options;
    if (stripped) options.seed_sources = ~truth_sources;
    options.resolve_jump_tables = !has_flag(*args, "--no-jump-tables");
    options.jump_tables.extent_scan = has_flag(*args, "--extent-scan");

    auto program = taroo::discover::discover_program(*image, options);
    if (!program) {
        std::println(stderr, "error: {}", program.error().message);
        return 1;
    }

    std::size_t ok = 0, failed = 0, tables = 0, unresolved = 0, noreturn = 0, handlers = 0;
    for (const auto &[entry, info] : program->functions()) {
        info.ok() ? ++ok : ++failed;
        handlers += info.handlers.size();
        tables += info.jump_tables.size();
        unresolved += info.unresolved_indirect_jumps.size();
        noreturn += info.noreturn;
        if (!has_flag(*args, "--list")) continue;
        std::string by;
        using taroo::discover::FoundBy;
        auto add = [&](FoundBy bit, std::string_view name) {
            if (info.found_by & static_cast<std::uint32_t>(bit)) by += (by.empty() ? "" : "|") + std::string(name);
        };
        add(FoundBy::Seed, "seed");
        add(FoundBy::Call, "call");
        add(FoundBy::TailJump, "tail");
        add(FoundBy::CodePointer, "pointer");
        add(FoundBy::CodeReference, "ref");
        add(FoundBy::ExceptionHandler, "handler");
        std::println("  0x{:x} {:<24} [{}] blocks={} callees={} tables={}{}{}", entry,
                     image->name_for(entry).value_or(""), by,
                     info.ok() ? info.cfg->blocks().size() : 0, info.callees.size(),
                     info.jump_tables.size(), info.noreturn ? " noreturn" : "",
                     info.ok() ? "" : " error: " + info.error.substr(0, 60));
        for (std::uint64_t site : info.unresolved_indirect_jumps)
            std::println("      unresolved indirect jump at 0x{:x}", site);
        for (const auto &[site, targets] : info.jump_tables)
            std::println("      jump table at 0x{:x}: {} targets", site, targets.size());
        for (const auto &[site, targets] : info.pointer_tail_calls)
            std::println("      pointer tail call at 0x{:x}: {} targets", site, targets.size());
        for (const auto &h : info.handlers) {
            std::string range = h.try_end ? std::format(" try 0x{:x}-0x{:x}", h.try_begin, h.try_end) : "";
            std::println("      {} {} 0x{:x}{}", taroo::discover::to_string(h.scheme),
                         taroo::discover::to_string(h.kind), h.target, range);
        }
    }
    std::println("{}: {} functions ({} lifted, {} failed), {} jump tables, {} unresolved indirect "
                 "jumps, {} noreturn, {} exception handlers",
                 image->name(), program->functions().size(), ok, failed, tables, unresolved,
                 noreturn, handlers);

    if (stripped) {
        std::set<std::uint64_t> truth;
        for (const auto &seed : image->seeds())
            if (seed.sources & truth_sources) truth.insert(seed.address);
        std::size_t found = 0;
        std::vector<std::uint64_t> missed, extra;
        for (std::uint64_t address : truth)
            program->function(address) ? ++found : (missed.push_back(address), 0);
        for (const auto &[entry, info] : program->functions())
            if (!truth.contains(entry)) extra.push_back(entry);
        std::println("  ground truth {}: recall {:.1f}% ({} missed), {} not in truth", truth.size(),
                     truth.empty() ? 100.0 : 100.0 * double(found) / double(truth.size()),
                     missed.size(), extra.size());
        for (std::uint64_t a : missed)
            std::println("    missed 0x{:x} {}", a, image->name_for(a).value_or(""));
        for (std::uint64_t a : extra)
            std::println("    extra  0x{:x} {}", a, image->name_for(a).value_or(""));
    }
    return 0;
}

std::optional<std::string> flag_value(const FileArgs &args, std::string_view name) {
    for (std::string_view flag : args.flags)
        if (flag.starts_with(name) && flag.size() > name.size() && flag[name.size()] == '=')
            return std::string(flag.substr(name.size() + 1));
    return std::nullopt;
}

bool write_file(const std::string &path, std::string_view contents) {
    std::error_code error;
    llvm::raw_fd_ostream out(path, error);
    if (error) {
        std::println(stderr, "error: {}: {}", path, error.message());
        return false;
    }
    out << contents;
    // Surface write errors here: raw_fd_ostream's destructor treats an
    // unchecked error as fatal. flush(), not close(): "-" is stdout, which
    // the stream does not own.
    out.flush();
    if (out.has_error()) {
        std::println(stderr, "error: {}: {}", path, out.error().message());
        out.clear_error();
        return false;
    }
    return true;
}

// Clean IR against the state-passing lift, called with the same arguments.
int cmd_cleantest(std::span<char *const> raw_args) {
    auto args = parse_file_args(raw_args);
    if (!args) return usage();
    auto image = load_or_report(*args);
    if (!image) return 1;
    auto program = discover_or_report(*image, *args);
    if (!program) return 1;
    llvm::LLVMContext context;
    taroo::analysis::ProgramLiftOptions options;
    options.analysis_markers = true;
    auto analysis = taroo::analysis::lift_program(context, *program, options);
    if (!analysis) {
        std::println(stderr, "error: {}", analysis.error().message);
        return 1;
    }
    auto facts = taroo::analysis::analyze(*program, *analysis->module);
    auto report = taroo::testing::run_clean_difftest(*program, facts);
    if (!report) {
        std::println(stderr, "error: {}", report.error().message);
        return 1;
    }
    std::print("{}", taroo::testing::format_report(*report));
    std::fflush(stdout);
    return report->failed == 0 ? 0 : 1;
}

// Clean LLVM IR: native functions, no State or memory token.
int cmd_lift_clean(std::span<char *const> raw_args) {
    auto args = parse_file_args(raw_args);
    if (!args) return usage();
    auto image = load_or_report(*args);
    if (!image) return 1;
    auto program = discover_or_report(*image, *args);
    if (!program) return 1;
    llvm::LLVMContext analysis_context;
    taroo::analysis::ProgramLiftOptions options;
    options.analysis_markers = true;
    auto analysis = taroo::analysis::lift_program(analysis_context, *program, options);
    if (!analysis) {
        std::println(stderr, "error: {}", analysis.error().message);
        return 1;
    }
    auto facts = taroo::analysis::analyze(*program, *analysis->module);
    llvm::LLVMContext context;
    taroo::analysis::CleanOptions clean_options;
    clean_options.optimize = !has_flag(*args, "--no-opt");
    clean_options.deobfuscate = !has_flag(*args, "--no-deobfuscate");
    auto clean = taroo::analysis::lift_clean(context, *program, facts, clean_options);
    if (!clean) {
        std::println(stderr, "error: {}", clean.error().message);
        return 1;
    }
    std::string output = flag_value(*args, "-o").value_or("");
    std::string text;
    llvm::raw_string_ostream stream(text);
    clean->module->print(stream, nullptr);
    if (output.empty())
        std::print("{}", text);
    else if (!write_file(output, text))
        return 1;
    std::println(stderr, "{}: {} native functions, {} kept state-passing, {} failed", image->name(),
                 clean->native.size(), clean->state_kept.size(), clean->failed.size());
    return 0;
}

// Discovers and lifts a whole program into one module (.ll or .bc).
int cmd_lift_program(std::span<char *const> raw_args) {
    auto args = parse_file_args(raw_args);
    if (!args) return usage();
    auto image = load_or_report(*args);
    if (!image) return 1;
    auto program = discover_or_report(*image, *args);
    if (!program) return 1;
    llvm::LLVMContext context;
    taroo::analysis::ProgramLiftOptions options;
    options.optimize = !has_flag(*args, "--no-opt");
    options.abi_flags_dead = !has_flag(*args, "--faithful");
    options.analysis_markers = has_flag(*args, "--markers");
    options.promote_stack = has_flag(*args, "--promote-stack");
    auto lifted = taroo::analysis::lift_program(context, *program, options);
    if (!lifted) {
        std::println(stderr, "error: {}", lifted.error().message);
        return 1;
    }
    if (llvm::verifyModule(*lifted->module, &llvm::errs())) return 1;
    for (const auto &[entry, why] : lifted->failed)
        std::println(stderr, "warning: 0x{:x}: {}", entry, why);

    std::string output = flag_value(*args, "-o").value_or("");
    if (output.ends_with(".bc")) {
        std::error_code error;
        llvm::raw_fd_ostream out(output, error);
        if (error) {
            std::println(stderr, "error: {}: {}", output, error.message());
            return 1;
        }
        llvm::WriteBitcodeToFile(*lifted->module, out);
        out.flush();
        if (out.has_error()) {
            std::println(stderr, "error: {}: {}", output, out.error().message());
            out.clear_error();
            return 1;
        }
    } else {
        std::string text;
        llvm::raw_string_ostream stream(text);
        lifted->module->print(stream, nullptr);
        if (output.empty())
            std::print("{}", text);
        else if (!write_file(output, text))
            return 1;
    }
    std::println(stderr, "{}: {} functions lifted, {} failed, {} with promoted stack frames",
                 image->name(), lifted->lifted, lifted->failed.size(), lifted->stack_promoted);
    return 0;
}

// Program facts: summary, or --json=<path>, --dot=<path> (call graph),
// --cfg=<function>@<path>.
int cmd_analyze(std::span<char *const> raw_args) {
    auto args = parse_file_args(raw_args);
    if (!args) return usage();
    auto image = load_or_report(*args);
    if (!image) return 1;
    auto program = discover_or_report(*image, *args);
    if (!program) return 1;
    llvm::LLVMContext context;
    taroo::analysis::ProgramLiftOptions lift_options;
    lift_options.analysis_markers = true;
    auto lifted = taroo::analysis::lift_program(context, *program, lift_options);
    if (!lifted) {
        std::println(stderr, "error: {}", lifted.error().message);
        return 1;
    }
    taroo::analysis::ProgramFacts facts = taroo::analysis::analyze(*program, *lifted->module);

    if (auto path = flag_value(*args, "--json"))
        if (!write_file(*path, taroo::analysis::to_json(*program, facts))) return 1;
    if (auto path = flag_value(*args, "--dot"))
        if (!write_file(*path, taroo::analysis::callgraph_dot(*program, facts))) return 1;
    if (auto spec = flag_value(*args, "--cfg")) {
        auto colon = spec->find('@');
        if (colon == std::string::npos) return usage();
        auto entry = resolve_address(*image, spec->substr(0, colon));
        const auto *info = entry ? program->function(*entry) : nullptr;
        if (info == nullptr) {
            std::println(stderr, "error: no function {}", spec->substr(0, colon));
            return 1;
        }
        if (!write_file(spec->substr(colon + 1), taroo::analysis::cfg_dot(*info, *image))) return 1;
    }

    std::println("{}: {} functions, {} strings", image->name(), facts.functions.size(),
                 facts.strings.size());
    for (const auto &[entry, f] : facts.functions) {
        std::size_t data_refs = 0;
        for (const auto &x : f.xrefs)
            data_refs += x.kind == taroo::analysis::XrefKind::Read ||
                         x.kind == taroo::analysis::XrefKind::Write ||
                         x.kind == taroo::analysis::XrefKind::Address;
        std::println("  0x{:x} {:<20} insns={:<4} sp_delta={:<4} frame={:<4} callees={} callers={} "
                     "imports={} data_refs={}{}",
                     entry, f.name, f.instructions,
                     f.sp_delta ? std::to_string(*f.sp_delta) : "?", f.frame_bytes,
                     f.callees.size(), facts.callers(entry).size(), f.imports.size(), data_refs,
                     f.noreturn ? " noreturn" : "");
        if (!f.prototype.empty()) {
            std::string abi = "abi ok";
            if (f.helper != taroo::analysis::FunctionFacts::Helper::None) {
                abi = std::format("helper: {}", taroo::analysis::helper_name(f.helper));
            } else if (!f.abi_conforming) {
                abi = "abi:";
                for (const std::string &d : f.abi_deviations) abi += " " + d + ";";
            }
            std::println("      {}   [{}]", f.prototype, abi);
        }
        if (f.signature) {
            const auto &file = taroo::arch::RegisterFile::get(image->arch());
            for (const auto &p : f.signature->params)
                if (p.pointer && !p.fields.empty())
                    std::println("        {} -> {}", file.at(p.reg).name, taroo::analysis::format_fields(p.fields));
        }
    }
    if (!facts.import_prototypes.empty()) std::println("  imports (from {} call-site prototypes):", facts.import_prototypes.size());
    for (const auto &[name, prototype] : facts.import_prototypes)
        std::println("      {}   [{} calls]", prototype, facts.import_signatures.at(name).call_sites);
    for (const auto &s : facts.strings) {
        auto [first, last] = facts.xrefs_to.equal_range(s.address);
        if (first == last) continue;
        std::print("  string 0x{:x} \"{}\" <-", s.address, s.text);
        for (auto it = first; it != last; ++it) std::print(" 0x{:x}", it->second.from);
        std::println("");
    }
    return 0;
}

// ─── differential tests ─────────────────────────────────────────────────────

// Whole functions of a binary against archsem's reference machine: the named
// functions, or the first --limit=<n> seeds.
int cmd_fndifftest(std::span<char *const> raw_args) {
    auto args = parse_file_args(raw_args);
    if (!args) return usage();
    auto image = load_or_report(*args);
    if (!image) return 1;
    taroo::testing::DiffOptions options;
    options.arch = image->arch();
    options.optimize = !has_flag(*args, "--raw");
    options.optimize_ir = has_flag(*args, "--opt");
    options.abi_flags_dead = has_flag(*args, "--abi");
    std::size_t limit = 200;
    for (std::string_view flag : args->flags) {
        if (flag.starts_with("--limit=")) {
            auto parsed = parse_decimal<std::size_t>(flag.substr(8));
            if (!parsed) return usage();
            limit = *parsed;
        }
        if (flag.starts_with("--states=")) {
            auto parsed = parse_decimal<std::size_t>(flag.substr(9));
            if (!parsed) return usage();
            options.states = *parsed;
        }
    }
    std::vector<std::uint64_t> entries;
    if (!args->rest.empty()) {
        // Every name must resolve (a typo must not pass as an empty run), and
        // each function is tested once: two candidates of one entry would
        // share a JIT symbol in one module.
        for (std::string_view name : args->rest) {
            auto address = resolve_address(*image, name);
            if (!address) {
                std::println(stderr, "error: no such address or symbol: {}", name);
                return 1;
            }
            if (std::ranges::find(entries, *address) == entries.end()) entries.push_back(*address);
        }
    } else {
        for (const auto &seed : image->seeds())
            if (entries.size() < limit) entries.push_back(seed.address);
    }
    auto report = taroo::testing::run_function_difftest(options, *image, entries);
    if (!report) {
        std::println(stderr, "error: {}", report.error().message);
        return 1;
    }
    std::print("{}", taroo::testing::format_report(*report));
    return report->failed == 0 ? 0 : 1;
}

// Randomized C differential test of signature recovery, lift_clean, and
// stack promotion against archsem's reference machine.
int cmd_analysis_difftest(std::span<char *const> raw_args) {
    using taroo::testing::TargetAbi;
    taroo::testing::AnalysisDiffOptions options;
    options.cases = 5;
    options.runs_per_function = 4;
    for (std::size_t i = 0; i < raw_args.size(); ++i) {
        std::string_view arg = raw_args[i];
        auto value = [&](std::string_view prefix) -> std::optional<std::string_view> {
            if (arg.starts_with(prefix) && arg.size() > prefix.size() && arg[prefix.size()] == '=')
                return arg.substr(prefix.size() + 1);
            if (arg == prefix && i + 1 < raw_args.size()) return raw_args[++i];
            return std::nullopt;
        };
        if (auto v = value("--seed")) {
            auto parsed = parse_decimal<std::uint64_t>(*v);
            if (!parsed) return usage();
            options.seed = *parsed;
        } else if (auto v = value("--cases")) {
            auto parsed = parse_decimal<std::size_t>(*v);
            if (!parsed || *parsed == 0) return usage();
            options.cases = *parsed;
        } else if (auto v = value("--runs")) {
            auto parsed = parse_decimal<std::size_t>(*v);
            if (!parsed) return usage();
            options.runs_per_function = *parsed;
        } else if (auto v = value("--clang")) {
            options.clang_path = std::string(*v);
        } else if (auto v = value("--lld-dir")) {
            options.lld_dirs.emplace_back(*v);
        } else if (auto v = value("--keep")) {
            options.keep_failures = true;
            options.work_dir = std::string(*v);
        } else if (auto v = value("--target")) {
            options.targets.clear();
            if (*v == "all") {
                options.targets = {TargetAbi::X64SysV, TargetAbi::X64Win64, TargetAbi::AArch64SysV};
            } else if (*v == "x86_64-sysv" || *v == "sysv") {
                options.targets.push_back(TargetAbi::X64SysV);
            } else if (*v == "x86_64-win64" || *v == "win64") {
                options.targets.push_back(TargetAbi::X64Win64);
            } else if (*v == "aarch64-sysv" || *v == "aarch64") {
                options.targets.push_back(TargetAbi::AArch64SysV);
            } else {
                return usage();
            }
        } else if (auto v = value("--opt")) {
            options.opt_levels.clear();
            std::string_view rest = *v;
            while (!rest.empty()) {
                std::size_t comma = rest.find(',');
                std::string_view part = comma == std::string_view::npos ? rest : rest.substr(0, comma);
                auto parsed = parse_decimal<int>(part);
                if (!parsed || *parsed < 0 || *parsed > 3) return usage();
                options.opt_levels.push_back(*parsed);
                if (comma == std::string_view::npos) break;
                rest.remove_prefix(comma + 1);
            }
        } else {
            return usage();
        }
    }
    auto report = taroo::testing::run_analysis_difftest(options);
    if (!report) {
        std::println(stderr, "error: {}", report.error().message);
        return 1;
    }
    std::print("{}", taroo::testing::format_report(*report));
    return (report->signature_mismatches == 0 && report->execution_failed == 0 && report->stack_promo_failed == 0) ? 0
                                                                                                                    : 1;
}

// Single instructions against archsem's reference machine: random encodings
// (--random <n>) or the given hex encodings.
int cmd_difftest(std::span<char *const> raw_args) {
    if (raw_args.empty()) return usage();
    auto arch = taroo::parse_arch(raw_args[0]);
    if (!arch) return usage();
    taroo::testing::DiffOptions options;
    options.arch = *arch;
    std::uint64_t random = 0;
    std::vector<std::vector<std::uint8_t>> fixed;
    for (std::size_t i = 1; i < raw_args.size(); ++i) {
        std::string_view arg = raw_args[i];
        auto next_u64 = [&](std::uint64_t &out) {
            if (i + 1 >= raw_args.size()) return false;
            auto parsed = parse_decimal<std::uint64_t>(raw_args[++i]);
            if (parsed) out = *parsed;
            return parsed.has_value();
        };
        std::uint64_t value = 0;
        if (arg == "--random") {
            if (!next_u64(random)) return usage();
        } else if (arg == "--seed") {
            if (!next_u64(options.seed)) return usage();
        } else if (arg == "--states") {
            if (!next_u64(value)) return usage();
            options.states = value;
        } else if (arg == "--raw") {
            options.optimize = false;
        } else {
            std::vector<std::uint8_t> bytes;
            if (!append_bytes(arg, bytes)) return usage();
            fixed.push_back(std::move(bytes));
        }
    }
    if (random == 0 && fixed.empty()) random = 10000;
    auto source = fixed.empty() ? taroo::testing::random_candidates(*arch, options.seed, random)
                                : taroo::testing::fixed_candidates(std::move(fixed));
    auto report = taroo::testing::run_difftest(options, source);
    if (!report) {
        std::println(stderr, "error: {}", report.error().message);
        return 1;
    }
    std::print("{}", taroo::testing::format_report(*report));
    return report->failed == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char **argv) {
    llvm::sys::PrintStackTraceOnErrorSignal(argv[0]);
    if (argc < 2) return usage();
    std::string_view command = argv[1];
    std::span<char *const> rest(argv + 2, static_cast<std::size_t>(argc - 2));
    if (command == "version") return cmd_version();
    if (command == "disasm") return cmd_disasm(rest);
    if (command == "info") return cmd_info(rest);
    if (command == "cfg") return cmd_cfg(rest);
    if (command == "simplify") return cmd_simplify(rest);
    if (command == "state") return cmd_state(rest);
    if (command == "regcheck") return cmd_regcheck(rest);
    if (command == "lift") return cmd_lift(rest);
    if (command == "difftest") return cmd_difftest(rest);
    if (command == "lift-fn") return cmd_lift_fn(rest);
    if (command == "fndifftest") return cmd_fndifftest(rest);
    if (command == "analysis-difftest") return cmd_analysis_difftest(rest);
    if (command == "optstats") return cmd_optstats(rest);
    if (command == "discover") return cmd_discover(rest);
    if (command == "lift-program") return cmd_lift_program(rest);
    if (command == "lift-clean") return cmd_lift_clean(rest);
    if (command == "cleantest") return cmd_cleantest(rest);
    if (command == "analyze") return cmd_analyze(rest);
    if (command == "vmregion") return cmd_vmregion(rest);
    if (command == "vmlift") return cmd_vmlift(rest);
    if (command == "vmeval") return cmd_vmeval(rest);
    return usage();
}
