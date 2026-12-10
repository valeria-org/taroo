// Differential testing of the clean IR against the state-passing lift (see
// clean_difftest.hpp).
//
// Both lifts of the program get, per candidate function, a trampoline
// `i64 call.<name>(mem, sp, i64 *args)` (add_trampoline) and are JIT-compiled
// separately (make_jit): the clean module against the real C runtime
// routines, the state module against the test runtime (jit_runtime.hpp).
// Imports become stubs returning zero on both sides (stub_declarations);
// the memcpy family runs for real on the clean side and over guest memory on
// the state side (state_model). Each run calls both trampolines with the same
// random arguments (pointer parameters get scratch buffers), maps host
// pointers in the clean result back to guest addresses, and classifies the
// pair as passed, failed or skipped with a reason.
//
// The clean call is isolated (call_guarded): on Windows it runs on a thread
// of its own, elsewhere in a forked child process. A fault ends only that
// thread or child, and a clean call past its timeout is abandoned. The state
// side stops on its own block budget and runs directly.

#include "taroo/testing/clean_difftest.hpp"

#include "taroo/analysis/clean.hpp"
#include "taroo/analysis/emit_c.hpp"
#include "taroo/analysis/program_module.hpp"
#include "taroo/analysis/signature.hpp"
#include "taroo/arch/abi.hpp"
#include "taroo/lift/state.hpp"
#include "taroo/testing/jit_runtime.hpp"

#include <llvm/ExecutionEngine/Orc/LLJIT.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Module.h>
#include <llvm/IRReader/IRReader.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/FileUtilities.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/Program.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/TargetSelect.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <poll.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#endif
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <format>
#include <fstream>
#include <map>
#include <new>
#include <optional>
#include <random>
#include <set>
#include <span>

namespace taroo::testing {

namespace {

// Scratch buffers for pointer parameters.
constexpr std::size_t kScratch = 64 * 1024;
constexpr std::uint64_t kScratchGuest = 0x10000000; // guest address of the first buffer
constexpr std::uint64_t kScratchSlots = 64;         // buffers per run, at most (linking stops short of it)
constexpr unsigned kLinkDepth = 3;
constexpr std::uint64_t kLinked = 4096; // bytes of pointers per linked buffer
// A clean result this close to a scratch buffer is taken as a pointer into
// (or just around) it.
constexpr std::uint64_t kNearestBufferRadius = 0x10000;

// The state side's stack: the top of the stack for the comparison run, the
// top for the re-run that detects results depending on the stack address,
// and the window both stacks lie in (memory the clean side has too).
constexpr std::uint64_t kStackTop = 0x7fff0000;
constexpr std::uint64_t kAltStackTop = 0x6fff0000;
constexpr std::uint64_t kStackLow = 0x6f000000;
constexpr std::uint64_t kStackHigh = 0x80000000;
static_assert(kStackLow < kAltStackTop - 8 && kStackTop <= kStackHigh);

// Blocks the state side may enter per call before it stops by itself.
constexpr std::uint64_t kTickBudget = 20000;
// The clean side runs real native code: a call still running after this is
// abandoned (a loop the random arguments made unbounded).
constexpr unsigned kCleanTimeoutMs = 2000;
// Arguments every failure message prints.
constexpr std::size_t kReportedArgs = 3;
// Failure messages kept, for result mismatches and for clean-only foreign calls.
constexpr std::size_t kMaxFailures = 50;
constexpr std::size_t kMaxForeignCallFailures = 20;

using arch::abi_entry_sp;

// What one clean call leaves behind, written by the clean runtime hooks
// below and by call_guarded. Runs are sequential, so one record serves the
// worker threads. On POSIX it lives in a shared page, because the call runs
// in a forked child.
struct CleanRecord {
    // An indirect call to an address that is no lifted function
    // (CleanOptions::trap_foreign_calls): recorded, not called.
    std::atomic<std::uint64_t> foreign_target{0};
    // The first fault or stop site (CleanOptions::report_stops).
    std::atomic<std::uint64_t> stop{0};
    // The call's result, once it has returned (POSIX child only).
    std::atomic<std::uint64_t> out{0};
    std::atomic<bool> returned{false};
};
static_assert(std::atomic<std::uint64_t>::is_always_lock_free);

CleanRecord &clean_record() {
#if defined(_WIN32)
    static CleanRecord record;
    return record;
#else
    static CleanRecord *record = [] {
        void *page = mmap(nullptr, sizeof(CleanRecord), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
        if (page == MAP_FAILED) std::abort();
        return new (page) CleanRecord;
    }();
    return *record;
#endif
}

void clean_stop(std::uint64_t site) {
    std::uint64_t none = 0;
    clean_record().stop.compare_exchange_strong(none, site == 0 ? ~0ull : site);
}
std::uint64_t foreign_call(std::uint64_t target) {
    clean_record().foreign_target.store(target == 0 ? ~0ull : target);
    return 0;
}

// C runtime routines the clean side calls for real (compiler_support_symbols)
// that the state side runs over guest memory: the guest bytes are copied to
// host buffers and the same host routine runs on them.
constexpr std::array<std::string_view, 6> kModelled{"memset", "memcpy", "memmove", "memcmp", "strlen", "wcslen"};
// Integer arguments __taroo_state_model receives (the most any kModelled
// routine takes).
constexpr unsigned kModelArgs = 3;

// Names of compiler_support_symbols(), built once: the candidate filter asks
// for every function reachable from every candidate.
const std::set<std::string, std::less<>> &support_names() {
    static const std::set<std::string, std::less<>> names = [] {
        std::set<std::string, std::less<>> out;
        for (const auto &[name, address] : compiler_support_symbols()) out.insert(name);
        return out;
    }();
    return names;
}

std::uint64_t state_model(void *mem, std::uint64_t which, std::uint64_t a, std::uint64_t b, std::uint64_t c) {
    JitMemory &m = *static_cast<JitMemory *>(mem);
    // Past what any scratch buffer holds: the clean side faults too.
    constexpr std::uint64_t kLimit = std::uint64_t{1} << 22;
    auto fault = [&] {
        m.faulted = true;
        m.reason = std::format("{}: size out of range", kModelled[which]);
        return std::uint64_t{0};
    };
    // A destination outside the image, the scratch buffers and the stacks
    // (an address made up from an argument): where the clean side faults.
    auto check_destination = [&](std::uint64_t address, std::uint64_t size) {
        if (size == 0 || m.bytes.contains(address)) return;
        std::uint8_t byte = 0;
        const bool mapped = m.image != nullptr && m.image->read(address, {&byte, 1});
        const bool scratch = address >= kScratchGuest && address < kScratchGuest + kScratch * kScratchSlots;
        const bool stack = address >= kStackLow && address < kStackHigh;
        if (!mapped && !scratch && !stack) m.wild = true;
    };
    auto read = [&](std::uint64_t address, std::uint64_t size) {
        std::vector<std::uint8_t> bytes(size);
        for (std::uint64_t i = 0; i < size; ++i) bytes[i] = m.get(address + i);
        return bytes;
    };
    switch (which) {
    case 0: // memset
        if (c > kLimit) return fault();
        check_destination(a, c);
        for (std::uint64_t i = 0; i < c; ++i) m.put(a + i, static_cast<std::uint8_t>(b));
        return a;
    case 1: case 2: { // memcpy, memmove
        if (c > kLimit) return fault();
        std::vector<std::uint8_t> bytes = read(b, c);
        check_destination(a, c);
        for (std::uint64_t i = 0; i < c; ++i) m.put(a + i, bytes[i]);
        return a;
    }
    case 3: { // memcmp
        if (c > kLimit) return fault();
        std::vector<std::uint8_t> x = read(a, c), y = read(b, c);
        return static_cast<std::uint64_t>(static_cast<std::int64_t>(std::memcmp(x.data(), y.data(), c)));
    }
    case 4: case 5: { // strlen, wcslen
        const unsigned unit = which == 4 ? 1 : 2;
        for (std::uint64_t n = 0; n <= kLimit; ++n) {
            std::uint32_t ch = m.get(a + n * unit);
            if (unit == 2) ch |= std::uint32_t{m.get(a + n * unit + 1)} << 8;
            if (ch == 0) return n;
        }
        return fault();
    }
    default: return fault();
    }
}

using Trampoline = std::uint64_t (*)(void *mem, std::uint64_t sp, const std::uint64_t *args);

enum class Outcome { Returned, Faulted, TimedOut };

// Zeroed buffers for pointer parameters, each in pages of its own so a
// write past one faults instead of corrupting the heap.
class ScratchBuffers {
public:
    ScratchBuffers() = default;
    ScratchBuffers(const ScratchBuffers &) = delete;
    ScratchBuffers &operator=(const ScratchBuffers &) = delete;
    ~ScratchBuffers() {
#if defined(_WIN32)
        for (void *block : blocks_) VirtualFree(block, 0, MEM_RELEASE);
#else
        for (void *block : blocks_) std::free(block);
#endif
    }
    // At `at` when that address is free (the state side's guest address
    // for it: pointer values then agree on both sides), else anywhere.
    void *add(std::uint64_t at = 0) {
#if defined(_WIN32)
        void *block = at == 0 ? nullptr
                              : VirtualAlloc(reinterpret_cast<void *>(at), kScratch, MEM_RESERVE | MEM_COMMIT,
                                             PAGE_READWRITE);
        if (block == nullptr) block = VirtualAlloc(nullptr, kScratch, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
        void *block = std::calloc(1, kScratch);
#endif
        blocks_.push_back(block);
        return block;
    }

private:
    std::vector<void *> blocks_;
};

#if defined(_WIN32)
struct GuardedCall {
    Trampoline fn;
    void *mem;
    std::uint64_t sp;
    const std::uint64_t *args;
    std::uint64_t out = 0;
    bool returned = false;
};

// JIT-compiled code has no registered unwind information, so a frame-based
// __except cannot catch its faults; a vectored handler sees them first and
// ends the faulting worker thread instead.
thread_local bool t_worker = false;
// The exception debuggers use to name a thread: informational, not a fault.
constexpr DWORD kSetThreadNameException = 0x406D1388;

long __stdcall worker_fault(EXCEPTION_POINTERS *info) {
    if (!t_worker) return EXCEPTION_CONTINUE_SEARCH;
    DWORD code = info->ExceptionRecord->ExceptionCode;
    if (code == DBG_PRINTEXCEPTION_C || code == kSetThreadNameException) return EXCEPTION_CONTINUE_SEARCH;
    ExitThread(2);
}

unsigned long __stdcall guarded_thread(void *parameter) {
    static const bool installed = AddVectoredExceptionHandler(1, &worker_fault) != nullptr;
    (void)installed;
    t_worker = true;
    auto *call = static_cast<GuardedCall *>(parameter);
    call->out = call->fn(call->mem, call->sp, call->args);
    call->returned = true;
    return 0;
}

// Stack reservations for the worker threads (see call_guarded).
constexpr std::size_t kStateThreadStack = std::size_t{512} << 20;
constexpr std::size_t kCleanThreadStack = std::size_t{64} << 20;

// Calls `fn` on a thread with a large stack; a call still running after the
// timeout (a loop the arguments made unbounded) is abandoned.
// `timeout_ms` 0: wait for it (it must stop by itself).
Outcome call_guarded(Trampoline fn, void *mem, std::uint64_t sp, const std::uint64_t *args, std::uint64_t *out,
                     unsigned timeout_ms) {
    GuardedCall call{fn, mem, sp, args};
    // A thread abandoned on a timeout keeps its stack (TerminateThread does
    // not free it): small for the side that can be abandoned, large for the
    // state lift (big frames, never abandoned).
    std::size_t stack = timeout_ms == 0 ? kStateThreadStack : kCleanThreadStack;
    void *thread = CreateThread(nullptr, stack, &guarded_thread, &call, STACK_SIZE_PARAM_IS_A_RESERVATION, nullptr);
    if (thread == nullptr) return Outcome::Faulted;
    if (WaitForSingleObject(thread, timeout_ms == 0 ? INFINITE : timeout_ms) != 0) {
        TerminateThread(thread, 1);
        // TerminateThread is asynchronous: wait until the thread is gone
        // before `call` and the buffers it may still write go out of scope.
        WaitForSingleObject(thread, INFINITE);
        CloseHandle(thread);
        return Outcome::TimedOut;
    }
    CloseHandle(thread);
    *out = call.out;
    return call.returned ? Outcome::Returned : Outcome::Faulted;
}
#else
// Calls `fn` in a forked child; a child that faults or is still running
// after the timeout is killed. The child shares nothing with this process
// but the CleanRecord page, so only calls whose effects the caller reads
// from there may be isolated: the clean side.
// `timeout_ms` 0: call directly (the state side; it stops by itself and
// records its effects in JitMemory).
Outcome call_guarded(Trampoline fn, void *mem, std::uint64_t sp, const std::uint64_t *args, std::uint64_t *out,
                     unsigned timeout_ms) {
    if (timeout_ms == 0) {
        *out = fn(mem, sp, args);
        return Outcome::Returned;
    }
    CleanRecord &record = clean_record();
    record.returned.store(false);
    // The read end sees end-of-file once the child is gone, however it ends.
    int done[2];
    if (pipe(done) != 0) return Outcome::Faulted;
    std::fflush(nullptr);
    const pid_t child = fork();
    if (child < 0) {
        close(done[0]);
        close(done[1]);
        return Outcome::Faulted;
    }
    if (child == 0) {
        close(done[0]);
        const rlimit no_core{0, 0};
        setrlimit(RLIMIT_CORE, &no_core); // a faulting call is expected, not a crash
        // Nor a reason to print a symbolized stack trace (the host's crash
        // handler, inherited): the fault ends the child at once.
        for (int sig : {SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGTRAP, SIGABRT}) signal(sig, SIG_DFL);
        record.out.store(fn(mem, sp, args));
        record.returned.store(true);
        _exit(0);
    }
    close(done[1]);
    pollfd wait_for{done[0], POLLIN, 0};
    int ready = 0;
    do ready = poll(&wait_for, 1, static_cast<int>(timeout_ms));
    while (ready < 0 && errno == EINTR);
    close(done[0]);
    if (ready == 0) kill(child, SIGKILL);
    int status = 0;
    while (waitpid(child, &status, 0) < 0 && errno == EINTR) {}
    if (ready == 0) return Outcome::TimedOut;
    if (!record.returned.load()) return Outcome::Faulted;
    *out = record.out.load();
    return Outcome::Returned;
}
#endif

// `i64 @call.<name>(ptr mem, i64 sp, ptr args)`: loads the arguments from an
// i64 array (FP ones as bit patterns) and calls `target` with them after the
// `leading` values; FP results come back as bit patterns.
void add_trampoline(llvm::Module &module, llvm::Function *target, std::string_view name, unsigned leading) {
    llvm::LLVMContext &ctx = module.getContext();
    llvm::Type *ptr = llvm::PointerType::getUnqual(ctx);
    llvm::Type *i64 = llvm::Type::getInt64Ty(ctx);
    auto *fn = llvm::Function::Create(llvm::FunctionType::get(i64, {ptr, i64, ptr}, false),
                                      llvm::Function::ExternalLinkage, std::format("call.{}", name), module);
    llvm::IRBuilder<> b(llvm::BasicBlock::Create(ctx, "entry", fn));
    std::vector<llvm::Value *> args;
    if (leading >= 1) args.push_back(fn->getArg(0));
    if (leading >= 2) args.push_back(fn->getArg(1));
    for (unsigned i = leading; i < target->arg_size(); ++i) {
        llvm::Type *type = target->getArg(i)->getType();
        llvm::Value *raw = b.CreateLoad(i64, b.CreateConstGEP1_64(i64, fn->getArg(2), i - leading));
        if (type->isFloatingPointTy())
            args.push_back(b.CreateBitCast(b.CreateTrunc(raw, b.getIntNTy(type->getPrimitiveSizeInBits())), type));
        else if (type->isPointerTy())
            args.push_back(b.CreateIntToPtr(raw, type));
        else
            args.push_back(b.CreateTrunc(raw, type));
    }
    llvm::Value *result = b.CreateCall(target, args);
    llvm::Type *ret = target->getReturnType();
    if (ret->isVoidTy())
        b.CreateRet(b.getInt64(0));
    else if (ret->isFloatingPointTy())
        b.CreateRet(b.CreateZExt(b.CreateBitCast(result, b.getIntNTy(ret->getPrimitiveSizeInBits())), i64));
    else if (ret->isPointerTy())
        b.CreateRet(b.CreatePtrToInt(result, i64));
    else
        b.CreateRet(b.CreateZExt(result, i64));
}

// Declarations nothing defines (imports): stubs returning zero (in the
// state protocol: zero in the result register at `result_offset`, and a
// `ret` popping the `pop` bytes of return address at `sp_offset`).
// `arg_offsets`: the integer argument registers, for the kModelled imports.
void stub_declarations(llvm::Module &module, bool state_protocol, std::uint64_t result_offset = 0,
                       std::uint64_t sp_offset = 0, std::uint64_t pop = 0,
                       const std::vector<std::uint64_t> &arg_offsets = {}) {
    const auto &support = support_names();
    for (llvm::Function &fn : module) {
        if (!fn.isDeclaration() || fn.isIntrinsic() || fn.getName().starts_with("__taroo")) continue;
        if (!state_protocol && support.contains(std::string_view(fn.getName()))) continue; // the real routine
        llvm::IRBuilder<> b(llvm::BasicBlock::Create(fn.getContext(), "entry", &fn));
        if (state_protocol && fn.arg_size() == 2) {
            llvm::StringRef import = fn.getName();
            const auto modelled = import.consume_front("import.") && arg_offsets.size() >= kModelArgs
                                       ? std::ranges::find(kModelled, std::string_view(import))
                                       : kModelled.end();
            llvm::Value *result = b.getInt64(0);
            if (modelled != kModelled.end()) {
                llvm::Type *i64 = b.getInt64Ty();
                llvm::FunctionCallee model = module.getOrInsertFunction(
                    "__taroo_state_model", llvm::FunctionType::get(i64, {b.getPtrTy(), i64, i64, i64, i64}, false));
                std::vector<llvm::Value *> args{fn.getArg(1), b.getInt64(modelled - kModelled.begin())};
                for (unsigned i = 0; i < kModelArgs; ++i)
                    args.push_back(b.CreateLoad(i64, b.CreateConstGEP1_64(b.getInt8Ty(), fn.getArg(0), arg_offsets[i])));
                result = b.CreateCall(model, args);
            }
            b.CreateStore(result, b.CreateConstGEP1_64(b.getInt8Ty(), fn.getArg(0), result_offset));
            if (pop != 0) {
                llvm::Value *sp = b.CreateConstGEP1_64(b.getInt8Ty(), fn.getArg(0), sp_offset);
                b.CreateStore(b.CreateAdd(b.CreateLoad(b.getInt64Ty(), sp), b.getInt64(pop)), sp);
            }
            b.CreateRet(fn.getArg(1));
        }
        else if (fn.getReturnType()->isVoidTy())
            b.CreateRetVoid();
        else
            b.CreateRet(llvm::Constant::getNullValue(fn.getReturnType()));
    }
}

// `runtime`: taroo's runtime ABI (the state lift); else only the compiler
// support routines the module does not define itself (the clean IR).
Result<std::unique_ptr<llvm::orc::LLJIT>> make_jit(std::unique_ptr<llvm::Module> module,
                                                   std::unique_ptr<llvm::LLVMContext> context, bool runtime) {
    auto jit = llvm::orc::LLJITBuilder().create();
    if (!jit) return make_error(ErrorCode::Internal, llvm::toString(jit.takeError()));
    module->setTargetTriple((*jit)->getTargetTriple());
    module->setDataLayout((*jit)->getDataLayout());
    std::set<std::string> defined;
    for (const llvm::Function &fn : *module)
        if (!fn.isDeclaration()) defined.insert(fn.getName().str());
    llvm::Error error = runtime ? define_runtime(**jit) : define_compiler_support(**jit, defined);
    if (error) return make_error(ErrorCode::Internal, llvm::toString(std::move(error)));
    if (auto error = (*jit)->addIRModule(llvm::orc::ThreadSafeModule(std::move(module), std::move(context))))
        return make_error(ErrorCode::Internal, llvm::toString(std::move(error)));
    return std::move(*jit);
}

// Whether `fn`, or a function it reaches through direct calls, is `bad`.
bool reaches(const llvm::Function &fn, const std::function<bool(const llvm::Function &)> &bad,
             std::set<const llvm::Function *> &seen) {
    if (!seen.insert(&fn).second) return false;
    if (bad(fn)) return true;
    for (const llvm::BasicBlock &block : fn)
        for (const llvm::Instruction &inst : block)
            if (const auto *call = llvm::dyn_cast<llvm::CallInst>(&inst))
                if (const llvm::Function *callee = call->getCalledFunction())
                    if (reaches(*callee, bad, seen)) return true;
    return false;
}

// The clean functions that can be called with random arguments on both
// sides: entry and clean name. Counts candidates and skip reasons in `report`.
std::vector<std::pair<std::uint64_t, std::string>> select_candidates(const analysis::CleanProgram &clean,
                                                                     const analysis::ProgramFacts &facts,
                                                                     const CleanDiffOptions &options,
                                                                     CleanDiffReport &report) {
    std::vector<std::pair<std::uint64_t, std::string>> candidates;
    for (std::uint64_t entry : clean.native) {
        if (candidates.size() >= options.max_functions) break;
        const analysis::FunctionFacts &f = facts.functions.at(entry);
        const std::string &name = clean.names.at(entry);
        llvm::Function *fn = clean.module->getFunction(name);
        if (fn == nullptr || f.noreturn) continue;
        ++report.candidates;
        // A variadic body walks as many arguments as its fixed ones say:
        // random arguments would send it past the slots either side holds.
        if (f.signature->variadic) {
            ++report.skipped["variadic"];
            continue;
        }
        if (std::ranges::any_of(f.signature->params,
                                [](const analysis::Param &p) { return p.kind == analysis::ParamKind::Vector; })) {
            ++report.skipped["vector parameter"];
            continue;
        }
        // Imports are stubs returning zero on both sides. Indirect calls go
        // through each side's dispatcher over the lifted functions; a target
        // that is none (see foreign_call) makes that run not comparable.
        // C runtime routines the JIT supplies for real (memcpy, fmod, ...)
        // cannot be stubbed alike on both sides, except the kModelled ones.
        std::set<const llvm::Function *> seen_runtime;
        auto unmodelled_runtime = [](const llvm::Function &g) {
            return g.isDeclaration() && support_names().contains(std::string_view(g.getName())) &&
                   std::ranges::find(kModelled, std::string_view(g.getName())) == kModelled.end();
        };
        if (reaches(*fn, unmodelled_runtime, seen_runtime)) {
            ++report.skipped["calls a C runtime routine"];
            continue;
        }
        candidates.emplace_back(entry, name);
    }
    return candidates;
}

// The state-passing lift of `program`, with a native wrapper and a trampoline
// per candidate and imports stubbed (the kModelled ones run over guest
// memory), JIT-compiled against the test runtime.
Result<std::unique_ptr<llvm::orc::LLJIT>> build_state_jit(
    const discover::Program &program, const analysis::ProgramFacts &facts,
    std::span<const std::pair<std::uint64_t, std::string>> candidates) {
    const image::BinaryImage &image = program.image();
    auto state_context = std::make_unique<llvm::LLVMContext>();
    analysis::ProgramLiftOptions state_options;
    state_options.block_budget = true; // stops by itself; never killed mid-allocation
    auto lifted = analysis::lift_program(*state_context, program, state_options);
    if (!lifted) return std::unexpected(lifted.error());
    for (const auto &[entry, name] : candidates) {
        auto wrapper = analysis::emit_native_wrapper(*lifted->module, entry, *facts.functions.at(entry).signature, name);
        if (!wrapper) return std::unexpected(wrapper.error());
        add_trampoline(*lifted->module, *wrapper, name, 2);
    }
    {
        const arch::RegisterFile &file = arch::RegisterFile::get(image.arch());
        lift::StateLayout layout(*state_context, file);
        const arch::Abi &abi = arch::Abi::get(analysis::default_calling_convention(image));
        std::vector<std::uint64_t> arg_offsets;
        for (std::uint32_t reg : abi.int_args) arg_offsets.push_back(layout.offset_of(reg));
        // x86 pushes the return address; the callee's `ret` pops it.
        stub_declarations(*lifted->module, true, layout.offset_of(abi.int_return),
                          layout.offset_of(abi.stack_pointer),
                          static_cast<std::uint64_t>(arch::return_address_bytes(image.arch())), arg_offsets);
    }
    auto state_jit = make_jit(std::move(lifted->module), std::move(state_context), true);
    if (!state_jit) return std::unexpected(state_jit.error());
    llvm::orc::SymbolMap hook;
    hook[(*state_jit)->mangleAndIntern("__taroo_state_model")] = {llvm::orc::ExecutorAddr::fromPtr(&state_model),
                                                                  llvm::JITSymbolFlags::Exported};
    if (auto error = (*state_jit)->getMainJITDylib().define(llvm::orc::absoluteSymbols(std::move(hook))))
        return make_error(ErrorCode::Internal, llvm::toString(std::move(error)));
    return state_jit;
}

// Where the clean side's host addresses sit in guest memory.
struct HostToGuest {
    const std::uint8_t *image_host = nullptr; // the image global
    std::uint64_t image_size = 0;
    std::uint64_t image_low = 0; // guest address of the image global's first byte
    // Scratch buffer bases: host, guest.
    std::span<const std::pair<std::uint64_t, std::uint64_t>> buffers;
    // JIT-compiled clean function address -> guest entry.
    const std::map<std::uint64_t, std::uint64_t> *native_entry = nullptr;
};

// The clean side's result as the state side would have it: a host address
// inside the image global, in (or just around) a scratch buffer, or of a
// clean function becomes the matching guest address. Other values pass.
std::uint64_t clean_result_as_guest(std::uint64_t value, const HostToGuest &map) {
    // Inside the image global: the guest address at the same offset.
    const auto host = reinterpret_cast<std::uint64_t>(map.image_host);
    if (map.image_host != nullptr && value >= host && value - host < map.image_size)
        value = value - host + map.image_low;
    // Near a scratch buffer: the guest address at the same offset from the
    // nearest one.
    std::optional<std::pair<std::uint64_t, std::uint64_t>> nearest;
    std::uint64_t best = ~0ull;
    for (const auto &[buffer, guest] : map.buffers) {
        const std::uint64_t distance =
            value >= buffer ? (value - buffer >= kScratch ? value - buffer - (kScratch - 1) : 0) : buffer - value;
        if (distance < best && distance < kNearestBufferRadius) {
            best = distance;
            nearest = std::pair{buffer, guest};
        }
    }
    if (nearest) value = value - nearest->first + nearest->second;
    if (auto it = map.native_entry->find(value); it != map.native_entry->end()) value = it->second;
    return value;
}

} // namespace

// `clean` translated to C (analysis::emit_c), compiled back to LLVM IR by
// clang, in `context`.
Result<std::unique_ptr<llvm::Module>> through_c(const llvm::Module &clean, llvm::LLVMContext &context,
                                                const CleanDiffOptions &options) {
    auto source = analysis::emit_c(clean);
    if (!source) return std::unexpected(source.error());
    if (!options.keep_c.empty()) {
        std::ofstream kept(options.keep_c, std::ios::binary);
        kept << *source;
    }
    llvm::SmallString<128> c_path, ir_path, err_path;
    for (auto [path, suffix] : {std::pair{&c_path, "c"}, {&ir_path, "ll"}, {&err_path, "txt"}})
        if (std::error_code ec = llvm::sys::fs::createTemporaryFile("taroo-clean", suffix, *path))
            return make_error(ErrorCode::Internal, "temporary file: " + ec.message());
    llvm::FileRemover remove_c(c_path), remove_ir(ir_path), remove_err(err_path);
    {
        std::ofstream out(c_path.c_str(), std::ios::binary);
        out << *source;
        if (!out) return make_error(ErrorCode::Internal, "cannot write " + std::string(c_path));
    }
    std::string exe = options.clang_path;
    if (exe.empty()) {
        auto found = llvm::sys::findProgramByName("clang");
        if (!found) return make_error(ErrorCode::Internal, "could not find clang on PATH");
        exe = *found;
    }
    // -ffp-contract=off: the IR's own floating-point operations, unfused.
    // -fno-builtin: imports named like C library routines are only imports.
    const std::vector<llvm::StringRef> argv = {exe, "-std=c23", "-O2", "-ffp-contract=off", "-fno-builtin",
                                               "-S", "-emit-llvm", "-o", ir_path, c_path};
    std::optional<llvm::StringRef> redirects[3] = {std::nullopt, llvm::StringRef(err_path),
                                                   llvm::StringRef(err_path)};
    std::string exec_error;
    const int rc = llvm::sys::ExecuteAndWait(exe, argv, std::nullopt, redirects, 0, 0, &exec_error);
    if (rc != 0) {
        std::string text;
        if (auto buffer = llvm::MemoryBuffer::getFile(err_path)) text = (*buffer)->getBuffer().substr(0, 2000).str();
        return make_error(ErrorCode::Internal, std::format("clang failed on the C (rc={}): {}{}", rc, exec_error, text));
    }
    llvm::SMDiagnostic diagnostic;
    std::unique_ptr<llvm::Module> module = llvm::parseIRFile(ir_path, diagnostic, context);
    if (!module) return make_error(ErrorCode::Internal, "clang's IR: " + diagnostic.getMessage().str());
    return module;
}

Result<CleanDiffReport> run_clean_difftest(const discover::Program &program, const analysis::ProgramFacts &facts,
                                           const CleanDiffOptions &options) {
    static bool initialized = [] {
        llvm::InitializeNativeTarget();
        llvm::InitializeNativeTargetAsmPrinter();
        // Clean Win64 output calls foreign code through module inline asm.
        llvm::InitializeNativeTargetAsmParser();
        return true;
    }();
    (void)initialized;
    const image::BinaryImage &image = program.image();
    CleanDiffReport report;

    // The clean module, and its functions that qualify.
    auto clean_context = std::make_unique<llvm::LLVMContext>();
    analysis::CleanOptions clean_options;
    clean_options.trap_foreign_calls = true;
    clean_options.report_stops = true;
    auto clean = analysis::lift_clean(*clean_context, program, facts, clean_options);
    if (!clean) return std::unexpected(clean.error());
    if (options.through_c) {
        auto c_context = std::make_unique<llvm::LLVMContext>();
        auto compiled = through_c(*clean->module, *c_context, options);
        if (!compiled) return std::unexpected(compiled.error());
        clean->module = std::move(*compiled); // the old module goes before its context
        clean_context = std::move(c_context);
    }
    llvm::Module &clean_module = *clean->module;
    std::vector<std::pair<std::uint64_t, std::string>> candidates =
        select_candidates(*clean, facts, options, report);
    if (candidates.empty()) return report;

    // Trampolines, and the image global kept reachable by name.
    // The clean functions also take one argument per forwarded register, so
    // their trampolines load more slots than the signature has parameters.
    std::map<std::string, std::size_t> clean_arg_count;
    for (const auto &[entry, name] : candidates) {
        llvm::Function *target = clean_module.getFunction(name);
        clean_arg_count[name] = target->arg_size();
        add_trampoline(clean_module, target, name, 0);
    }
    llvm::GlobalVariable *image_global = clean_module.getGlobalVariable("image", true);
    std::uint64_t image_size = 0;
    // Restored before each call (unless the optimizer proved it read-only);
    // results pointing into it are compared as the guest addresses they are.
    bool writable_image = image_global != nullptr && !image_global->isConstant();
    if (image_global != nullptr) {
        image_global->setLinkage(llvm::GlobalValue::ExternalLinkage);
        image_global->setName("taroo.image");
        image_size = clean_module.getDataLayout().getTypeAllocSize(image_global->getValueType());
    }
    stub_declarations(clean_module, false);
    auto clean_jit = make_jit(std::move(clean->module), std::move(clean_context), false);
    if (!clean_jit) return std::unexpected(clean_jit.error());
    {
        llvm::orc::SymbolMap hook;
        hook[(*clean_jit)->mangleAndIntern("__taroo_foreign_call")] = {
            llvm::orc::ExecutorAddr::fromPtr(&foreign_call), llvm::JITSymbolFlags::Exported};
        hook[(*clean_jit)->mangleAndIntern("__taroo_test_stop")] = {
            llvm::orc::ExecutorAddr::fromPtr(&clean_stop), llvm::JITSymbolFlags::Exported};
        if (auto error = (*clean_jit)->getMainJITDylib().define(llvm::orc::absoluteSymbols(std::move(hook))))
            return make_error(ErrorCode::Internal, llvm::toString(std::move(error)));
    }

    // The state-passing lift with native wrappers for the same functions.
    auto state_jit = build_state_jit(program, facts, candidates);
    if (!state_jit) return std::unexpected(state_jit.error());

    // Native function addresses (a function pointer returned) → guest entry.
    std::map<std::uint64_t, std::uint64_t> native_entry;
    for (const auto &[entry, name] : clean->names)
        if (auto symbol = (*clean_jit)->lookup(name))
            native_entry[symbol->getValue()] = entry;
        else
            llvm::consumeError(symbol.takeError());
    std::uint64_t image_low = ~0ull;
    for (const image::Segment &segment : image.segments())
        if (segment.size != 0) image_low = std::min(image_low, segment.address);
    std::vector<std::uint8_t> image_bytes;
    std::uint8_t *image_host = nullptr;
    if (image_size != 0)
        if (auto symbol = (*clean_jit)->lookup("taroo.image")) {
            image_host = symbol->toPtr<std::uint8_t *>();
            if (writable_image) image_bytes.assign(image_host, image_host + image_size);
        }

    std::mt19937_64 rng(options.seed);
    auto random_arg = [&](unsigned run) -> std::uint64_t {
        switch ((rng() + run) % 5) {
        case 0: return 0;
        case 1: return rng() % 16;
        case 2: return static_cast<std::uint64_t>(-static_cast<std::int64_t>(rng() % 16 + 1));
        case 3: return rng() % 1000;
        default: return rng() & 0xffffffff;
        }
    };
    for (const auto &[entry, name] : candidates) {
        auto clean_symbol = (*clean_jit)->lookup(std::format("call.{}", name));
        auto state_symbol = (*state_jit)->lookup(std::format("call.{}", name));
        if (!clean_symbol || !state_symbol) {
            if (!clean_symbol) llvm::consumeError(clean_symbol.takeError());
            if (!state_symbol) llvm::consumeError(state_symbol.takeError());
            ++report.skipped["jit lookup"];
            continue;
        }
        const analysis::Signature &sig = *facts.functions.at(entry).signature;
        const std::size_t pointer_params = static_cast<std::size_t>(
            std::count_if(sig.params.begin(), sig.params.end(), [](const analysis::Param &p) { return p.pointer; }));
        if (pointer_params > kScratchSlots) {
            ++report.skipped["too many pointer parameters"];
            continue;
        }
        std::uint64_t mask = ~0ull;
        if (sig.ret && sig.ret->bits < 64) mask = (1ull << sig.ret->bits) - 1;
        for (unsigned run = 0; run < options.runs; ++run) {
            // Pointer parameters: a buffer each (host memory on the clean
            // side, guest memory on the state side, at the same address when
            // the host has it free). Zeroed in the first half of the runs; in
            // the second, its first 4 KiB hold pointers to a child buffer,
            // kLinkDepth levels deep (pointer fields to follow, not nulls).
            // Linking stops while kScratchSlots still has room for the
            // remaining pointer parameters' own buffers.
            // One i64 slot per argument either trampoline loads (the clean
            // one also loads the forwarded registers, left zero), and at
            // least the ones the failure messages print.
            const std::size_t slots = std::max({clean_arg_count.at(name), sig.params.size(), kReportedArgs});
            std::vector<std::uint64_t> args(slots), state_args(slots);
            ScratchBuffers buffers;
            std::vector<std::pair<std::uint64_t, std::uint64_t>> host_to_guest; // buffer base pairs
            std::vector<std::pair<std::uint64_t, std::uint64_t>> guest_qwords;  // preset guest memory
            unsigned slot = 0;
            auto buffer = [&] {
                const std::uint64_t guest = kScratchGuest + kScratch * slot++;
                const auto host = reinterpret_cast<std::uint64_t>(buffers.add(guest));
                host_to_guest.emplace_back(host, guest);
                return std::pair{host, guest};
            };
            const bool linked = run >= options.runs / 2;
            std::size_t pointers_left = pointer_params;
            for (std::size_t i = 0; i < sig.params.size(); ++i) {
                const analysis::Param &p = sig.params[i];
                if (p.pointer) {
                    --pointers_left;
                    auto [host, guest] = buffer();
                    args[i] = host;
                    state_args[i] = guest;
                    for (unsigned depth = 0;
                         linked && host == guest && depth < kLinkDepth && slot + pointers_left < kScratchSlots;
                         ++depth) {
                        auto [child_host, child_guest] = buffer();
                        if (child_host != child_guest) break;
                        for (std::uint64_t offset = 0; offset < kLinked; offset += 8) {
                            *reinterpret_cast<std::uint64_t *>(host + offset) = child_host;
                            guest_qwords.emplace_back(guest + offset, child_guest);
                        }
                        host = child_host;
                        guest = child_guest;
                    }
                    continue;
                }
                if (p.kind == analysis::ParamKind::Float)
                    args[i] = p.bits == 32 ? std::bit_cast<std::uint32_t>(static_cast<float>(random_arg(run) % 100) / 4)
                                           : std::bit_cast<std::uint64_t>(static_cast<double>(random_arg(run) % 100) / 4);
                else
                    args[i] = random_arg(run);
                state_args[i] = args[i];
            }
            if (!image_bytes.empty()) std::memcpy(image_host, image_bytes.data(), image_bytes.size());
            std::uint64_t clean_out = 0, state_out = 0;
            auto preset = [&](JitMemory &m) {
                for (const auto &[host, guest] : host_to_guest) m.zeros.emplace_back(guest, guest + kScratch);
                for (const auto &[address, value] : guest_qwords)
                    for (unsigned b = 0; b < 8; ++b) m.bytes[address + b] = static_cast<std::uint8_t>(value >> (8 * b));
            };
            JitMemory memory;
            memory.attach(image);
            preset(memory);
            memory.ticks_left = kTickBudget;
            const std::uint64_t entry_sp = abi_entry_sp(image.arch(), kStackTop);
            // The state side first: it stops on its block budget, and a run
            // that used it up is skipped below anyway, so the clean side
            // need not spend its timeout on the same loop.
            Outcome state_run =
                call_guarded(state_symbol->toPtr<Trampoline>(), &memory, entry_sp, state_args.data(), &state_out, 0);
            if (state_run == Outcome::Returned && memory.budget_out) {
                ++report.skipped["block budget"];
                continue;
            }
            // The clean side allocates nothing, so abandoning it after a
            // timeout leaks only its thread's stack.
            clean_record().foreign_target.store(0);
            clean_record().stop.store(0);
            Outcome clean_run = call_guarded(clean_symbol->toPtr<Trampoline>(), nullptr, 0, args.data(), &clean_out,
                                             kCleanTimeoutMs);
            const std::uint64_t foreign = clean_record().foreign_target.load();
            const std::uint64_t clean_stop_site = clean_record().stop.load();
            if (clean_run == Outcome::TimedOut || state_run == Outcome::TimedOut) {
                // A call that loops on these arguments likely loops on others
                // too, each costing a timeout and a leaked thread stack: stop
                // testing this function.
                ++report.skipped["timed out"];
                break;
            }
            bool clean_ok = clean_run == Outcome::Returned, state_ok = state_run == Outcome::Returned;
            // The state lift stopping (a noreturn call returned, a failed
            // cookie check) where the clean side faulted: neither finished.
            // Both stopping (a noreturn call that returned, #DE, ...): at the
            // same place, or the two disagree.
            // (Reads of memory nothing wrote do not matter when both stop at
            // the same place; when they do not, they may be why.)
            if (!clean_ok && clean_stop_site != 0 && state_ok && (memory.faulted || memory.stopped) &&
                memory.stop_site && !memory.unresolved && !memory.opaque) {
                if (*memory.stop_site == clean_stop_site) {
                    ++report.compared;
                    ++report.passed;
                } else if (memory.wild) {
                    ++report.skipped["argument used as an address"];
                } else {
                    ++report.compared;
                    ++report.failed;
                    if (report.failures.size() < kMaxFailures)
                        report.failures.push_back(std::format("{}({:#x}, {:#x}, {:#x}): clean stops at {:#x}, state at {:#x} ({})",
                                                              name, args[0], args[1], args[2], clean_stop_site,
                                                              *memory.stop_site, memory.reason));
                }
                continue;
            }
            if (!clean_ok && (!state_ok || memory.faulted || memory.stopped)) {
                ++report.skipped["faults on both sides"];
                continue;
            }
            // A result that follows the stack pointer (a frame address, a
            // cookie mixed with it) differs between the two stacks by design.
            if (state_run == Outcome::Returned && !memory.budget_out) {
                JitMemory again;
                again.attach(image);
                preset(again);
                again.ticks_left = kTickBudget;
                std::uint64_t moved = 0;
                // Same ABI alignment as the first run, so only the stack's
                // address changes; a re-run that did not finish cleanly says
                // nothing about stack dependence.
                const std::uint64_t alt_sp = abi_entry_sp(image.arch(), kAltStackTop);
                if (call_guarded(state_symbol->toPtr<Trampoline>(), &again, alt_sp, state_args.data(), &moved, 0) ==
                        Outcome::Returned &&
                    !again.budget_out && !again.faulted && !again.stopped && !again.opaque && !again.unresolved &&
                    (moved & mask) != (state_out & mask)) {
                    ++report.skipped["result depends on the stack address"];
                    continue;
                }
            }
            if (memory.budget_out) {
                ++report.skipped["block budget"];
                continue;
            }
            if (memory.unresolved) {
                const std::uint64_t t = *memory.unresolved;
                const bool inside = std::ranges::any_of(image.segments(), [&](const image::Segment &s) {
                    return t >= s.address && t - s.address < s.size;
                });
                ++report.skipped[std::format("indirect call to no lifted function ({})",
                                             t == 0 ? "null" : inside ? "in the image" : "outside the image")];
                continue;
            }
            if (memory.opaque || memory.faulted || memory.stopped) {
                ++report.skipped[std::format("{} in the state lift ({})",
                                             memory.opaque ? "opaque" : memory.faulted ? "fault" : "stop", memory.reason)];
                continue;
            }
            // The state side reached every target it called: the clean side
            // calling one that is no lifted function is a divergence.
            if (foreign != 0) {
                if (memory.wild) {
                    ++report.skipped["argument used as an address"];
                    continue;
                }
                ++report.compared;
                ++report.failed;
                if (report.failures.size() < kMaxForeignCallFailures)
                    report.failures.push_back(std::format("{}({:#x}, {:#x}): indirect call to {:#x} only on the clean side (clean {}, state {} {:#x})",
                                                          name, args[0], args[1], foreign, clean_ok ? "returned" : "faulted",
                                                          state_ok ? "returned" : "faulted", state_out));
                continue;
            }
            // Only the clean side faulted, and the state side read memory
            // nothing wrote: an argument used as an address.
            if (!clean_ok && state_ok && memory.wild) {
                ++report.skipped["argument used as an address"];
                continue;
            }
            ++report.compared;
            clean_out = clean_result_as_guest(clean_out, {.image_host = image_host,
                                                          .image_size = image_size,
                                                          .image_low = image_low,
                                                          .buffers = host_to_guest,
                                                          .native_entry = &native_entry});
            if (clean_ok && state_ok && (clean_out & mask) == (state_out & mask)) {
                ++report.passed;
                continue;
            }
            ++report.failed;
            if (report.failures.size() < kMaxFailures)
                report.failures.push_back(std::format("{}({:#x}, {:#x}, {:#x}): clean {} {:#x}, state {} {:#x}", name,
                                                      args[0], args[1], args[2], clean_ok ? "returned" : "faulted",
                                                      clean_out & mask, state_ok ? "returned" : "faulted",
                                                      state_out & mask));
        }
    }
    return report;
}

std::string format_report(const CleanDiffReport &report) {
    std::string out = std::format("{} candidates, {} runs compared: {} passed, {} failed\n", report.candidates,
                                  report.compared, report.passed, report.failed);
    if (!report.skipped.empty()) out += "skipped:\n";
    for (const auto &[why, count] : report.skipped) out += std::format("  {:6}  {}\n", count, why);
    for (const std::string &failure : report.failures) out += "FAIL " + failure + "\n";
    return out;
}

} // namespace taroo::testing
