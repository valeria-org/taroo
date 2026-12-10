// Interprocedural signature fixpoints: variadic detection, transparent return
// registers, import prototype reconstruction from call sites, parameter /
// return / pointer propagation across calls, and forwarded register tracking.

#include "signature_internal.hpp"

#include "taroo/analysis/program_module.hpp"
#include "taroo/lift/function.hpp"

namespace taroo::analysis::detail {
namespace {

bool is_variadic_callee(const InterproceduralState &s, const std::string &name) {
    if (s.cc == CallingConv::SysV64) {
        auto it = s.al_sites.find(name);
        return it != s.al_sites.end() && it->second.first > 0 && it->second.first == it->second.second;
    }
    return false;
}

bool written(const LocalFacts &facts, std::uint32_t reg) {
    auto it = facts.writes_return.find(reg);
    return it != facts.writes_return.end() && it->second;
}

bool keeps(const InterproceduralState &s, const std::string &name, std::uint32_t reg) {
    auto callee = s.by_name.find(name);
    if (callee == s.by_name.end()) return false;
    auto it = s.transparent.find(callee->second);
    return it != s.transparent.end() && it->second.contains(reg);
}

// A tail call that never returns is no return point.
bool never_returns(const discover::Program &program, const InterproceduralState &s, const std::string &name) {
    if (auto callee = s.by_name.find(name); callee != s.by_name.end())
        return program.functions().at(callee->second).noreturn;
    if (auto imp = parse_import_name(name)) return discover::is_noreturn_import(*imp);
    return false;
}

// A callee that writes a return register itself returns a value there:
// a caller passing on its result returns that, not whatever the other
// return register still holds from before the call.
bool returns_value(const discover::Program &program, const InterproceduralState &s, const std::string &name) {
    auto callee = s.by_name.find(name);
    if (callee == s.by_name.end()) return true; // an import: assumed to
    const LocalFacts &facts = s.local.at(callee->second);
    // A tail call that never returns (__report_gsfailure) passes on no result.
    return written(facts, s.ret) || written(facts, s.fret) ||
           std::ranges::any_of(facts.returns_from, [&](const auto &from) {
               return !std::ranges::all_of(from.second,
                                           [&](const std::string &n) { return never_returns(program, s, n); });
           });
}

// Written at a return point: directly, or before a call that keeps it
// and returns nothing itself (__security_check_cookie).
bool writes_return_reg(const discover::Program &program, const InterproceduralState &s, const LocalFacts &facts,
                       std::uint32_t reg) {
    if (written(facts, reg)) return true;
    auto from = facts.returned_prior.find(reg);
    return from != facts.returned_prior.end() && std::ranges::any_of(from->second, [&](const auto &callee) {
               RegState::Kind kind = callee.second.kind;
               return (kind == RegState::Set || kind == RegState::Dirty) && keeps(s, callee.first, reg) &&
                      !never_returns(program, s, callee.first) && !returns_value(program, s, callee.first);
           });
}

bool flag_of(const std::map<std::uint32_t, bool> &m, std::uint32_t r) {
    auto it = m.find(r);
    return it != m.end() && it->second;
}

std::uint64_t order_of(const std::map<std::uint32_t, std::uint64_t> &m, std::uint32_t r) {
    auto it = m.find(r);
    return it != m.end() ? it->second : std::uint64_t{0};
}

std::optional<std::uint64_t> callee_of(const InterproceduralState &s, const std::string &name) {
    auto it = s.by_name.find(name);
    if (it == s.by_name.end()) return std::nullopt;
    return it->second;
}

std::uint16_t local_return_bits(const discover::Program &program, const InterproceduralState &s,
                                const LocalFacts &facts, std::uint32_t reg) {
    std::uint16_t bits = 0;
    if (auto it = facts.return_bits.find(reg); it != facts.return_bits.end()) bits = std::max(bits, it->second);
    if (auto from = facts.returned_prior.find(reg); from != facts.returned_prior.end())
        for (const auto &[name, prior] : from->second)
            if (prior.kind == RegState::Set && prior.bits != 0 && keeps(s, name, reg) &&
                !never_returns(program, s, name) && !returns_value(program, s, name))
                bits = std::max(bits, prior.bits);
    return bits;
}

// Variadic: the callee's prologue, or (SysV) callers that set al to a
// small count at every call. Also strips variadic save-area spills from
// direct inputs and records the highest stack argument written at call sites.
void detect_variadics(InterproceduralState &s) {
    for (const auto &[entry, facts] : s.local)
        for (const LocalFacts::Call &call : facts.calls) {
            if (call.callee.empty()) continue;
            auto &[sites, with_al] = s.al_sites[call.callee];
            ++sites;
            if (auto rax = call.set.find(s.ret); rax != call.set.end() && rax->second.constant && *rax->second.constant <= 8)
                ++with_al;
        }
    for (auto &[entry, facts] : s.local) {
        s.variadic[entry] = facts.reads_al || facts.spills_home || is_variadic_callee(s, lift::function_name(entry));
        // A variadic function's register save area is not a parameter.
        if (s.variadic[entry])
            for (std::uint32_t reg : facts.only_stack_stored) {
                facts.direct_inputs.erase(reg);
                facts.input_bits.erase(reg);
                facts.input_kind.erase(reg);
            }
    }
    // Variadic callees: the stack arguments their call sites write.
    for (const auto &[caller, facts] : s.local)
        for (const LocalFacts::Call &call : facts.calls) {
            auto callee = s.by_name.find(call.callee);
            if (callee == s.by_name.end() || !s.variadic[callee->second]) continue;
            for (const auto &[offset, bits] : call.stack_args)
                if (offset >= s.first_stack) {
                    std::int64_t &top = s.variadic_top[callee->second];
                    top = std::max(top, offset);
                }
        }
}

// The callees whose `reg` result a caller reads: the last callee before the
// read, or, when that one keeps `reg` (gcc -fipa-ra keeps a value live
// across a local call it knows leaves the register alone), the callee
// called before it.
std::set<std::string> result_readers(const InterproceduralState &s, const std::set<std::string> &used,
                                     const std::map<std::string, std::set<std::string>> &through, std::uint32_t reg) {
    std::set<std::string> out;
    for (const std::string &name : used) {
        if (!keeps(s, name, reg)) {
            out.insert(name);
            continue;
        }
        if (auto prior = through.find(name); prior != through.end())
            for (const std::string &before : prior->second)
                if (!keeps(s, before, reg)) out.insert(before);
    }
    return out;
}

// Return registers a function hands back holding their entry value on
// every path (never written, or only by callees that leave them alone):
// no result, and a caller's value survives the call. Also identifies
// functions whose non-argument integer return register is undefined on
// some return path while written on others.
void compute_transparent_returns(const discover::Program &program, InterproceduralState &s) {
    for (const auto &[entry, facts] : s.local)
        for (std::uint32_t reg : {s.ret, s.fret})
            if (!written(facts, reg)) s.transparent[entry].insert(reg);
    for (bool changed = true; changed;) {
        changed = false;
        for (const auto &[entry, facts] : s.local)
            for (std::uint32_t reg : {s.ret, s.fret}) {
                auto from = facts.returned_prior.find(reg);
                auto tit = s.transparent.find(entry);
                if (tit == s.transparent.end() || !tit->second.contains(reg) || from == facts.returned_prior.end())
                    continue;
                for (const auto &[name, prior] : from->second)
                    if (!never_returns(program, s, name) && (prior.kind != RegState::Clean || !keeps(s, name, reg))) {
                        tit->second.erase(reg);
                        changed = true;
                        break;
                    }
            }
    }
    // An integer result register (not an argument one) that some return
    // point hands back holding its entry value while others write it: code
    // returning a value writes it on every path, so the function returns
    // nothing there (what the others leave is a leftover). Nor does one that
    // passes on such a function's "result".
    if (std::ranges::find(s.args, s.ret) == s.args.end()) {
        for (const auto &[entry, facts] : s.local) {
            auto tit = s.transparent.find(entry);
            const bool is_transparent = tit != s.transparent.end() && tit->second.contains(s.ret);
            if (facts.returns_entry.contains(s.ret) && !is_transparent) s.undefined_result.insert(entry);
        }
        for (bool changed = true; changed;) {
            changed = false;
            for (const auto &[entry, facts] : s.local) {
                auto from = facts.maybe_returns_from.find(s.ret);
                if (s.undefined_result.contains(entry) || from == facts.maybe_returns_from.end()) continue;
                if (std::ranges::any_of(from->second, [&](const std::string &name) {
                        auto callee = s.by_name.find(name);
                        return callee != s.by_name.end() && s.undefined_result.contains(callee->second);
                    })) {
                    s.undefined_result.insert(entry);
                    changed = true;
                }
            }
        }
    }
}

// Seeds per-function parameter and return maps from LocalFacts and direct
// caller return-use evidence before interprocedural fixpoint propagation.
void seed_function_facts(const discover::Program &program, InterproceduralState &s) {
    // Caller evidence: which return register callers actually read after a call.
    std::set<std::uint64_t> called_int;
    std::set<std::uint64_t> called_fp;
    for (const auto &[entry, facts] : s.local) {
        for (const std::string &name : result_readers(s, facts.result_used, facts.result_used_through, s.ret))
            if (auto callee = s.by_name.find(name); callee != s.by_name.end()) called_int.insert(callee->second);
        for (const std::string &name : result_readers(s, facts.fp_result_used, facts.fp_result_used_through, s.fret))
            if (auto callee = s.by_name.find(name); callee != s.by_name.end()) called_fp.insert(callee->second);
    }
    for (const auto &[entry, facts] : s.local) {
        s.stack_params[entry] = facts.stack_params;
        s.params[entry] = facts.direct_inputs;
        s.widths[entry] = facts.input_bits;
        s.kinds[entry] = facts.input_kind;
        s.pointers[entry] = facts.pointers;
        if (s.undefined_result.contains(entry)) continue;
        const bool w_ret = writes_return_reg(program, s, facts, s.ret);
        const bool w_fret = writes_return_reg(program, s, facts, s.fret);
        if (w_ret && w_fret) {
            // Both integer and FP return registers were written. Resolve in
            // order of evidence strength:
            //  1. Caller reads of one return register and not the other.
            //  2. Explicitly Set by this function vs only clobbered (Dirty).
            //  3. Value computed purely for return (no internal consumer) vs
            //     scratch register consumed internally (e.g. cvtsi2sd / fptosi).
            //  4. Latest store order (closer to the return site).
            const bool ci = called_int.contains(entry);
            const bool cf = called_fp.contains(entry);
            const bool s_ret = flag_of(facts.sets_return, s.ret);
            const bool s_fret = flag_of(facts.sets_return, s.fret);
            const bool ro_ret = flag_of(facts.return_only, s.ret);
            const bool ro_fret = flag_of(facts.return_only, s.fret);
            const bool pop_ret = flag_of(facts.return_epilogue_pop, s.ret);
            if (cf && !ci)
                s.returns[entry] = s.fret;
            else if (ci && !cf)
                s.returns[entry] = s.ret;
            else if (s_fret && !s_ret)
                s.returns[entry] = s.fret;
            else if (s_ret && !s_fret)
                s.returns[entry] = s.ret;
            else if (ro_fret && (!ro_ret || pop_ret))
                s.returns[entry] = s.fret;
            else if (ro_ret && !ro_fret)
                s.returns[entry] = s.ret;
            else if (order_of(facts.return_order, s.fret) > order_of(facts.return_order, s.ret))
                s.returns[entry] = s.fret;
            else
                s.returns[entry] = s.ret;
        } else if (w_ret) {
            s.returns[entry] = s.ret;
        } else if (w_fret && (flag_of(facts.sets_return, s.fret) || !facts.returns_from.contains(s.ret))) {
            // The FP register only clobbered (a callee's leftover) while the
            // integer one holds a call's result: that result decides, below.
            s.returns[entry] = s.fret;
        }
    }
    // Callers that read a callee's result: it returns one (integer or FP; a
    // pointer when they dereference the integer result), unless it keeps the
    // register (the caller reads its own value).
    for (const auto &[entry, facts] : s.local) {
        for (const std::string &name : result_readers(s, facts.result_used, facts.result_used_through, s.ret))
            if (auto callee = s.by_name.find(name); callee != s.by_name.end() && !s.returns[callee->second])
                s.returns[callee->second] = s.ret;
        for (const std::string &name : result_readers(s, facts.fp_result_used, facts.fp_result_used_through, s.fret))
            if (auto callee = s.by_name.find(name); callee != s.by_name.end() && !s.returns[callee->second])
                s.returns[callee->second] = s.fret;
        for (const std::string &name : facts.result_pointer)
            if (auto callee = s.by_name.find(name); callee != s.by_name.end() && s.returns[callee->second] == s.ret)
                s.returns_pointer.insert(callee->second);
    }
}

struct ImportEvidence {
    std::size_t sites = 0;
    std::map<std::uint32_t, RegState> regs;          // meet over the sites that set them
    std::map<std::uint32_t, std::size_t> reg_sites;  // sites setting each register
    std::map<std::int64_t, std::uint16_t> stack;
    std::map<std::int64_t, std::size_t> stack_sites;
    bool result_used = false;
    bool result_pointer = false;
};

void add_import_site(ImportEvidence &e, std::uint32_t ret, std::int64_t first_stack,
                     const std::map<std::uint32_t, RegState> &given,
                     const std::map<std::int64_t, std::uint16_t> &stack_args) {
    ++e.sites;
    for (const auto &[reg, state] : given) {
        if (reg == ret) continue;
        auto [it, inserted] = e.regs.try_emplace(reg, state);
        if (!inserted) it->second = it->second.meet(state);
        ++e.reg_sites[reg];
    }
    // Offsets from the SP at the call (after it pushed the return
    // address) are the callee's entry offsets; below the first
    // stack parameter: return address and home space.
    std::int64_t next = first_stack;
    for (const auto &[offset, bits] : stack_args) {
        if (offset < first_stack) continue;
        if (offset != next) break; // contiguous from the first slot
        std::uint16_t &b = e.stack[offset];
        b = std::max(b, bits);
        ++e.stack_sites[offset];
        next += 8;
    }
}

Signature build_import_signature(const InterproceduralState &s, const std::string &name, const ImportEvidence &e) {
    Signature sig;
    sig.cc = s.cc;
    sig.call_sites = e.sites;
    auto param = [&](std::uint32_t reg) {
        Param p = param_of(reg, 64);
        auto it = e.regs.find(reg);
        if (it == e.regs.end()) return p;
        const RegState &state = it->second;
        if (s.vectors.contains(reg)) {
            p.kind = ParamKind::Float;
            p.bits = state.kind == RegState::Set && state.bits == 32 ? 32 : 64;
        } else if (state.kind == RegState::Set) {
            p.pointer = state.pointer;
            p.bits = state.pointer || state.bits > 32 ? 64 : 32;
        }
        return p;
    };
    // A slot is an argument when at least half the call sites set
    // it: a register a caller used as a temporary before one call is
    // not.
    auto often = [&](std::size_t count) { return count * 2 >= e.sites; };
    auto last_set = [&](const std::vector<std::uint32_t> &regs) {
        std::size_t count = 0;
        for (std::size_t i = 0; i < regs.size(); ++i)
            if (auto it = e.reg_sites.find(regs[i]); it != e.reg_sites.end() && often(it->second)) count = i + 1;
        return count;
    };
    std::optional<std::int64_t> last_stack;
    for (const auto &[offset, count] : e.stack_sites)
        if (often(count)) last_stack = std::max(last_stack.value_or(offset), offset);
    auto use_float = [&](std::size_t i) { return e.regs.contains(s.fargs[i]) && !e.regs.contains(s.args[i]); };
    sig.params = layout_params(s.cc, s.args, s.fargs, last_set, use_float, param, last_stack, e.stack);
    if (e.result_used) {
        sig.ret = param_of(s.ret, 64);
        sig.ret->pointer = e.result_pointer;
    }
    sig.variadic = is_variadic_callee(s, name);
    return sig;
}

// Import prototypes from their call sites: the argument registers
// set before the call (positional, up to the last one set at any
// site) and the stack arguments written for it.
void collect_import_signatures(InterproceduralState &s) {
    std::map<std::string, ImportEvidence> evidence;
    // A frameless tail call (`jmp [__imp_X]`) passes on what its own
    // callers set up, stack arguments included: their call sites are the
    // import's.
    std::map<std::uint64_t, std::string> name_at;
    for (const auto &[name, at] : s.by_name) name_at.emplace(at, name);
    std::map<std::string, std::vector<const LocalFacts::Call *>> calls_to;
    for (const auto &[entry, facts] : s.local)
        for (const LocalFacts::Call &call : facts.calls) calls_to[call.callee].push_back(&call);

    for (const auto &[entry, facts] : s.local) {
        for (const LocalFacts::Call &call : facts.calls) {
            if (!parse_import_name(call.callee)) continue;
            ImportEvidence &e = evidence[call.callee];
            std::map<std::uint32_t, RegState> given = call.set;
            if (call.tail)
                for (std::uint32_t reg : call.clean)
                    if (std::ranges::contains(s.args, reg) || std::ranges::contains(s.fargs, reg)) {
                        RegState passed = RegState::of(RegState::Set);
                        passed.bits = 64;
                        passed.fp = std::ranges::contains(s.fargs, reg);
                        given.emplace(reg, passed);
                    }
            const std::vector<const LocalFacts::Call *> *callers = nullptr;
            if (call.tail && call.sp == 0)
                if (auto name = name_at.find(entry); name != name_at.end())
                    if (auto it = calls_to.find(name->second); it != calls_to.end()) callers = &it->second;
            if (callers == nullptr) {
                add_import_site(e, s.ret, s.first_stack, given, call.stack_args);
                continue;
            }
            for (const LocalFacts::Call *site : *callers) {
                std::map<std::uint32_t, RegState> passed = given;
                for (const auto &[reg, state] : site->set)
                    if (call.clean.contains(reg)) passed.insert_or_assign(reg, state);
                std::map<std::int64_t, std::uint16_t> stack = call.stack_args;
                stack.insert(site->stack_args.begin(), site->stack_args.end());
                add_import_site(e, s.ret, s.first_stack, passed, stack);
            }
        }
        for (const std::string &name : facts.result_used)
            if (parse_import_name(name)) evidence[name].result_used = true;
        for (const std::string &name : facts.result_pointer)
            if (parse_import_name(name)) evidence[name].result_pointer = true;
    }
    for (const auto &[name, e] : evidence) s.import_sigs[name] = build_import_signature(s, name, e);
}

// Downward pass-through from caller to tail / pass-through callees, plus
// bidirectional pointer propagation for `return a`.
bool propagate_return_downward(InterproceduralState &s, std::uint64_t entry, const LocalFacts &facts) {
    bool changed = false;
    // Results passed through from a (tail) callee: evidence that
    // the caller returns something (integer, pointer, or FP) holds for
    // the callee.
    if (s.returns[entry] == s.ret || s.returns[entry] == s.fret) {
        const std::uint32_t r = *s.returns[entry];
        if (auto from = facts.returns_from.find(r); from != facts.returns_from.end())
            for (const std::string &name : from->second)
                if (auto callee = callee_of(s, name); callee && !keeps(s, name, r)) {
                    if (!s.returns[*callee]) {
                        s.returns[*callee] = r;
                        changed = true;
                    }
                    if (r == s.ret && s.returns_pointer.contains(entry) && s.returns[*callee] == s.ret &&
                        s.returns_pointer.insert(*callee).second)
                        changed = true;
                }
    }
    // `return a`: a pointer result makes `a` a pointer, and back.
    if (s.returns[entry] == s.ret)
        for (std::uint32_t reg : facts.returned_args) {
            if (!s.params[entry].contains(reg)) continue;
            if (s.returns_pointer.contains(entry) && s.pointers[entry].try_emplace(reg).second) changed = true;
            if (s.pointers[entry].contains(reg) && s.returns_pointer.insert(entry).second) changed = true;
        }
    return changed;
}

// Propagates register, stack, and pointer-field parameters from one call
// target (import or internal callee) up into its caller.
bool propagate_call_args(InterproceduralState &s, std::uint64_t entry, const LocalFacts::Call &call) {
    bool changed = false;
    // An argument register passed on unchanged to an import that
    // takes it (from its other call sites or its later slots).
    if (auto import = s.import_sigs.find(call.callee); import != s.import_sigs.end()) {
        for (const Param &p : import->second.params) {
            if (p.stack_offset) {
                // A stack argument in the caller's own incoming
                // area (`jmp [__imp_X]`): the caller's parameter too.
                if (!call.sp || call.stack_args.contains(*p.stack_offset)) continue;
                const std::int64_t mine = *call.sp + *p.stack_offset;
                if (mine >= s.first_stack && s.stack_params[entry].try_emplace(mine, p.bits).second) changed = true;
                continue;
            }
            if (call.clean.contains(p.reg) && s.params[entry].insert(p.reg).second) {
                s.widths[entry][p.reg] = p.bits;
                if (s.vectors.contains(p.reg)) s.kinds[entry][p.reg] = p.kind;
                changed = true;
            }
        }
    }
    auto callee = s.by_name.find(call.callee);
    if (callee == s.by_name.end()) return changed;
    // A callee's stack parameter in the caller's own incoming
    // argument area (a forwarding stub, a tail call) that the
    // caller did not write: the caller's stack parameter too.
    if (call.sp)
        for (const auto &[offset, bits] : s.stack_params[callee->second]) {
            std::int64_t mine = wrapping_add(*call.sp, offset);
            if (mine < s.first_stack || call.stack_args.contains(offset)) continue;
            if (s.stack_params[entry].try_emplace(mine, bits).second) changed = true;
        }
    for (std::uint32_t reg : s.params[callee->second])
        if (call.clean.contains(reg) && s.params[entry].insert(reg).second) {
            s.widths[entry][reg] = s.widths[callee->second][reg];
            if (auto kind = s.kinds[callee->second].find(reg); kind != s.kinds[callee->second].end())
                s.kinds[entry][reg] = kind->second;
            changed = true;
        }
    // A pointer moved to another argument register (at an
    // offset into it): the callee's accesses, shifted, are ours.
    for (const auto &[reg, state] : call.set) {
        if (!state.copy_of) continue;
        const auto [source, offset] = *state.copy_of;
        auto fields = s.pointers[callee->second].find(reg);
        if (fields == s.pointers[callee->second].end() || !s.params[entry].contains(source) ||
            s.vectors.contains(source))
            continue;
        auto [mine, inserted] = s.pointers[entry].try_emplace(source);
        std::vector<FieldAccess> merged = mine->second;
        for (FieldAccess f : fields->second) {
            f.offset = wrapping_add(f.offset, offset);
            merged.push_back(f);
        }
        merged = normalize_fields(std::move(merged));
        if (inserted || merged != mine->second) {
            mine->second = std::move(merged);
            changed = true;
        }
    }
    // A pointer passed on unchanged: the callee's accesses are
    // accesses through it too.
    for (const auto &[reg, fields] : s.pointers[callee->second]) {
        if (!call.clean.contains(reg) || !s.params[entry].contains(reg)) continue;
        auto [mine, inserted] = s.pointers[entry].try_emplace(reg);
        std::vector<FieldAccess> merged = mine->second;
        merged.insert(merged.end(), fields.begin(), fields.end());
        merged = normalize_fields(std::move(merged));
        if (inserted || merged != mine->second) {
            mine->second = std::move(merged);
            changed = true;
        }
    }
    return changed;
}

// Upward pass-through of return register and return width from (tail) callees.
bool propagate_return_upward(const discover::Program &program, InterproceduralState &s, std::uint64_t entry,
                             const LocalFacts &facts) {
    bool changed = false;
    if (!s.returns[entry] && !s.undefined_result.contains(entry))
        for (std::uint32_t reg : {s.ret, s.fret}) {
            auto from_set = facts.returns_from.find(reg);
            if (from_set == facts.returns_from.end()) continue;
            // Through a callee that keeps the register: what it held
            // before (another call's result).
            std::set<std::string> sources = from_set->second;
            if (auto prior = facts.returned_prior.find(reg); prior != facts.returned_prior.end())
                for (const auto &[name, before] : prior->second)
                    if (before.kind == RegState::CallResult && keeps(s, name, reg)) sources.insert(before.callee);
            for (const std::string &from : sources) {
                auto callee = s.by_name.find(from);
                // Imports are assumed to return an integer.
                std::optional<std::uint32_t> r;
                if (callee == s.by_name.end()) {
                    if (parse_import_name(from) && reg == s.ret) r = s.ret;
                } else {
                    r = s.returns[callee->second];
                }
                if (r && *r == reg) {
                    s.returns[entry] = r;
                    if (callee != s.by_name.end())
                        if (auto w = s.return_widths.find(callee->second); w != s.return_widths.end())
                            s.return_widths[entry] = std::max(s.return_widths[entry], w->second);
                    changed = true;
                    break;
                }
            }
            if (s.returns[entry]) break;
        }
    // Propagate return width (notably f32 vs f64) from pass-through /
    // tail callees once both sides have settled on the return register.
    if (s.returns[entry] && !writes_return_reg(program, s, facts, *s.returns[entry])) {
        const std::uint32_t reg = *s.returns[entry];
        if (auto from_set = facts.returns_from.find(reg); from_set != facts.returns_from.end())
            for (const std::string &from : from_set->second)
                if (auto callee = s.by_name.find(from); callee != s.by_name.end() && s.returns[callee->second] == reg)
                    if (auto w = s.return_widths.find(callee->second); w != s.return_widths.end()) {
                        std::uint16_t &mine = s.return_widths[entry];
                        if (w->second > mine) {
                            mine = w->second;
                            changed = true;
                        }
                    }
    }
    return changed;
}

// Interprocedural fixpoint: parameters forwarded unchanged to callees,
// and return values / widths passed through from (tail) callees.
void propagate_interprocedural(const discover::Program &program, InterproceduralState &s) {
    // Interprocedural return widths (e.g. `f32` propagated through tail calls).
    for (const auto &[entry, facts] : s.local)
        if (s.returns[entry] && writes_return_reg(program, s, facts, *s.returns[entry]))
            if (std::uint16_t bits = local_return_bits(program, s, facts, *s.returns[entry]); bits != 0)
                s.return_widths[entry] = bits;

    for (int round = 0; round < kMaxInterproceduralRounds; ++round) {
        bool changed = false;
        for (const auto &[entry, facts] : s.local) {
            changed |= propagate_return_downward(s, entry, facts);
            for (const LocalFacts::Call &call : facts.calls) changed |= propagate_call_args(s, entry, call);
            changed |= propagate_return_upward(program, s, entry, facts);
        }
        if (!changed) break;
    }
}

// Argument registers passed on unchanged to a callee no one can see (an
// indirect call, a CFG dispatch) — or to a callee that forwards them.
void propagate_forwarded(const discover::Program &program, InterproceduralState &s) {
    const std::set<std::uint64_t> dispatch = dispatch_thunks(program);
    for (bool changed = true; changed;) {
        changed = false;
        for (const auto &[entry, facts] : s.local)
            for (const LocalFacts::Call &call : facts.calls) {
                auto callee = s.by_name.find(call.callee);
                std::set<std::uint32_t> wanted;
                if (call.callee.empty() || (callee != s.by_name.end() && dispatch.contains(callee->second))) {
                    wanted.insert(s.args.begin(), s.args.end());
                    wanted.insert(s.fargs.begin(), s.fargs.end());
                } else if (callee != s.by_name.end()) {
                    wanted = s.forwarded[callee->second];
                }
                for (std::uint32_t reg : wanted)
                    if (call.clean.contains(reg) && !s.params[entry].contains(reg) &&
                        s.forwarded[entry].insert(reg).second)
                        changed = true;
            }
    }
}

} // namespace

void solve_interprocedural(const discover::Program &program, InterproceduralState &state) {
    detect_variadics(state);
    compute_transparent_returns(program, state);
    seed_function_facts(program, state);
    collect_import_signatures(state);
    propagate_interprocedural(program, state);
    propagate_forwarded(program, state);
}

} // namespace taroo::analysis::detail
