"""Build a searchable coverage/timing report from a whole-corpus census."""
import argparse
from collections import Counter
import csv
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import time
from check_block_semantics import RowExpressionResolver


def read_shared(path):
    """Permit the sweep writer to atomically replace a Windows snapshot."""
    if os.name != "nt":
        return Path(path).read_bytes()
    import msvcrt
    from ctypes import wintypes
    create_file = ctypes.WinDLL("kernel32", use_last_error=True).CreateFileW
    create_file.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                           wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create_file.restype = wintypes.HANDLE
    handle = create_file(str(Path(path).resolve()), 0x80000000, 7, None, 3, 0x80, None)
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    with os.fdopen(fd, "rb") as source:
        return source.read()


def recovery_details(row):
    """Add evidence from saved exports without changing the raw measurements."""
    result = dict(row)
    if row.get("reason") == "other_incomplete" and any("nothing decodes" in message for message in row.get("unresolved", [])):
        result["reason"] = "undecodable_control_target"
    if "recovery" not in row["stages"]: return result
    prefix = Path(row["stages"]["recovery"]["log"]).with_suffix("")
    graph = Path(str(prefix) + ".cfg.json")
    if graph.exists():
        try:
            data = json.loads(graph.read_text())
            result["bytecode_nodes"] = sum(n["kind"] == "bytecode" for n in data["instructions"])
            result["vm_dispatch_observed"] = result["bytecode_nodes"] > 0
        except json.JSONDecodeError as error:
            result["partial_cfg_export"] = str(error)
    cutoff = row["stages"]["recovery"]["cutoff"]
    if cutoff and row["status"] == "driver_or_export_error":
        # Killing a process can interrupt a buffered JSON write. Preserve that
        # diagnostic, but classify the resource cutoff rather than a parser
        # failure as the reason this case did not complete.
        result["raw_status"] = row["status"]
        result["raw_reason"] = row.get("reason")
        result["status"] = "recovery_timeout"
        result["reason"] = "recovery_" + cutoff + "_limit"
    if row["status"] == "semantics_incomplete":
        blocks = Path(str(prefix) + ".blocks.jsonl")
        gaps, opaque = [], 0
        if blocks.exists():
            for line in blocks.read_text().splitlines():
                record = json.loads(line)
                resolver = RowExpressionResolver(record["semantics"])
                for outcome in record["semantics"]["outcomes"]:
                    gaps.extend(outcome["gaps"])
                    for effect in outcome["effects"]:
                        value = resolver.resolve_data(effect["value"])
                        opaque += value is None or not value["exact"]
        result["semantic_gaps"] = sorted(set(gaps))
        result["opaque_effects"] = opaque
        if row.get("reason") == "other_incomplete" and opaque: result["reason"] = "opaque_value_expressions"
    return result


def fingerprint(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def percentile(values, fraction):
    if not values: return None
    values = sorted(values)
    position = (len(values) - 1) * fraction
    low = int(position)
    return values[low] + (values[min(low + 1, len(values) - 1)] - values[low]) * (position - low)


def timings(rows):
    def stats(values):
        return dict(n=len(values), median=percentile(values, .5), p95=percentile(values, .95), maximum=max(values) if values else None, total=sum(values))
    stages = [r["stages"]["recovery"] for r in rows if "recovery" in r["stages"]]
    complete = [s for s in stages if not s["cutoff"]]
    successful = [r["stages"]["recovery"] for r in rows if r["semantics_complete"]]
    virtualized = [r["stages"]["recovery"] for r in rows if r["semantics_complete"] and r.get("vm_dispatch_observed")]
    return dict(recovery_wall_uncensored=stats([s["wall_seconds"] for s in complete]),
                recovery_internal_wall_uncensored=stats([r["recovery_timing"]["total_seconds"] for r in rows if "recovery_timing" in r and not r["stages"]["recovery"]["cutoff"]]),
                recovery_cpu_uncensored=stats([s["cpu_seconds"] for s in complete if s["cpu_seconds"] is not None]),
                successful_recovery_wall=stats([s["wall_seconds"] for s in successful]),
                successful_recovery_cpu=stats([s["cpu_seconds"] for s in successful if s["cpu_seconds"] is not None]),
                successful_vm_recovery_wall=stats([s["wall_seconds"] for s in virtualized]),
                successful_vm_recovery_cpu=stats([s["cpu_seconds"] for s in virtualized if s["cpu_seconds"] is not None]),
                successful_cfg_wall=stats([r["recovery_timing"]["cfg_seconds"] for r in rows if r["semantics_complete"] and "recovery_timing" in r]),
                successful_semantics_wall=stats([r["recovery_timing"]["semantics_seconds"] for r in rows if r["semantics_complete"] and "recovery_timing" in r]),
                successful_postprocess_wall=stats([sum(s["wall_seconds"] for name, s in r["stages"].items() if name != "recovery") for r in rows if r["return_candidate"]]),
                recovery_cutoffs=dict(Counter(s["cutoff"] for s in stages if s["cutoff"])))


def create(source, output, proof_index):
    snapshot = read_shared(source)
    report = json.loads(snapshot)
    rows = [recovery_details(row) for row in report["cases"]]
    proofs = {}
    if proof_index:
        index = json.loads(proof_index.read_text())
        for item in index["functions"]:
            p = item["proof"]
            if fingerprint(p["path"])["sha256"] != p["sha256"]: raise ValueError("changed ABI proof")
            proof = json.loads(Path(p["path"]).read_text())
            if proof["status"] != "proved-under-recovery-preconditions" or proof["symbol_binding"]["image"]["sha256"] != report["image"]["sha256"]:
                raise ValueError("ABI proof does not match swept image")
            if fingerprint(item["ir"]["path"])["sha256"] != item["ir"]["sha256"]: raise ValueError("changed proved IR")
            proofs[item["name"]] = item
    groups = []
    for group in sorted({r["group"] for r in rows}):
        members = [r for r in rows if r["group"] == group]
        groups.append(dict(group=group, cases=len(members), finished=sum(r["status"] not in ("pending", "running") for r in members),
            cfg=sum(r["cfg_complete"] for r in members), semantics=sum(r["semantics_complete"] for r in members),
            memory_traces=sum(r["memory_trace_complete"] for r in members), llvm=sum(r["llvm_verified"] for r in members),
            return_candidates=sum(r["return_candidate"] for r in members), existing_abi_proofs=sum(r["name"] in proofs for r in members),
            cfg_complete_with_vm_dispatch=sum(r["cfg_complete"] and r.get("vm_dispatch_observed", False) for r in members),
            cutoffs=sum(any(s["cutoff"] for s in r["stages"].values()) for r in members), timings=timings(members)))
    summary = dict(schema="taroo.vmcorpus_coverage_summary.v1", status=report["status"],
        source=dict(path=str(source.resolve()), sha256=hashlib.sha256(snapshot).hexdigest()),
        image=report["image"], configuration=report["configuration"], machine=report["machine"],
        cases=len(rows), finished=report["completed_cases"], elapsed_wall_seconds=report["elapsed_wall_seconds"],
        coverage=report["coverage"], existing_abi_proofs=len(proofs), proof_names=sorted(proofs),
        cfg_complete_with_vm_dispatch=sum(r["cfg_complete"] and r.get("vm_dispatch_observed", False) for r in rows),
        cfg_complete_without_vm_dispatch=sum(r["cfg_complete"] and r.get("vm_dispatch_observed") is False for r in rows),
        semantics_complete_with_vm_dispatch=sum(r["semantics_complete"] and r.get("vm_dispatch_observed", False) for r in rows),
        proof_scope="Existing independently timed certificates under fixed recovery preconditions; not new proofs of the sweep candidates.",
        groups=groups, timings=timings(rows), statuses=dict(Counter(r["status"] for r in rows)),
        reasons=dict(Counter(r.get("reason", "") for r in rows if r.get("reason"))),
        internal_analysis_budget_stops=sum(r.get("reason") == "analysis_budget" for r in rows),
        total_child_cpu_seconds=sum(r.get("total_cpu_seconds") or 0 for r in rows), methodology=report["methodology"] +
            ["External wall timings include up to 100ms exit-observation granularity per process; internal recovery timers and CPU timings are also retained.",
             "Single measurements on a shared workstation; background load is uncontrolled, and percentiles summarize different functions, not repeated trials."],
        slowest_uncensored=sorted([dict(name=r["name"], status=r["status"], wall_seconds=r["recovery_wall_seconds"], cpu_seconds=r["recovery_cpu_seconds"])
                                  for r in rows if "recovery" in r["stages"] and not r["stages"]["recovery"]["cutoff"]],
                                 key=lambda r:r["wall_seconds"], reverse=True)[:15])
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output / "raw-results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    columns = ["name", "group", "requested_level", "status", "reason", "cfg_complete", "semantics_complete", "memory_trace_complete", "llvm_verified", "return_candidate", "existing_abi_proof", "vm_dispatch_observed", "bytecode_nodes", "recovery_wall_seconds", "recovery_cpu_seconds", "cfg_seconds", "semantics_seconds", "postprocess_wall_seconds", "total_wall_seconds", "total_cpu_seconds", "blocks", "instructions", "outcomes", "clean_instructions", "clean_loads", "clean_stores", "opaque_effects", "semantic_gaps", "unresolved", "raw_reason"]
    enriched = []
    for row in rows:
        row = dict(row, existing_abi_proof=row["name"] in proofs)
        row.update({key:row.get("recovery_timing", {}).get(key) for key in ("cfg_seconds", "semantics_seconds")})
        row["postprocess_wall_seconds"] = sum(v["wall_seconds"] for k, v in row["stages"].items() if k != "recovery")
        if row["return_candidate"]:
            log = Path(row["stages"]["clean_return"]["log"]).read_text(errors="replace")
            match = re.search(re.escape(row["name"]) + r": (\d+) instructions, (\d+) blocks, (\d+) loads, (\d+) stores", log)
            if match: row.update(clean_instructions=int(match[1]), clean_loads=int(match[3]), clean_stores=int(match[4]))
        enriched.append(row)
    with (output / "cases.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader(); writer.writerows(enriched)
    data = json.dumps(dict(summary=summary, rows=enriched), ensure_ascii=True).replace("</", "<\\/")
    document = r'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>VmCorpus — coverage and timings</title><style>
:root{color-scheme:dark}body{font:15px system-ui,sans-serif;background:#111820;color:#e6edf4;margin:32px;line-height:1.5}h1{font-size:28px;margin-bottom:4px}h2{font-size:20px;margin-top:32px}.muted{color:#a3b2c2}a{color:#82cfff}.cards{display:flex;flex-wrap:wrap;gap:12px;margin:24px 0}.card{background:#1b2734;padding:16px 22px;border-radius:8px;min-width:125px}.big{font-size:28px;font-weight:700}.note{border-left:3px solid #f0bd67;padding:10px 16px;background:#24271f}table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:8px 10px;border-bottom:1px solid #2c3948;text-align:left}th{background:#1b2734;cursor:pointer;white-space:nowrap;position:sticky;top:0}td.num{text-align:right;font-variant-numeric:tabular-nums}.yes{color:#77ddb2}.no{color:#9ca9b6}.cut{color:#f0bd67}input,select{background:#1b2734;color:#e6edf4;border:1px solid #43586e;border-radius:5px;padding:10px;margin:0 8px 12px 0}.scroll{overflow:auto;max-height:650px}code{font-size:12px}footer{margin:32px 0;color:#a3b2c2}.bar{display:inline-block;height:8px;background:#66b9df;border-radius:2px;min-width:1px;margin-left:8px}</style>
<h1>VmCorpus coverage and timings</h1><div id="subtitle" class="muted"></div><div id="cards" class="cards"></div>
<div class="note">Complete semantics means exact recovered block DAGs under their entry contracts; it is not a proof that those contracts hold for every input. LLVM verification checks IR well-formedness. Return candidates omit observable effects. Existing ABI certificates cover only their documented fixed recovery preconditions. Budget cutoffs are censored measurements, not unsupported-case verdicts.</div>
<h2>Coverage by group</h2><div class="scroll"><table><thead><tr><th>Group</th><th>Cases</th><th>Finished</th><th>CFG</th><th>Semantics</th><th>Memory traces</th><th>LLVM</th><th>Return candidates</th><th>Prior ABI proofs</th><th>Time cutoffs</th></tr></thead><tbody id="groups"></tbody></table></div>
<h2>Timings</h2><div id="timings"></div><p class="muted">One run per export, fresh process and native-handler cache. CPU time sums user + kernel time; wall time includes worker contention and uncontrolled background load. Percentiles compare different functions, not repeated trials. Uncensored timings include quick unsupported/incomplete exits, so successful recoveries are shown separately.</p>
<h2>Recovery blockers</h2><div id="blockers"></div><p class="muted">Internal analysis budgets and CPU/wall limits are distinct resource bounds. Fault-model stops describe the static evaluator, not observed crashes of the protected DLL.</p>
<h2>All cases</h2><input id="search" placeholder="Filter function or failure reason" size="40"><select id="group"><option value="">All groups</option></select><select id="status"><option value="">All statuses</option></select><span id="shown" class="muted"></span>
<div class="scroll"><table><thead><tr><th data-sort="name">Function ↕</th><th data-sort="group">Group ↕</th><th data-sort="status">Status ↕</th><th data-sort="recovery_wall_seconds">Recovery wall s ↕</th><th data-sort="recovery_cpu_seconds">CPU s ↕</th><th data-sort="blocks">Blocks ↕</th><th data-sort="bytecode_nodes">VM nodes ↕</th><th data-sort="clean_instructions">Clean instructions ↕</th><th>Prior ABI proof</th><th>Reason</th></tr></thead><tbody id="cases"></tbody></table></div>
<footer><a href="cases.csv">Full CSV</a> · <a href="summary.json">Summary JSON</a> · <a href="raw-results.json">Raw evidence and per-stage logs</a><p id="method"></p><details><summary>Measurement methodology</summary><ul id="methodology"></ul></details></footer>
<script>const DATA=__DATA__;const S=DATA.summary;const esc=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));const fmt=x=>x==null?'—':Number(x).toFixed(2);const pct=n=>(100*n/S.cases).toFixed(1)+'%';
document.getElementById('subtitle').textContent=`${S.image.path.split(/[\\/]/).pop()} · ${S.status} · ${S.finished}/${S.cases} measured · ${(S.elapsed_wall_seconds/60).toFixed(1)} minutes elapsed`;
const cards=[['Active cases',S.cases],['CFG complete',S.coverage.cfg_complete],['With VM dispatch',S.cfg_complete_with_vm_dispatch],['Semantics complete',S.coverage.semantics_complete],['LLVM verified',S.coverage.llvm_verified],['Existing ABI proofs',S.existing_abi_proofs]];document.getElementById('cards').innerHTML=cards.map(([k,v])=>`<div class="card"><div class="big">${v}</div>${esc(k)}<div class="muted">${pct(v)}</div></div>`).join('');
document.getElementById('groups').innerHTML=S.groups.map(g=>`<tr><td>${esc(g.group)}</td>${['cases','finished','cfg','semantics','memory_traces','llvm','return_candidates','existing_abi_proofs','cutoffs'].map(k=>`<td class="num">${g[k]}</td>`).join('')}</tr>`).join('');
const stats=[['All uncensored recovery (wall)',S.timings.recovery_wall_uncensored],['All uncensored recovery (CPU)',S.timings.recovery_cpu_uncensored],['Successful semantic recovery (wall)',S.timings.successful_recovery_wall],['Successful semantic recovery (CPU)',S.timings.successful_recovery_cpu],['Successful VM-dispatch recovery (wall)',S.timings.successful_vm_recovery_wall],['Successful VM-dispatch recovery (CPU)',S.timings.successful_vm_recovery_cpu],['Successful CFG stage (wall)',S.timings.successful_cfg_wall],['Successful semantics stage (wall)',S.timings.successful_semantics_wall],['Successful LLVM postprocessing (wall)',S.timings.successful_postprocess_wall]];document.getElementById('timings').innerHTML='<table><tr><th>Population</th><th>N</th><th>Median seconds</th><th>P95 seconds</th><th>Maximum seconds</th></tr>'+stats.map(([k,v])=>`<tr><td>${esc(k)}</td><td>${v.n}</td><td>${fmt(v.median)}</td><td>${fmt(v.p95)}</td><td>${fmt(v.maximum)}</td></tr>`).join('')+'</table>';
document.getElementById('blockers').innerHTML='<table><tr><th>Recorded reason</th><th>Cases</th></tr>'+Object.entries(S.reasons).sort((a,b)=>b[1]-a[1]).map(([reason,n])=>`<tr><td>${esc(reason)}</td><td>${n}</td></tr>`).join('')+'</table>';
for(const id of ['group','status']){const sel=document.getElementById(id);[...new Set(DATA.rows.map(r=>r[id]))].sort().forEach(v=>{const o=document.createElement('option');o.value=v;o.textContent=v;sel.appendChild(o)});sel.onchange=render}let sort='name',direction=1;document.getElementById('search').oninput=render;document.querySelectorAll('[data-sort]').forEach(th=>th.onclick=()=>{direction=sort===th.dataset.sort?-direction:1;sort=th.dataset.sort;render()});
function render(){const q=document.getElementById('search').value.toLowerCase(),g=document.getElementById('group').value,s=document.getElementById('status').value;const rows=DATA.rows.filter(r=>(!g||r.group===g)&&(!s||r.status===s)&&((r.name+' '+(r.reason??'')).toLowerCase().includes(q))).sort((a,b)=>{const x=a[sort]??'',y=b[sort]??'';return direction*(typeof x==='number'&&typeof y==='number'?x-y:String(x).localeCompare(String(y)))});document.getElementById('shown').textContent=`${rows.length} cases`;document.getElementById('cases').innerHTML=rows.map(r=>`<tr><td>${esc(r.name)}</td><td>${esc(r.group)}</td><td class="${r.status.includes('timeout')?'cut':''}">${esc(r.status)}</td><td class="num">${fmt(r.recovery_wall_seconds)}</td><td class="num">${fmt(r.recovery_cpu_seconds)}</td><td class="num">${r.blocks??'—'}</td><td class="num">${r.bytecode_nodes??'—'}</td><td class="num">${r.clean_instructions??'—'}</td><td class="${r.existing_abi_proof?'yes':'no'}">${r.existing_abi_proof?'certified':'not proved'}</td><td>${esc(r.reason??'')}</td></tr>`).join('')}render();document.getElementById('method').textContent=`${S.configuration.jobs} workers · recovery limits: ${S.configuration.recovery_cpu_limit_seconds}s CPU / ${S.configuration.recovery_wall_limit_seconds}s wall · ${S.configuration.max_evals} evaluations · ${S.configuration.max_states} states · ${S.machine.logical_cpus} logical CPUs. Image SHA-256: ${S.image.sha256}`;document.getElementById('methodology').innerHTML=S.methodology.map(m=>`<li>${esc(m)}</li>`).join('');if(S.status==='running')setTimeout(()=>location.reload(),15000);
</script></html>'''.replace("__DATA__", data)
    (output / "index.html").write_text(document, encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--proof-index", type=Path)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    last = None
    while True:
        changed = args.source.stat().st_mtime_ns
        if changed != last:
            summary = create(args.source, args.output, args.proof_index)
            print(f"{summary['finished']}/{summary['cases']}: {summary['status']}", flush=True)
            last = changed
            if summary["status"] == "complete": break
        if not args.watch: break
        time.sleep(5)


if __name__ == "__main__": main()
