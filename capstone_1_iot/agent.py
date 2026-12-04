"""Capstone 1 (IoT Fleet): ReAct loop that finds and reports hardware faults."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
import requests
from dotenv import load_dotenv

try:
    from .ingest import ingest_domain_kb
    from .memory import EpisodicMemory
    from .tools import TOOL_REGISTRY
except ImportError:
    from ingest import ingest_domain_kb
    from memory import EpisodicMemory
    from tools import TOOL_REGISTRY

DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"
_HTTP_SESSION: requests.Session | None = None
_ENV_LOADED = False


def _get_session() -> requests.Session:
    global _HTTP_SESSION
    if _HTTP_SESSION is None:
        _HTTP_SESSION = requests.Session()
    return _HTTP_SESSION


def _compact_trace_for_llm(trace: list[dict]) -> list[dict]:
    """Summarize large record lists in tool observations before sending to the LLM."""
    compacted: list[dict] = []
    for entry in trace[-5:]:
        obs = entry.get("observation")
        if isinstance(obs, dict) and isinstance(obs.get("records"), list) and len(obs["records"]) > 25:
            records = obs["records"]
            anomalies = [r for r in records if isinstance(r, dict) and r.get("status") != "ok"]
            summary = {
                "total_records": len(records),
                "anomaly_count": len(anomalies),
                "anomalies_sample": anomalies[:30],
            }
            new_obs = {k: v for k, v in obs.items() if k != "records"}
            new_obs["records_summary"] = summary
            compacted.append({**entry, "observation": new_obs})
        else:
            compacted.append(entry)
    return compacted


def _llm_decide(goal: str, trace: list[dict], precedents: list[dict]) -> dict:
    global _ENV_LOADED
    if not _ENV_LOADED:
        load_dotenv()
        _ENV_LOADED = True
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key or key == "gsk_replace_with_your_real_key":
        raise RuntimeError("Missing GROQ_API_KEY; use --mock-llm offline.")
    model = os.environ.get("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Output ONLY a single raw JSON object starting with '{' and ending with '}'. "
                    "Never write text outside JSON. "
                    'Schema: {"thought": "...", "tool": "list_dir|read_telemetry|query_specs|compute_mosfet_power_loss|rank_maintenance_priority|write_report|FINAL_ANSWER", "args": {...}}. '
                    "Tools: list_dir(directory), read_telemetry(filepath), query_specs(query_text), compute_mosfet_power_loss(id_a, rds_ohm, ta_c, r_theta_ja), rank_maintenance_priority(records), write_report(filepath, content), FINAL_ANSWER(). "
                    "Use relative workspace paths (e.g. 'data', 'out/iot_report.md') and keep report concise."
                ),
            },
            {"role": "user", "content": json.dumps({"goal": goal, "precedents": precedents, "trace": _compact_trace_for_llm(trace)})},
        ],
        "temperature": 0.1,
        "max_tokens": 900,
        "response_format": {"type": "json_object"},
    }
    if "qwen" in model.lower():
        payload["reasoning_effort"] = "none"
    session = _get_session()
    resp = None
    for attempt in range(4):
        req_body = dict(payload)
        if attempt >= 1 and resp is not None and resp.status_code == 400:
            req_body["messages"] = payload["messages"] + [
                {"role": "user", "content": "Return ONLY a valid JSON object starting with '{'. No prose."}
            ]
            req_body["max_tokens"] = 700
        resp = session.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json=req_body,
            timeout=30,
        )
        if resp.status_code not in (400, 429) or attempt == 3:
            break
        wait_s = min(float(resp.headers.get("Retry-After", 4 * (attempt + 1))), 25.0) if resp.status_code == 429 else 1.0
        time.sleep(wait_s)
    resp.raise_for_status()
    raw = resp.json()["choices"][0]["message"]["content"].strip()
    start, end = raw.find("{"), raw.rfind("}")
    return json.loads(raw[start : end + 1] if start != -1 and end > start else raw)
    
def _mock_decide(step: int, trace: list[dict], precedents: list[dict], telemetry_rel: str) -> dict:
    """Deterministic closed-loop ReAct planner for Campus IoT Motor Nodes."""
    if not precedents:
        if step == 1:
            return {
                "thought": "Attempt to read motor-node telemetry at default root path.",
                "tool": "read_telemetry",
                "args": {"filepath": "missing_fleet.json"},
            }
        if step == 2:
            return {
                "thought": "Recovered from FileNotFoundError; list data/ to locate motor-node telemetry.",
                "tool": "list_dir",
                "args": {"directory": "data"},
            }
        read_step = 3
    else:
        read_step = 1

    if step == read_step:
        return {
            "thought": f"Read and quarantine corrupt rows from '{telemetry_rel}'.",
            "tool": "read_telemetry",
            "args": {"filepath": telemetry_rel},
        }

    telemetry = next(
        (
            r["observation"]
            for r in reversed(trace)
            if r["tool"] == "read_telemetry" and r["observation"].get("ok")
        ),
        {},
    )
    records = telemetry.get("records", [])
    quarantined = telemetry.get("quarantined", [])

    if step == read_step + 1:
        return {
            "thought": "Query MOSFET Vds, thermal derating, TVS clamp, and brownout specs from ChromaDB.",
            "tool": "query_specs",
            "args": {"query_text": "IRF540N max Vds 100V, TVS clamp, 85 C thermal limit, 18 V brownout"},
        }

    if step == read_step + 2:
        return {
            "thought": "Rank valid motor nodes into CRITICAL, WARNING, and NOMINAL priority.",
            "tool": "rank_maintenance_priority",
            "args": {"records": records},
        }

    if step == read_step + 3:
        return {
            "thought": "Evaluate MOSFET conduction loss and junction temperature under high motor load.",
            "tool": "compute_mosfet_power_loss",
            "args": {"id_a": 12.0, "rds_ohm": 0.077, "ta_c": 55.0, "r_theta_ja": 15.0},
        }

    specs_obs = next(
        (r["observation"] for r in reversed(trace) if r["tool"] == "query_specs" and r["observation"].get("ok")),
        {},
    )
    rank_obs = next(
        (r["observation"] for r in reversed(trace) if r["tool"] == "rank_maintenance_priority" and r["observation"].get("ok")),
        {},
    )
    loss_obs = next(
        (r["observation"] for r in reversed(trace) if r["tool"] == "compute_mosfet_power_loss" and r["observation"].get("ok")),
        {},
    )

    counts = rank_obs.get("counts", {})
    ranked = rank_obs.get("ranked", [])
    spec_hits = specs_obs.get("hits", [])

    priority_lines = [
        "| Node | Severity | Score | Reasons | Recommended Action |",
        "| :--- | :--- | ---: | :--- | :--- |",
    ]
    for item in ranked:
        reasons_txt = "; ".join(item.get("reasons", [])).replace("|", "/")
        action_txt = str(item.get("recommended_action", "")).replace("|", "/")
        priority_lines.append(
            f"| {item.get('node_id')} | {item.get('severity')} | {item.get('score')} | {reasons_txt} | {action_txt} |"
        )

    quarantine_lines = [
        f"- Row index `{q.get('index')}` (node `{q.get('node_id', 'unknown')}`): `{q.get('reason')}`"
        for q in quarantined
    ] or ["- None"]

    spec_lines = [
        f"- [{h.get('source', 'unknown')}] (dist={h.get('distance', 'N/A')}): {h.get('text', '')}"
        for h in spec_hits
    ] or ["- No matching hardware specification hits retrieved."]

    report = (
        "# Campus IoT Motor Nodes Fault & Quarantine Audit Report\n\n"
        "## Summary\n\n"
        f"- **Source File**: `{telemetry_rel}`\n"
        f"- **Valid Motor Nodes Audited**: {len(records)}\n"
        f"- **Quarantined Corrupt/Missing Rows**: {len(quarantined)}\n"
        f"- **Priority Breakdown**: CRITICAL={counts.get('CRITICAL', 0)}, WARNING={counts.get('WARNING', 0)}, NOMINAL={counts.get('NOMINAL', 0)}\n"
        f"- **MOSFET Stress Check (12 A, 0.077 Ohm, Ta=55 C, RthetaJA=15 C/W)**: "
        f"P={loss_obs.get('power_loss_w', 'N/A')} W, Tj={loss_obs.get('junction_temp_c', 'N/A')} C "
        f"(Exceeds 85 C limit: {loss_obs.get('exceeds_thermal_limit', 'N/A')})\n\n"
        "## Quarantined Telemetry Rows\n\n"
        + "\n".join(quarantine_lines)
        + "\n\n## Hardware Spec References (RAG)\n\n"
        + "\n".join(spec_lines)
        + "\n\n## Ranked Maintenance Priority\n\n"
        + "\n".join(priority_lines)
        + "\n"
    )

    return {
        "thought": "Write Campus IoT Motor Nodes fault and quarantine audit report.",
        "tool": "write_report",
        "args": {"filepath": "out/iot_report.md", "content": report},
    }
   
def run_agent(
    goal: str,
    workdir: Path | None = None,
    db_dir: Path | None = None,
    telemetry_rel: str = "data/fleet_telemetry.json",
    max_steps: int = 10,
    mock_llm: bool = False,
) -> dict:
    workdir = workdir or Path(__file__).resolve().parent
    db_dir = db_dir or (workdir / "capstone_memory")
    ingest_domain_kb(workdir / "data", db_dir)
    mem = EpisodicMemory(db_dir)
    precedents = mem.recall(goal)

    trace: list[dict] = []
    for step in range(1, max_steps + 1):
        t0 = time.perf_counter()
        decision = _mock_decide(step, trace, precedents, telemetry_rel) if mock_llm else _llm_decide(goal, trace, precedents)
        tool = decision["tool"]
        args = decision.get("args", {})
        if tool == "FINAL_ANSWER":
            break
        fn = TOOL_REGISTRY.get(tool)
        if fn is None:
            obs = {"ok": False, "error": "UnknownTool"}
        else:
            try:
                obs = fn(workdir, **args)
            except Exception as exc:
                obs = {"ok": False, "error": type(exc).__name__, "detail": str(exc)}
        status = "ok" if obs.get("ok") else "error"
        if status == "ok" and any(e["status"] == "error" for e in trace):
            status = "recovered"
        trace.append({
            "step": step,
            "thought": decision.get("thought", ""),
            "tool": tool,
            "args": args,
            "status": status,
            "observation": obs,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
        })
        if tool == "write_report" and obs.get("ok"):
            break

    trace_path = workdir / "trace.jsonl"
    trace_path.write_text("\n".join(json.dumps(r) for r in trace) + "\n", encoding="utf-8")
    lesson = f"Inspect '{telemetry_rel}' directly with read_telemetry before querying IRF540N/TVS specs and ranking faults."
    mem.store_aar(goal, lesson, len(trace))
    return {"goal": goal, "steps": len(trace), "recalled": len(precedents), "trace_path": str(trace_path)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("goal", nargs="?", default="Diagnose IoT fleet overvoltage and thermal anomalies.")
    ap.add_argument("--telemetry", default="data/fleet_telemetry.json")
    ap.add_argument("--mock-llm", action="store_true")
    args = ap.parse_args()
    print(json.dumps(run_agent(args.goal, telemetry_rel=args.telemetry, mock_llm=args.mock_llm), indent=2))
