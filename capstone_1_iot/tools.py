"""Capstone 1 (IoT Fleet): Six sandboxed tools for telemetry, specs, power loss, and priority ranking."""

from __future__ import annotations

import json
import math
from pathlib import Path

VDS_CRITICAL_MAX_V = 100.0
TEMP_CRITICAL_MAX_C = 85.0
BUS_V_CRITICAL_MIN_V = 18.0
ABSOLUTE_ZERO_C = -273.15


def _parse_finite_number(value: object, name: str) -> float:
    """Validate that value is a finite real number (rejecting bool, non-numeric, NaN, and Inf)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"'{name}' must be a finite number, got {type(value).__name__}.")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"'{name}' must be finite (cannot be NaN or Inf).")
    return num


def list_dir(workdir: Path, directory: str = ".") -> dict:
    try:
        target = (workdir / directory).resolve()
        if workdir.resolve() not in target.parents and target != workdir.resolve():
            return {"ok": False, "error": "PermissionError", "detail": "Path outside workspace."}
        if not target.is_dir():
            return {"ok": False, "error": "FileNotFoundError", "detail": f"Missing directory '{directory}'."}
        return {"ok": True, "entries": sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}

def read_telemetry(workdir: Path, filepath: str) -> dict:
    try:
        root = workdir.resolve()
        target = (root / filepath).resolve()

        # Security: reject paths outside the workspace
        if target != root and root not in target.parents:
            return {
                "ok": False,
                "error": "PermissionError",
                "detail": "Path escapes workspace."
            }

        if not target.is_file():
            data_dir = root / "data"
            hints = (
                sorted(f"data/{p.name}" for p in data_dir.iterdir())
                if data_dir.is_dir() else []
            )
            return {
                "ok": False,
                "error": "FileNotFoundError",
                "detail": f"Missing '{filepath}'.",
                "hints": hints
            }

        raw = json.loads(target.read_text(encoding="utf-8"))

        if not isinstance(raw, list):
            return {
                "ok": False,
                "error": "SchemaError",
                "detail": "Expected JSON list of telemetry records."
            }

        valid = []
        quarantined = []

        required_fields = ("bus_v", "vds_peak_v", "temp_c")

        for idx, row in enumerate(raw):
            if not isinstance(row, dict):
                quarantined.append({
                    "index": idx,
                    "reason": "malformed_row"
                })
                continue

            if not isinstance(row.get("node_id"), str) or not row["node_id"].strip():
                quarantined.append({
                    "index": idx,
                    "reason": "missing_or_invalid_node_id"
                })
                continue

            invalid_field = None

            for field in required_fields:
                try:
                    _parse_finite_number(row[field], field)
                except (KeyError, ValueError, TypeError, OverflowError):
                    invalid_field = field
                    break

            if invalid_field is not None:
                quarantined.append({
                    "index": idx,
                    "node_id": row["node_id"],
                    "reason": f"missing_invalid_or_non_finite_{invalid_field}"
                })
                continue

            valid.append(row)

        return {
            "ok": True,
            "filepath": filepath,
            "records": valid,
            "quarantined": quarantined
        }

    except Exception as exc:
        return {
            "ok": False,
            "error": type(exc).__name__,
            "detail": str(exc)
        }




def read_sensor_log(workdir: Path, filepath: str) -> dict:
    """Read ESP32 sensor logs and normalize their schema for auditing."""
    try:
        root = workdir.resolve()
        target = (root / filepath).resolve()

        # Prevent paths from escaping the workspace.
        if target != root and root not in target.parents:
            return {
                "ok": False,
                "error": "PermissionError",
                "detail": "Path escapes workspace."
            }

        if not target.is_file():
            return {
                "ok": False,
                "error": "FileNotFoundError",
                "detail": f"Missing '{filepath}'."
            }

        raw = json.loads(target.read_text(encoding="utf-8"))

        if not isinstance(raw, list):
            return {
                "ok": False,
                "error": "SchemaError",
                "detail": "Expected JSON list of sensor records."
            }

        valid = []
        quarantined = []

        for idx, row in enumerate(raw):
            if not isinstance(row, dict):
                quarantined.append({
                    "index": idx,
                    "reason": "malformed_row"
                })
                continue

            node = row.get("node")
            if not isinstance(node, str) or not node.strip():
                quarantined.append({
                    "index": idx,
                    "reason": "missing_or_invalid_node"
                })
                continue

            try:
                bus_v = _parse_finite_number(row["vbus_v"], "vbus_v")
                temp_c = _parse_finite_number(row["temp_c"], "temp_c")
            except (KeyError, ValueError, TypeError, OverflowError) as exc:
                quarantined.append({
                    "index": idx,
                    "node_id": node,
                    "reason": f"invalid_sensor_value: {exc}"
                })
                continue

            status = row.get("status", "unknown")
            if not isinstance(status, str):
                quarantined.append({
                    "index": idx,
                    "node_id": node,
                    "reason": "invalid_status"
                })
                continue

            valid.append({
                "node_id": node,
                "bus_v": bus_v,
                "temp_c": temp_c,
                "status": status,
                "vds_peak_v": None,
                "vds_available": False,
                "original_index": idx
            })

        return {
            "ok": True,
            "filepath": filepath,
            "total_rows": len(raw),
            "records": valid,
            "quarantined": quarantined,
            "vds_available": False
        }

    except Exception as exc:
        return {
            "ok": False,
            "error": type(exc).__name__,
            "detail": str(exc)
        }


def query_specs(
    workdir: Path,
    query_text: str,
    top_k: int = 3,
    max_distance: float = 1.65,
) -> dict:
    """Query indexed hardware specifications from ChromaDB with metadata citations and distance filtering."""
    try:
        if not isinstance(query_text, str):
            return {"ok": False, "error": "ValueError", "detail": "'query_text' must be a string."}
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            return {"ok": False, "error": "ValueError", "detail": "'top_k' must be a positive integer."}
        max_dist = _parse_finite_number(max_distance, "max_distance")
        if max_dist <= 0:
            return {"ok": False, "error": "ValueError", "detail": "'max_distance' must be positive."}

        clean_query = query_text.strip()
        if not clean_query:
            return {"ok": True, "query": query_text, "hits": []}

        import chromadb

        client = chromadb.PersistentClient(path=str(workdir / "capstone_memory"))
        col = client.get_or_create_collection("iot_specs")
        total = col.count()
        if total == 0:
            return {"ok": True, "query": clean_query, "hits": []}

        res = col.query(
            query_texts=[clean_query],
            n_results=min(top_k, total),
            include=["documents", "metadatas", "distances"],
        )
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]
        hits = []
        for doc, meta, dist in zip(docs, metas, dists):
            dist_val = float(dist)
            if dist_val <= max_dist:
                meta_dict = meta if isinstance(meta, dict) else {}
                hits.append({
                    "source": meta_dict.get("source", "unknown"),
                    "section": meta_dict.get("section", ""),
                    "distance": round(dist_val, 4),
                    "text": doc,
                })
        return {"ok": True, "query": clean_query, "hits": hits}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def write_report(workdir: Path, filepath: str, content: str) -> dict:
    try:
        target = (workdir / filepath).resolve()
        if workdir.resolve() not in target.parents and target != workdir.resolve():
            return {"ok": False, "error": "PermissionError", "detail": "Path escapes workspace."}
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {"ok": True, "filepath": filepath, "bytes_written": len(content.encode("utf-8"))}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def compute_mosfet_power_loss(
    workdir: Path,
    id_a: float,
    rds_ohm: float,
    ta_c: float,
    r_theta_ja: float,
) -> dict:
    """Compute MOSFET conduction power loss P = Id^2 * Rds(on) and junction temperature Tj = Ta + P * RthetaJA."""
    try:
        id_val = _parse_finite_number(id_a, "id_a")
        rds_val = _parse_finite_number(rds_ohm, "rds_ohm")
        ta_val = _parse_finite_number(ta_c, "ta_c")
        r_theta_val = _parse_finite_number(r_theta_ja, "r_theta_ja")

        if id_val < 0:
            raise ValueError("'id_a' must be non-negative (>= 0 A).")
        if rds_val <= 0:
            raise ValueError("'rds_ohm' must be strictly positive (> 0 Ohm).")
        if ta_val < ABSOLUTE_ZERO_C:
            raise ValueError("'ta_c' must be physically valid (>= -273.15 C).")
        if r_theta_val < 0:
            raise ValueError("'r_theta_ja' must be non-negative (>= 0 C/W).")

        power_loss_w = (id_val ** 2) * rds_val
        junction_temp_c = ta_val + power_loss_w * r_theta_val
        return {
            "ok": True,
            "power_loss_w": round(power_loss_w, 6),
            "junction_temp_c": round(junction_temp_c, 4),
            "units": {"power_loss_w": "W", "junction_temp_c": "C"},
            "inputs": {
                "id_a": id_val,
                "rds_ohm": rds_val,
                "ta_c": ta_val,
                "r_theta_ja": r_theta_val,
            },
            "thermal_limit_c": TEMP_CRITICAL_MAX_C,
            "exceeds_thermal_limit": junction_temp_c > TEMP_CRITICAL_MAX_C,
        }
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def _evaluate_record_priority(idx: int, row: object) -> dict:
    """Score and classify a single telemetry record into CRITICAL, WARNING, or NOMINAL.

    Deterministic scoring rules:
    - CRITICAL breaches (+100 base each + capped overshoot bonus up to +50.0):
      * vds_peak_v > 100 V: +100 + min(50.0, vds_peak_v - 100.0)
      * temp_c > 85 C: +100 + min(50.0, temp_c - 85.0)
      * bus_v < 18 V: +100 + min(50.0, 18.0 - bus_v)
      * Explicit critical status string (contains 'critical'): +20 if numeric critical
        already triggered, else +100 so CRITICAL always scores >= 100.
    - WARNING / data-quality conditions (strictly < 100 total so WARNING < CRITICAL):
      * Explicit warning or unrecognized non-'ok' status: +25
      * Missing/invalid node_id: +15
      * Each missing/invalid sensor reading (bus_v, vds_peak_v, temp_c): +15
    - NOMINAL: score == 0.0 when all required fields are valid and no faults/warnings exist.
    """
    if not isinstance(row, dict):
        return {
            "node_id": f"UNKNOWN-{idx}",
            "severity": "WARNING",
            "score": 45.0,
            "reasons": [f"Malformed record at index {idx}: expected dict, got {type(row).__name__}."],
            "recommended_action": "Quarantine malformed telemetry row and inspect edge logger schema.",
        }

    raw_node_id = row.get("node_id")
    reasons: list[str] = []
    actions: list[str] = []
    critical_score = 0.0
    warning_score = 0.0
    has_critical = False
    has_warning = False

    if isinstance(raw_node_id, str) and raw_node_id.strip():
        node_id = raw_node_id.strip()
    else:
        node_id = f"UNKNOWN-{idx}"
        has_warning = True
        warning_score += 15.0
        reasons.append("Missing or invalid node_id.")
        actions.append("Verify node identifier configuration and device provisioning.")

    parsed_sensors: dict[str, float] = {}
    for field in ("vds_peak_v", "temp_c", "bus_v"):
        if field not in row or row[field] is None:
            has_warning = True
            warning_score += 15.0
            reasons.append(f"Missing sensor reading '{field}'.")
            actions.append(f"Inspect '{field}' sensor channel and telemetry payload.")
            continue
        try:
            parsed_sensors[field] = _parse_finite_number(row[field], field)
        except ValueError:
            has_warning = True
            warning_score += 15.0
            reasons.append(f"Invalid sensor reading '{field}': {row[field]!r}.")
            actions.append(f"Quarantine invalid '{field}' telemetry and verify ADC/sensor health.")

    if "vds_peak_v" in parsed_sensors and parsed_sensors["vds_peak_v"] > VDS_CRITICAL_MAX_V:
        vds = parsed_sensors["vds_peak_v"]
        has_critical = True
        critical_score += 100.0 + min(50.0, vds - VDS_CRITICAL_MAX_V)
        reasons.append(f"Vds peak {vds} V exceeds {VDS_CRITICAL_MAX_V} V limit.")
        actions.append("Inspect IRF540N MOSFET and TVS clamp for inductive ringing/overvoltage.")

    if "temp_c" in parsed_sensors and parsed_sensors["temp_c"] > TEMP_CRITICAL_MAX_C:
        temp = parsed_sensors["temp_c"]
        has_critical = True
        critical_score += 100.0 + min(50.0, temp - TEMP_CRITICAL_MAX_C)
        reasons.append(f"Temperature {temp} C exceeds {TEMP_CRITICAL_MAX_C} C limit.")
        actions.append("Reduce load or shut down node; inspect heatsink and IP65 enclosure cooling.")

    if "bus_v" in parsed_sensors and parsed_sensors["bus_v"] < BUS_V_CRITICAL_MIN_V:
        bus_v = parsed_sensors["bus_v"]
        has_critical = True
        critical_score += 100.0 + min(50.0, BUS_V_CRITICAL_MIN_V - bus_v)
        reasons.append(f"Bus voltage {bus_v} V is below {BUS_V_CRITICAL_MIN_V} V minimum.")
        actions.append("Inspect 24 V industrial supply rail and upstream power distribution.")

    if "status" in row:
        raw_status = row["status"]
        if not isinstance(raw_status, str) or not raw_status.strip():
            has_warning = True
            warning_score += 25.0
            reasons.append(f"Invalid status value: {raw_status!r}.")
            actions.append("Verify telemetry status reporting firmware.")
        else:
            status_norm = raw_status.strip().lower()
            if status_norm != "ok":
                if "critical" in status_norm:
                    critical_score += 20.0 if has_critical else 100.0
                    has_critical = True
                    reasons.append(f"Critical status reported: '{raw_status.strip()}'.")
                    actions.append("Dispatch immediate field maintenance for reported critical fault.")
                else:
                    has_warning = True
                    warning_score += 25.0
                    reasons.append(f"Warning status reported: '{raw_status.strip()}'.")
                    actions.append("Schedule diagnostic check for reported warning condition.")

    if has_critical:
        severity = "CRITICAL"
    elif has_warning:
        severity = "WARNING"
    else:
        severity = "NOMINAL"
        reasons.append("All sensor readings within nominal operating limits.")
        actions.append("Continue routine telemetry monitoring; no maintenance required.")

    total_score = round(critical_score + warning_score, 2)
    unique_actions = list(dict.fromkeys(actions))
    return {
        "node_id": node_id,
        "severity": severity,
        "score": total_score,
        "reasons": reasons,
        "recommended_action": " ".join(unique_actions),
    }


def rank_maintenance_priority(workdir: Path, records: list[dict]) -> dict:
    """Classify and deterministically rank IoT nodes into CRITICAL, WARNING, or NOMINAL priority."""
    try:
        if not isinstance(records, list):
            return {"ok": False, "error": "SchemaError", "detail": "Expected 'records' to be a list."}

        ranked = [_evaluate_record_priority(idx, row) for idx, row in enumerate(records)]
        ranked.sort(key=lambda item: (-item["score"], item["node_id"]))

        counts = {"CRITICAL": 0, "WARNING": 0, "NOMINAL": 0}
        for item in ranked:
            counts[item["severity"]] += 1

        return {
            "ok": True,
            "total_nodes": len(ranked),
            "counts": counts,
            "scoring_rules": {
                "CRITICAL": "100 + min(50, threshold_excess) per threshold breach (Vds > 100 V, Temp > 85 C, Bus < 18 V); explicit critical status adds +20 (or +100 if standalone).",
                "WARNING": "25 per explicit warning/non-ok status + 15 per missing/invalid node_id or sensor reading (always < 100).",
                "NOMINAL": "0 when all required fields are valid and within limits.",
            },
            "ranked": ranked,
        }
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


TOOL_REGISTRY = {
    "list_dir": list_dir,
    "read_telemetry": read_telemetry,
    "query_specs": query_specs,
    "write_report": write_report,
    "compute_mosfet_power_loss": compute_mosfet_power_loss,
    "rank_maintenance_priority": rank_maintenance_priority,
}
