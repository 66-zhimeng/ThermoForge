"""Operator-authorized cross-run snapshots. Research tools can only search them.

Publishing is intentionally not an agent tool. The operator must approve the
exact projected snapshot, including authored text, for the destination identity.
Revocation is append-only and removes a grant from subsequent searches.
"""
import hashlib
import json

from thermoforge_v2.evidence_projection import project_record

KINDS = {"ideas", "proposals", "jobs", "findings"}


def snapshot_hash(snapshot):
    return hashlib.sha256(json.dumps(snapshot, sort_keys=True, allow_nan=False).encode()).hexdigest()


def prepare_snapshot(store, source_run, kind, record_id):
    if kind not in KINDS:
        raise ValueError("only research plans, jobs and findings may be published")
    record = next((r for r in store.records(source_run, kind) if r["id"] == record_id), None)
    if record is None:
        raise ValueError("source record unavailable")
    snapshot = {"source_run": source_run, "source_track": record["track_id"],
                "source_record": record_id, "kind": kind, "record": project_record(kind, record)}
    return snapshot


def publish_snapshot(store, *, target_run, target_track, snapshot, approved_sha256, authorized_by):
    if not authorized_by or snapshot_hash(snapshot) != approved_sha256:
        raise ValueError("exact snapshot approval required")
    # Re-read source so caller cannot smuggle arbitrary fields into a projection.
    current = prepare_snapshot(store, snapshot["source_run"], snapshot["kind"], snapshot["source_record"])
    if snapshot != current:
        raise ValueError("source changed; approve a fresh snapshot")
    store.get_track(target_run, target_track)
    return store.add_record(target_run, "history_grants", {
        "snapshot": snapshot, "sha256": approved_sha256, "authorized_by": authorized_by}, track_id=target_track)


def revoke_snapshot(store, target_run, grant_id, authorized_by):
    if not authorized_by:
        raise ValueError("operator identity required")
    grant = next((r for r in store.records(target_run, "history_grants") if r["id"] == grant_id), None)
    if grant is None:
        raise ValueError("grant unavailable")
    return store.add_record(target_run, "history_revocations", {"grant_id": grant_id,
                            "authorized_by": authorized_by}, track_id=grant["track_id"])


def search_history(store, run_id, track_id, query="", kind=None, limit=20, offset=0):
    if kind is not None and kind not in KINDS:
        raise ValueError("unsupported history kind")
    if not isinstance(query, str) or len(query) > 500 or type(limit) is not int or not 1 <= limit <= 50:
        raise ValueError("invalid search bounds")
    if type(offset) is not int or offset < 0:
        raise ValueError("invalid offset")
    revoked = {r["grant_id"] for r in store.records(run_id, "history_revocations", track_id=track_id)}
    results = []
    for grant in store.records(run_id, "history_grants", track_id=track_id):
        snapshot = grant["snapshot"]
        if grant["id"] in revoked or snapshot_hash(snapshot) != grant["sha256"]:
            continue
        if kind and snapshot["kind"] != kind:
            continue
        if query.casefold() not in json.dumps(snapshot["record"], ensure_ascii=False).casefold():
            continue
        results.append({"grant_id": grant["id"], "sha256": grant["sha256"], **snapshot})
    return {"records": results[offset:offset+limit], "has_more": len(results) > offset+limit,
            "next_offset": offset+limit if len(results) > offset+limit else None,
            "scope": "explicit operator-approved snapshots for this run and track"}
