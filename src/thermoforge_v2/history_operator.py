"""Authenticated local operator RPCs; never exposed as research-agent tools."""
from .history_library import KINDS, prepare_snapshot, publish_snapshot, revoke_snapshot, snapshot_hash


def dispatch_history(store, method, params):
    if method == "history_records":
        source_run, kind = params["source_run"], params["kind"]
        if kind not in KINDS:
            raise ValueError("unsupported history kind")
        return [{"id": r["id"], "track_id": r.get("track_id"), "status": r.get("status")}
                for r in store.records(source_run, kind)]
    if method == "history_prepare":
        snapshot = prepare_snapshot(store, **params)
        return {"snapshot": snapshot, "sha256": snapshot_hash(snapshot)}
    if method == "history_publish":
        return publish_snapshot(store, **params, authorized_by="local-web-operator")
    if method == "history_revoke":
        return revoke_snapshot(store, **params, authorized_by="local-web-operator")
    if method == "history_grants":
        run_id = params["target_run"]
        revoked = {r["grant_id"] for r in store.records(run_id, "history_revocations")}
        return [{**r, "revoked": r["id"] in revoked} for r in store.records(run_id, "history_grants")]
    raise ValueError("unsupported operator method")
