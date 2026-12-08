from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .address_bundle import (
    RestoredAddressRuntime,
    build_address_bundle_dict,
    hot_update_expert_in_runtime,
    load_address_bundle,
    restore_address_bundle,
    save_address_bundle,
)
from .address_cot import AddressCotResult
from .address_dataset import (
    DEFAULT_DATASET_DIR,
    build_m2_address_dataset,
    load_address_dataset_dir,
    save_address_dataset_dir,
)
from .address_ensemble import ALL_ADDRESS_STRATEGIES, AddressMultiExpertEngine
from .address_gazetteer import load_address_gazetteer
from .address_lifecycle import AddressCotEmaOrchestrator
from .address_tagger import AddressSequenceTagger
from .ed25519_auth import Ed25519KeyPair, TrustedKeyRegistry
from .types import ModelSnapshot

DEFAULT_BUNDLE_PATH = (
    Path(__file__).resolve().parent.parent / "public" / "assets" / "mns_address_bundle_v2.json"
)


def train_and_export_default_bundle(
    output_path: Path = DEFAULT_BUNDLE_PATH,
    *,
    dataset_dir: Optional[Path] = DEFAULT_DATASET_DIR,
    seed: int = 202604,
    train_per_script: int = 260,
    epochs: int = 34,
    hidden_dim: int = 64,
    bundle_version: str = "v2.0.0",
) -> Tuple[Dict[str, Any], RestoredAddressRuntime, Ed25519KeyPair]:
    """
    Trains the 4 parameter-isolated 13-slot v2 address specialists (zh_hans, zh_hant, en, mixed),
    loading from the persisted JSONL dataset directory (including `custom_train.jsonl`) when
    available, calibrates on the disjoint calibration split, signs the versioned v2 bundle with
    an Ed25519 coordinator keypair, persists to disk, and returns the live runtime.
    """
    gaz = load_address_gazetteer()
    if dataset_dir is not None and (dataset_dir / "manifest.json").exists():
        ds = load_address_dataset_dir(dataset_dir, include_custom=True)
    else:
        ds = build_m2_address_dataset(
            seed=seed,
            train_per_script=train_per_script,
            cal_per_script=48,
            holdout_per_script=64,
            gazetteer=gaz,
        )
        if dataset_dir is not None:
            save_address_dataset_dir(ds, dataset_dir)
    experts: List[AddressSequenceTagger] = []
    registry = TrustedKeyRegistry()
    for idx, sc in enumerate(("zh_hans", "zh_hant", "en", "mixed")):
        t = AddressSequenceTagger(
            expert_id=f"expert_{sc}",
            script_specialty=sc,  # type: ignore[arg-type]
            hidden_dim=hidden_dim,
            seed=seed + idx * 17,
        )
        t.train(
            [r.example for r in ds.train if r.example.script == sc],
            epochs=epochs,
            batch_size=32,
            learning_rate=0.015,
            seed=seed + idx * 17,
        )
        experts.append(t)
        kp = Ed25519KeyPair.from_deterministic_label(t.expert_id)
        registry.register(t.expert_id, kp.public_key_hex)

    coord_kp = Ed25519KeyPair.from_deterministic_label("coordinator_mns")
    registry.register(coord_kp.expert_id, coord_kp.public_key_hex)

    engine = AddressMultiExpertEngine(experts=experts)
    engine.calibrate(ds.calibration)
    orch = AddressCotEmaOrchestrator(engine, gaz)

    bundle = build_address_bundle_dict(
        engine=engine,
        orchestrator=orch,
        gazetteer=gaz,
        registry=registry,
        bundle_version=bundle_version,
        coordinator_keypair=coord_kp,
    )
    save_address_bundle(output_path, bundle)
    runtime = restore_address_bundle(
        bundle,
        gazetteer=gaz,
        require_signature=True,
        trusted_coordinator_pub_hex=coord_kp.public_key_hex,
    )
    return bundle, runtime, coord_kp


def serialize_cot_result(res: AddressCotResult) -> Dict[str, Any]:
    return {
        "rawText": res.raw_text,
        "normalizedText": res.normalized_text,
        "coreText": res.core_text,
        "scriptProfile": {
            "dominant": res.script_profile.dominant,
            "cjkRatio": res.script_profile.cjk_ratio,
            "latinRatio": res.script_profile.latin_ratio,
            "simpMarkers": res.script_profile.simp_markers,
            "tradMarkers": res.script_profile.trad_markers,
        },
        "spans": [
            {"slot": s.slot, "start": s.start, "end": s.end, "text": s.text}
            for s in res.spans
        ],
        "fields": res.fields,
        "standardizedFields": res.standardized_fields,
        "inferredFields": res.inferred_fields,
        "bilingualRoadAlt": res.bilingual_road_alt,
        "hierarchyVerification": {
            "valid": res.hierarchy_verification.valid,
            "conflicts": list(res.hierarchy_verification.conflicts),
            "inferredMissing": dict(res.hierarchy_verification.inferred_missing),
            "adcode": res.hierarchy_verification.adcode,
            "adcodeLevel": res.hierarchy_verification.adcode_level,
            "disambiguationSource": res.hierarchy_verification.disambiguation_source,
            "adcodeCandidates": list(res.hierarchy_verification.adcode_candidates),
        },
        "trace": {
            "backtrackCount": res.trace.backtrack_count,
            "failedExperts": list(res.trace.failed_experts),
            "totalExpertCalls": res.trace.total_expert_calls,
            "totalLatencyMs": round(res.trace.total_latency_ms, 3),
            "steps": [
                {
                    "stepId": st.step_id,
                    "stepName": st.step_name,
                    "executorId": st.executor_id,
                    "passed": st.passed,
                    "confidence": round(st.confidence, 4),
                    "backtracked": st.backtracked,
                    "durationMs": round(st.duration_ms, 3),
                    "summary": st.summary,
                    "warnings": list(st.warnings),
                }
                for st in res.trace.steps
            ],
        },
    }


class AddressHttpService:
    """Thread-safe holder for MNS 1.0 HTTP/JSON batch address parsing service."""

    def __init__(
        self,
        runtime: RestoredAddressRuntime,
        *,
        bundle_path: Optional[Path] = None,
        coordinator_keypair: Optional[Ed25519KeyPair] = None,
    ) -> None:
        self.runtime = runtime
        self.bundle_path = bundle_path
        self.coordinator_keypair = coordinator_keypair
        self.started_at = time.time()
        self._lock = threading.RLock()

    def handle_health(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "status": "ok",
                "bundleVersion": self.runtime.bundle_version,
                "bundleChecksum": self.runtime.bundle_checksum,
                "signatureVerified": self.runtime.signature_verified,
                "restoreMs": round(self.runtime.restore_ms, 2),
                "gazetteerVersion": self.runtime.cot.gazetteer.version,
                "experts": list(self.runtime.engine.experts.keys()),
                "uptimeSec": round(time.time() - self.started_at, 2),
            }

    def handle_bundle_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "bundleVersion": self.runtime.bundle_version,
                "bundleChecksum": self.runtime.bundle_checksum,
                "signatureVerified": self.runtime.signature_verified,
                "experts": {
                    eid: {
                        "scriptSpecialty": exp.script_specialty,
                        "modelVersion": exp.model_version,
                        "parameterCount": exp.parameter_count,
                    }
                    for eid, exp in self.runtime.engine.experts.items()
                },
                "emaEdges": {
                    eid: {
                        "weight": round(st.weight, 4),
                        "active": st.active,
                        "totalCalls": st.total_calls,
                        "failureCount": st.failure_count,
                    }
                    for eid, st in self.runtime.orchestrator.edges.items()
                },
                "trustedSenders": sorted(self.runtime.registry.export_dict().keys()),
            }

    def handle_parse(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        text = str(payload.get("text", "")).strip()
        if not text:
            raise ValueError("缺少必填字段 'text'")
        strategy = payload.get("strategy", "top2_gating")
        if strategy not in ALL_ADDRESS_STRATEGIES:
            raise ValueError(f"不支持的策略: {strategy}")
        with self._lock:
            res = self.runtime.cot.parse(text, strategy=strategy)
        return serialize_cot_result(res)

    def handle_parse_batch(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        texts = payload.get("texts")
        if not isinstance(texts, list) or len(texts) == 0:
            raise ValueError("字段 'texts' 必须为非空字符串数组")
        strategy = payload.get("strategy", "top2_gating")
        if strategy not in ALL_ADDRESS_STRATEGIES:
            raise ValueError(f"不支持的策略: {strategy}")
        t0 = time.perf_counter()
        with self._lock:
            results = [
                serialize_cot_result(self.runtime.cot.parse(str(txt), strategy=strategy))
                for txt in texts
            ]
        total_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "count": len(results),
            "strategy": strategy,
            "totalLatencyMs": round(total_ms, 3),
            "avgLatencyMs": round(total_ms / len(results), 3),
            "results": results,
        }

    def handle_hot_update(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        expert_id = str(payload.get("expertId", "")).strip()
        snap_d = payload.get("snapshot")
        if not expert_id or not isinstance(snap_d, dict):
            raise ValueError("需要提供 expertId 与 snapshot")
        snap = ModelSnapshot(
            weights=snap_d["weights"],
            biases=snap_d["biases"],
            model_version=str(snap_d["modelVersion"]),
            known_tasks=list(snap_d.get("knownTasks", [])),
            created_at=str(snap_d.get("createdAt", "")),
        )
        with self._lock:
            new_bundle = hot_update_expert_in_runtime(
                self.runtime,
                expert_id=expert_id,
                new_snapshot=snap,
                coordinator_keypair=self.coordinator_keypair,
            )
            if self.bundle_path is not None:
                save_address_bundle(self.bundle_path, new_bundle)
            return {
                "status": "UPDATED",
                "expertId": expert_id,
                "bundleVersion": new_bundle["bundleVersion"],
                "bundleChecksum": new_bundle["bundleChecksum"],
            }

    def dispatch_request(
        self, method: str, path: str, raw_body: bytes = b""
    ) -> Tuple[int, Dict[str, Any]]:
        """Unified HTTP route dispatcher used by both ThreadingHTTPServer and in-process tests."""
        try:
            if method == "OPTIONS":
                return 200, {"ok": True}
            if method == "GET":
                if path == "/health":
                    return 200, self.handle_health()
                if path == "/bundle/status":
                    return 200, self.handle_bundle_status()
                return 404, {"error": f"Unknown endpoint: {path}"}
            if method == "POST":
                payload = json.loads(raw_body.decode("utf-8")) if raw_body else {}
                if path == "/parse":
                    return 200, self.handle_parse(payload)
                if path == "/parse_batch":
                    return 200, self.handle_parse_batch(payload)
                if path == "/hot_update":
                    return 200, self.handle_hot_update(payload)
                return 404, {"error": f"Unknown endpoint: {path}"}
            return 405, {"error": f"Method not allowed: {method}"}
        except ValueError as exc:
            return 400, {"error": str(exc)}
        except Exception as exc:  # pragma: no cover
            return 500, {"error": str(exc)}


def create_address_http_server(
    service: AddressHttpService,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    class _Handler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, body: Dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()
            self.wfile.write(raw)

        def do_OPTIONS(self) -> None:  # noqa: N802
            status, body = service.dispatch_request("OPTIONS", self.path)
            self._send_json(status, body)

        def do_GET(self) -> None:  # noqa: N802
            status, body = service.dispatch_request("GET", self.path)
            self._send_json(status, body)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            status, body = service.dispatch_request("POST", self.path, raw_body)
            self._send_json(status, body)

        def log_message(self, format: str, *args: object) -> None:
            return

    return ThreadingHTTPServer((host, port), _Handler)


def main() -> None:
    parser = argparse.ArgumentParser(description="MNS 2.0 Multilingual 13-Slot Address HTTP/JSON Service")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--bundle", type=str, default=str(DEFAULT_BUNDLE_PATH))
    parser.add_argument("--dataset-dir", type=str, default=str(DEFAULT_DATASET_DIR))
    parser.add_argument("--export-only", action="store_true", help="Train/export signed v2 bundle and exit")
    args = parser.parse_args()

    bundle_path = Path(args.bundle)
    dataset_dir = Path(args.dataset_dir)
    coord_kp = Ed25519KeyPair.from_deterministic_label("coordinator_mns")

    if args.export_only or not bundle_path.exists():
        print(f"[MNS 2.0] Training & exporting signed v2 bundle -> {bundle_path} ...")
        bundle, runtime, coord_kp = train_and_export_default_bundle(bundle_path, dataset_dir=dataset_dir)
        print(
            f"[MNS 2.0] Bundle {bundle['bundleVersion']} exported "
            f"(checksum={bundle['bundleChecksum'][:12]}..., restore={runtime.restore_ms:.1f}ms, sig_verified={runtime.signature_verified})"
        )
        if args.export_only:
            return
    else:
        runtime = load_address_bundle(
            bundle_path,
            require_signature=True,
            trusted_coordinator_pub_hex=coord_kp.public_key_hex,
        )
        print(
            f"[MNS 2.0] Loaded signed bundle {runtime.bundle_version} in {runtime.restore_ms:.1f}ms "
            f"(checksum={runtime.bundle_checksum[:12]}...)"
        )

    service = AddressHttpService(runtime, bundle_path=bundle_path, coordinator_keypair=coord_kp)
    server = create_address_http_server(service, host=args.host, port=args.port)
    print(f"[MNS 2.0] Address HTTP/JSON Service listening on http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
