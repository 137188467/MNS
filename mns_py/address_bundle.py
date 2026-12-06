from __future__ import annotations

import dataclasses
import hashlib
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .address_cot import AddressCotExecutor
from .address_ensemble import AddressMultiExpertEngine
from .address_gazetteer import AddressGazetteer, GAZETTEER_PATH, load_address_gazetteer
from .address_lifecycle import AddressCotEmaOrchestrator, AddressEdgeState
from .address_schema import ScriptLabel
from .address_tagger import AddressSequenceTagger
from .ed25519_auth import (
    Ed25519KeyPair,
    TrustedKeyRegistry,
    sign_raw_message,
    verify_raw_message,
)
from .types import ModelSnapshot

BUNDLE_SCHEMA_VERSION = "mns.address_bundle.v2"


def _fmt8(v: float) -> str:
    d = Decimal.from_float(float(v)).quantize(Decimal("0.00000001"), rounding=ROUND_HALF_UP)
    s = format(d, "f")
    return "0.00000000" if s == "-0.00000000" else s


def compute_gazetteer_checksum(gaz: Optional[AddressGazetteer] = None) -> str:
    g = gaz or load_address_gazetteer()
    canonical = json.dumps(g.raw, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_snapshot_weight_digest(snapshot: ModelSnapshot) -> str:
    parts: List[str] = []
    for layer in snapshot.weights:
        for row in layer:
            parts.append(",".join(_fmt8(v) for v in row))
    for bl in snapshot.biases:
        parts.append(",".join(_fmt8(v) for v in bl))
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def compute_bundle_checksum(bundle_dict: Dict[str, Any]) -> str:
    expert_digests = []
    for exp in bundle_dict["experts"]:
        snap_d = exp["snapshot"]
        snap = ModelSnapshot(
            weights=snap_d["weights"],
            biases=snap_d["biases"],
            model_version=snap_d["modelVersion"],
            known_tasks=snap_d["knownTasks"],
            created_at=snap_d["createdAt"],
        )
        expert_digests.append(
            {
                "expertId": exp["expertId"],
                "scriptSpecialty": exp["scriptSpecialty"],
                "modelVersion": exp["modelVersion"],
                "hiddenDim": exp["hiddenDim"],
                "weightDigest": compute_snapshot_weight_digest(snap),
            }
        )
    cal = bundle_dict["calibration"]
    canonical_obj = {
        "schemaVersion": bundle_dict["schemaVersion"],
        "bundleVersion": bundle_dict["bundleVersion"],
        "contractId": bundle_dict["contractId"],
        "gazetteerVersion": bundle_dict["gazetteerVersion"],
        "gazetteerChecksum": bundle_dict["gazetteerChecksum"],
        "experts": expert_digests,
        "calibration": {
            "contractId": cal["contractId"],
            "expertIds": cal["expertIds"],
            "gatingTemperature": _fmt8(float(cal["gatingTemperature"])),
            "tokenAlpha": _fmt8(float(cal["tokenAlpha"])),
            "sparseTop1Threshold": _fmt8(float(cal["sparseTop1Threshold"])),
            "calibrationSize": int(cal["calibrationSize"]),
        },
        "trustedPublicKeys": dict(sorted(bundle_dict.get("trustedPublicKeys", {}).items())),
    }
    raw = json.dumps(canonical_obj, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass
class RestoredAddressRuntime:
    bundle_version: str
    bundle_checksum: str
    signature_verified: bool
    restore_ms: float
    engine: AddressMultiExpertEngine
    cot: AddressCotExecutor
    orchestrator: AddressCotEmaOrchestrator
    registry: TrustedKeyRegistry
    raw_bundle: Dict[str, Any]


def build_address_bundle_dict(
    *,
    engine: AddressMultiExpertEngine,
    orchestrator: Optional[AddressCotEmaOrchestrator] = None,
    gazetteer: Optional[AddressGazetteer] = None,
    registry: Optional[TrustedKeyRegistry] = None,
    bundle_version: str = "v1.0.0",
    coordinator_keypair: Optional[Ed25519KeyPair] = None,
) -> Dict[str, Any]:
    if engine.calibration is None:
        raise ValueError("AddressMultiExpertEngine 必须先完成 calibrate() 才能导出持久化包。")
    gaz = gazetteer or load_address_gazetteer()
    created_at = datetime.now(timezone.utc).isoformat()

    experts_json: List[Dict[str, Any]] = []
    for eid, exp in engine.experts.items():
        snap = exp.export_snapshot()
        experts_json.append(
            {
                "expertId": eid,
                "scriptSpecialty": exp.script_specialty,
                "modelVersion": exp.model_version,
                "hiddenDim": exp.layer_sizes[1],
                "snapshot": {
                    "weights": snap.weights,
                    "biases": snap.biases,
                    "modelVersion": snap.model_version,
                    "knownTasks": list(snap.known_tasks),
                    "createdAt": snap.created_at,
                },
            }
        )

    ema_edges_json: Dict[str, Any] = {}
    if orchestrator is not None:
        for edge_id, st in orchestrator.edges.items():
            ema_edges_json[edge_id] = {
                "edgeId": st.edge_id,
                "expertId": st.expert_id,
                "script": st.script,
                "weight": st.weight,
                "active": st.active,
                "totalCalls": st.total_calls,
                "successCount": st.success_count,
                "failureCount": st.failure_count,
                "prunedAtStep": st.pruned_at_step,
            }
    else:
        for eid, exp in engine.experts.items():
            edge_id = f"{eid}->{exp.script_specialty}"
            ema_edges_json[edge_id] = {
                "edgeId": edge_id,
                "expertId": eid,
                "script": exp.script_specialty,
                "weight": 0.60,
                "active": True,
                "totalCalls": 0,
                "successCount": 0,
                "failureCount": 0,
                "prunedAtStep": None,
            }

    trusted_keys = registry.export_dict() if registry is not None else {}
    if coordinator_keypair is not None:
        trusted_keys.setdefault(coordinator_keypair.expert_id, coordinator_keypair.public_key_hex)

    bundle: Dict[str, Any] = {
        "schemaVersion": BUNDLE_SCHEMA_VERSION,
        "bundleVersion": bundle_version,
        "createdAt": created_at,
        "contractId": engine.contract.contract_id,
        "gazetteerVersion": gaz.version,
        "gazetteerChecksum": compute_gazetteer_checksum(gaz),
        "experts": experts_json,
        "calibration": engine.export_calibration(),
        "emaEdges": ema_edges_json,
        "trustedPublicKeys": trusted_keys,
        "bundleChecksum": "",
        "bundleSignature": None,
        "signerExpertId": coordinator_keypair.expert_id if coordinator_keypair else None,
        "signerPublicKey": coordinator_keypair.public_key_hex if coordinator_keypair else None,
    }
    checksum = compute_bundle_checksum(bundle)
    bundle["bundleChecksum"] = checksum

    if coordinator_keypair is not None:
        sig_msg = f"mns.bundle.ed25519.v1|{bundle_version}|{checksum}"
        bundle["bundleSignature"] = sign_raw_message(coordinator_keypair, sig_msg)
    return bundle


def save_address_bundle(path: Path, bundle: Dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(bundle, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return path


def restore_address_bundle(
    bundle: Dict[str, Any],
    *,
    gazetteer: Optional[AddressGazetteer] = None,
    require_signature: bool = False,
    trusted_coordinator_pub_hex: Optional[str] = None,
) -> RestoredAddressRuntime:
    t0 = time.perf_counter()
    if bundle.get("schemaVersion") != BUNDLE_SCHEMA_VERSION:
        raise ValueError(f"不支持的 bundle schemaVersion: {bundle.get('schemaVersion')}")

    expected_cs = compute_bundle_checksum(bundle)
    if expected_cs != bundle.get("bundleChecksum"):
        raise ValueError("Bundle SHA-256 校验和不匹配（持久化快照已被篡改或损坏）")

    sig_verified = False
    bundle_sig = bundle.get("bundleSignature")
    signer_pub = trusted_coordinator_pub_hex or bundle.get("signerPublicKey")
    if bundle_sig and signer_pub:
        sig_msg = f"mns.bundle.ed25519.v1|{bundle['bundleVersion']}|{expected_cs}"
        sig_verified = verify_raw_message(signer_pub, sig_msg, bundle_sig)
        if not sig_verified:
            raise ValueError("Bundle Ed25519 数字签名验签失败！")
    elif require_signature:
        raise ValueError("Bundle 缺少必需的 Ed25519 数字签名！")

    gaz = gazetteer or load_address_gazetteer()
    experts: List[AddressSequenceTagger] = []
    for exp_d in bundle["experts"]:
        snap_d = exp_d["snapshot"]
        tagger = AddressSequenceTagger(
            expert_id=exp_d["expertId"],
            script_specialty=exp_d["scriptSpecialty"],
            hidden_dim=int(exp_d["hiddenDim"]),
            seed=1,
        )
        tagger.restore_snapshot(
            ModelSnapshot(
                weights=snap_d["weights"],
                biases=snap_d["biases"],
                model_version=snap_d["modelVersion"],
                known_tasks=list(snap_d["knownTasks"]),
                created_at=snap_d["createdAt"],
            )
        )
        experts.append(tagger)

    cal = bundle["calibration"]
    engine = AddressMultiExpertEngine(
        experts=experts,
        sparse_top1_threshold=float(cal.get("sparseTop1Threshold", 0.85)),
    )
    engine.load_calibration(cal)

    orch = AddressCotEmaOrchestrator(engine, gaz)
    if bundle.get("emaEdges"):
        orch.edges = {}
        orch.pruned_edges = []
        for edge_id, ed in bundle["emaEdges"].items():
            st = AddressEdgeState(
                edge_id=ed["edgeId"],
                expert_id=ed["expertId"],
                script=ed["script"],
                weight=float(ed["weight"]),
                active=bool(ed["active"]),
                total_calls=int(ed["totalCalls"]),
                success_count=int(ed["successCount"]),
                failure_count=int(ed["failureCount"]),
                pruned_at_step=ed.get("prunedAtStep"),
            )
            orch.edges[edge_id] = st
            if not st.active:
                orch.pruned_edges.append(edge_id)

    registry = TrustedKeyRegistry(bundle.get("trustedPublicKeys") or {})
    restore_ms = (time.perf_counter() - t0) * 1000.0
    return RestoredAddressRuntime(
        bundle_version=str(bundle["bundleVersion"]),
        bundle_checksum=expected_cs,
        signature_verified=sig_verified,
        restore_ms=restore_ms,
        engine=engine,
        cot=orch.cot,
        orchestrator=orch,
        registry=registry,
        raw_bundle=bundle,
    )


def load_address_bundle(
    path: Path,
    *,
    gazetteer: Optional[AddressGazetteer] = None,
    require_signature: bool = False,
    trusted_coordinator_pub_hex: Optional[str] = None,
) -> RestoredAddressRuntime:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return restore_address_bundle(
        raw,
        gazetteer=gazetteer,
        require_signature=require_signature,
        trusted_coordinator_pub_hex=trusted_coordinator_pub_hex,
    )


def _bump_minor(version: str) -> str:
    parts = version.lstrip("v").split(".")
    if len(parts) == 3 and all(p.isdigit() for p in parts):
        return f"v{parts[0]}.{int(parts[1]) + 1}.0"
    return f"{version}+1"


def hot_update_expert_in_runtime(
    runtime: RestoredAddressRuntime,
    *,
    expert_id: str,
    new_snapshot: ModelSnapshot,
    coordinator_keypair: Optional[Ed25519KeyPair] = None,
) -> Dict[str, Any]:
    """
    Atomically hot-swaps a single specialist expert's weights inside a live runtime
    (verifying layer dimensions & contract first) and returns the new versioned bundle.
    """
    if expert_id not in runtime.engine.experts:
        raise ValueError(f"未找到待热更新的专家: {expert_id}")
    target = runtime.engine.experts[expert_id]
    # Validate snapshot shape against target contract
    if (
        len(new_snapshot.weights) != len(target.layer_sizes) - 1
        or len(new_snapshot.weights[0][0]) != target.layer_sizes[0]
        or len(new_snapshot.weights[-1]) != target.layer_sizes[-1]
    ):
        raise ValueError("热更新快照维度与当前专家契约不匹配！")

    # Copy-on-Write atomic swap via staging clone
    staging = target.clone()
    staging.restore_snapshot(new_snapshot)
    target.restore_snapshot(staging.export_snapshot())

    next_ver = _bump_minor(runtime.bundle_version)
    new_bundle = build_address_bundle_dict(
        engine=runtime.engine,
        orchestrator=runtime.orchestrator,
        gazetteer=runtime.cot.gazetteer,
        registry=runtime.registry,
        bundle_version=next_ver,
        coordinator_keypair=coordinator_keypair,
    )
    runtime.bundle_version = next_ver
    runtime.bundle_checksum = new_bundle["bundleChecksum"]
    runtime.raw_bundle = new_bundle
    return new_bundle
