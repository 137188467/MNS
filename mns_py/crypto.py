from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
from typing import Any, Dict, List, Optional, Sequence

from .types import (
    KnowledgePacket,
    ProvenanceEntry,
    ReasoningStep,
    ReasoningTrace,
    Sample,
    SequenceKnowledgeSample,
)

_QUANT_8 = Decimal("0.00000001")


def _fmt8(value: float) -> str:
    """
    Canonical 8-decimal string formatting matching JS Number.prototype.toFixed(8),
    eliminating cross-language JSON float serialization differences (e.g. 0.0 vs 0,
    -0.0 vs 0.0, 1e-05 vs 0.00001).
    """
    f = float(value)
    if abs(f) < 0.5e-8:
        return "0.00000000"
    q = Decimal.from_float(f).quantize(_QUANT_8, rounding=ROUND_HALF_UP)
    if q == 0:
        return "0.00000000"
    return format(q, "f")


def compute_packet_checksum(
    *,
    packet_id: str,
    source_expert_id: str,
    target_expert_id: str,
    model_version: str,
    parent_knowledge_id: Optional[str],
    knowledge_type: str,
    task_label: str,
    created_at: str,
    hop_count: int,
    max_hops: int,
    visited_experts: Sequence[str],
    samples: Sequence[Sample],
    reasoning_traces: Optional[Sequence[ReasoningTrace]] = None,
    sequence_samples: Optional[Sequence[SequenceKnowledgeSample]] = None,
) -> str:
    """
    Computes deterministic SHA-256 checksum over canonical KnowledgePacket payload.
    When reasoning_traces is attached (knowledge_type == "reasoning_trace"),
    all intermediate step outputs are included in the canonical digest so any
    tampering with intermediate CoT steps invalidates the packet checksum.
    Note: Verifies payload integrity only; not a replacement for asymmetric PKI signatures.
    """
    payload: Dict[str, Any] = {
        "packetId": packet_id,
        "sourceExpertId": source_expert_id,
        "targetExpertId": target_expert_id,
        "modelVersion": model_version,
        "parentKnowledgeId": parent_knowledge_id,
        "knowledgeType": knowledge_type,
        "taskLabel": task_label,
        "createdAt": created_at,
        "hopCount": hop_count,
        "maxHops": max_hops,
        "visitedExperts": list(visited_experts),
        "samples": [
            [
                _fmt8(s.x[0]),
                _fmt8(s.x[1]),
                _fmt8(s.y),
            ]
            for s in samples
        ],
    }
    if reasoning_traces is not None:
        payload["reasoningTraces"] = [
            {
                "chainId": tr.chain_id,
                "finalOutput": _fmt8(tr.final_output),
                "steps": [
                    [
                        st.step_id,
                        st.output_key,
                        _fmt8(st.final_value),
                        bool(st.verified),
                    ]
                    for st in tr.steps
                ],
            }
            for tr in reasoning_traces
        ]
    if sequence_samples is not None:
        payload["sequenceSamples"] = [
            {
                "text": seq.text,
                "tokens": list(seq.tokens),
                "tokenTags": list(seq.token_tags),
            }
            for seq in sequence_samples
        ]
    canonical = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def packet_to_canonical_dict(packet: KnowledgePacket) -> Dict[str, Any]:
    """Serializes a KnowledgePacket into the unified camelCase cross-language JSON schema."""
    data: Dict[str, Any] = {
        "packetId": packet.packet_id,
        "sourceExpertId": packet.source_expert_id,
        "targetExpertId": packet.target_expert_id,
        "modelVersion": packet.model_version,
        "parentKnowledgeId": packet.parent_knowledge_id,
        "provenanceChain": [
            {
                "expertId": e.expert_id,
                "packetId": e.packet_id,
                "modelVersion": e.model_version,
                "hop": e.hop,
                "taskLabel": e.task_label,
                "createdAt": e.created_at,
                "checksum": e.checksum,
            }
            for e in packet.provenance_chain
        ],
        "knowledgeType": packet.knowledge_type,
        "taskLabel": packet.task_label,
        "createdAt": packet.created_at,
        "hopCount": packet.hop_count,
        "maxHops": packet.max_hops,
        "visitedExperts": list(packet.visited_experts),
        "samples": [{"x": [s.x[0], s.x[1]], "y": s.y} for s in packet.samples],
        "checksum": packet.checksum,
    }
    if packet.reasoning_traces is not None:
        data["reasoningTraces"] = [
            {
                "chainId": tr.chain_id,
                "initialInputs": dict(tr.initial_inputs),
                "steps": [
                    {
                        "stepIndex": st.step_index,
                        "stepId": st.step_id,
                        "description": st.description,
                        "inputKeys": list(st.input_keys),
                        "inputValues": list(st.input_values),
                        "outputKey": st.output_key,
                        "rawOutput": st.raw_output,
                        "finalValue": st.final_value,
                        "expertId": st.expert_id,
                        "expertCalls": st.expert_calls,
                        "verified": st.verified,
                        "backtracked": st.backtracked,
                        "fallbackReason": st.fallback_reason,
                        "latencyUs": st.latency_us,
                        "failedCandidates": list(st.failed_candidates),
                    }
                    for st in tr.steps
                ],
                "scratchpad": dict(tr.scratchpad),
                "finalOutput": tr.final_output,
                "totalExpertCalls": tr.total_expert_calls,
                "backtrackCount": tr.backtrack_count,
                "allStepsVerified": tr.all_steps_verified,
                "totalLatencyUs": tr.total_latency_us,
            }
            for tr in packet.reasoning_traces
        ]
    return data


def packet_from_canonical_dict(data: Dict[str, Any]) -> KnowledgePacket:
    """Deserializes a KnowledgePacket from the unified cross-language JSON schema."""
    traces: Optional[List[ReasoningTrace]] = None
    if data.get("reasoningTraces") is not None:
        traces = [
            ReasoningTrace(
                chain_id=str(tr["chainId"]),
                initial_inputs={k: float(v) for k, v in tr.get("initialInputs", {}).items()},
                steps=[
                    ReasoningStep(
                        step_index=int(st["stepIndex"]),
                        step_id=str(st["stepId"]),
                        description=str(st.get("description", "")),
                        input_keys=list(st.get("inputKeys", [])),
                        input_values=[float(v) for v in st.get("inputValues", [])],
                        output_key=str(st["outputKey"]),
                        raw_output=float(st.get("rawOutput", st["finalValue"])),
                        final_value=float(st["finalValue"]),
                        expert_id=str(st.get("expertId", "")),
                        expert_calls=int(st.get("expertCalls", 1)),
                        verified=bool(st["verified"]),
                        backtracked=bool(st.get("backtracked", False)),
                        fallback_reason=st.get("fallbackReason"),
                        latency_us=float(st.get("latencyUs", 0.0)),
                        failed_candidates=list(st.get("failedCandidates", [])),
                    )
                    for st in tr["steps"]
                ],
                scratchpad={k: float(v) for k, v in tr.get("scratchpad", {}).items()},
                final_output=float(tr["finalOutput"]),
                total_expert_calls=int(tr.get("totalExpertCalls", len(tr["steps"]))),
                backtrack_count=int(tr.get("backtrackCount", 0)),
                all_steps_verified=bool(tr["allStepsVerified"]),
                total_latency_us=float(tr.get("totalLatencyUs", 0.0)),
            )
            for tr in data["reasoningTraces"]
        ]

    return KnowledgePacket(
        packet_id=str(data["packetId"]),
        source_expert_id=str(data["sourceExpertId"]),
        target_expert_id=str(data["targetExpertId"]),
        model_version=str(data["modelVersion"]),
        parent_knowledge_id=data.get("parentKnowledgeId"),
        provenance_chain=tuple(
            ProvenanceEntry(
                expert_id=str(e["expertId"]),
                packet_id=str(e["packetId"]),
                model_version=str(e["modelVersion"]),
                hop=int(e["hop"]),
                task_label=str(e["taskLabel"]),
                created_at=str(e["createdAt"]),
                checksum=str(e["checksum"]),
            )
            for e in data.get("provenanceChain", [])
        ),
        knowledge_type=data["knowledgeType"],
        task_label=data["taskLabel"],
        created_at=str(data["createdAt"]),
        hop_count=int(data["hopCount"]),
        max_hops=int(data["maxHops"]),
        visited_experts=tuple(str(v) for v in data.get("visitedExperts", [])),
        samples=tuple(
            Sample(x=(float(s["x"][0]), float(s["x"][1])), y=float(s["y"]))
            for s in data.get("samples", [])
        ),
        checksum=str(data["checksum"]),
        reasoning_traces=tuple(traces) if traces is not None else None,
    )
