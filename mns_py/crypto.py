from __future__ import annotations

import hashlib
import json
from typing import List, Optional

from .types import ReasoningTrace, Sample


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
    visited_experts: List[str],
    samples: List[Sample],
    reasoning_traces: Optional[List[ReasoningTrace]] = None,
) -> str:
    """
    Computes deterministic SHA-256 checksum over canonical KnowledgePacket payload.
    When reasoning_traces is attached (knowledge_type == "reasoning_trace"),
    all intermediate step outputs are included in the canonical digest so any
    tampering with intermediate CoT steps invalidates the packet checksum.
    Note: Verifies payload integrity only; not a replacement for asymmetric PKI signatures.
    """
    payload = {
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
        "visitedExperts": visited_experts,
        "samples": [
            [
                round(float(s.x[0]), 8),
                round(float(s.x[1]), 8),
                round(float(s.y), 8),
            ]
            for s in samples
        ],
    }
    if reasoning_traces is not None:
        payload["reasoningTraces"] = [
            {
                "chainId": tr.chain_id,
                "finalOutput": round(float(tr.final_output), 8),
                "steps": [
                    [
                        st.step_id,
                        st.output_key,
                        round(float(st.final_value), 8),
                        bool(st.verified),
                    ]
                    for st in tr.steps
                ],
            }
            for tr in reasoning_traces
        ]
    canonical = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
