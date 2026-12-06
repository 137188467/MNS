from __future__ import annotations

import hashlib
import json
from typing import List, Optional

from .types import Sample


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
) -> str:
    """
    Computes deterministic SHA-256 checksum over canonical KnowledgePacket payload.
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
    canonical = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
