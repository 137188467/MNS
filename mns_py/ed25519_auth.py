from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from .types import KnowledgePacket

# =============================================================================
# Pure-Python RFC 8032 Ed25519 Implementation (Zero external dependencies)
# =============================================================================
_P = (1 << 255) - 19
_L = (1 << 252) + 27742317777372353535851937790883648493
_D = (-121665 * pow(121666, _P - 2, _P)) % _P
_I = pow(2, (_P - 1) // 4, _P)


def _sha512(data: bytes) -> bytes:
    return hashlib.sha512(data).digest()


def _recover_x(y: int, sign: int) -> Optional[int]:
    if y >= _P:
        return None
    x2 = ((y * y - 1) * pow(_D * y * y + 1, _P - 2, _P)) % _P
    if x2 == 0:
        return None if sign else 0
    x = pow(x2, (_P + 3) // 8, _P)
    if (x * x - x2) % _P != 0:
        x = (x * _I) % _P
    if (x * x - x2) % _P != 0:
        return None
    if (x & 1) != sign:
        x = _P - x
    return x


_BY = (4 * pow(5, _P - 2, _P)) % _P
_BX = _recover_x(_BY, 0)
assert _BX is not None
_B = (_BX, _BY, 1, (_BX * _BY) % _P)
_NEUTRAL = (0, 1, 1, 0)


def _point_add(
    p1: Tuple[int, int, int, int], p2: Tuple[int, int, int, int]
) -> Tuple[int, int, int, int]:
    x1, y1, z1, t1 = p1
    x2, y2, z2, t2 = p2
    a = ((y1 - x1) * (y2 - x2)) % _P
    b = ((y1 + x1) * (y2 + x2)) % _P
    c = (2 * t1 * t2 * _D) % _P
    d = (2 * z1 * z2) % _P
    e = (b - a) % _P
    f = (d - c) % _P
    g = (d + c) % _P
    h = (b + a) % _P
    return ((e * f) % _P, (g * h) % _P, (f * g) % _P, (e * h) % _P)


def _scalar_mul(s: int, pt: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    res = _NEUTRAL
    cur = pt
    k = s
    while k > 0:
        if k & 1:
            res = _point_add(res, cur)
        cur = _point_add(cur, cur)
        k >>= 1
    return res


def _encode_point(pt: Tuple[int, int, int, int]) -> bytes:
    x, y, z, _ = pt
    zi = pow(z, _P - 2, _P)
    xn = (x * zi) % _P
    yn = (y * zi) % _P
    bits = yn | ((xn & 1) << 255)
    return bits.to_bytes(32, "little")


def _decode_point(raw: bytes) -> Optional[Tuple[int, int, int, int]]:
    if len(raw) != 32:
        return None
    bits = int.from_bytes(raw, "little")
    y = bits & ((1 << 255) - 1)
    sign = (bits >> 255) & 1
    x = _recover_x(y, sign)
    if x is None:
        return None
    return (x, y, 1, (x * y) % _P)


def _clamp_scalar(h_prefix: bytes) -> int:
    arr = bytearray(h_prefix)
    arr[0] &= 248
    arr[31] &= 63
    arr[31] |= 64
    return int.from_bytes(arr, "little")


def ed25519_public_key(seed32: bytes) -> bytes:
    if len(seed32) != 32:
        raise ValueError("Ed25519 private seed must be 32 bytes.")
    h = _sha512(seed32)
    a = _clamp_scalar(h[:32])
    return _encode_point(_scalar_mul(a, _B))


def ed25519_sign(seed32: bytes, message: bytes) -> bytes:
    if len(seed32) != 32:
        raise ValueError("Ed25519 private seed must be 32 bytes.")
    h = _sha512(seed32)
    a = _clamp_scalar(h[:32])
    prefix = h[32:]
    pub = _encode_point(_scalar_mul(a, _B))

    r = int.from_bytes(_sha512(prefix + message), "little") % _L
    r_bytes = _encode_point(_scalar_mul(r, _B))
    k = int.from_bytes(_sha512(r_bytes + pub + message), "little") % _L
    s = (r + k * a) % _L
    return r_bytes + s.to_bytes(32, "little")


def ed25519_verify(public_key: bytes, message: bytes, signature: bytes) -> bool:
    if len(public_key) != 32 or len(signature) != 64:
        return False
    a_pt = _decode_point(public_key)
    r_pt = _decode_point(signature[:32])
    if a_pt is None or r_pt is None:
        return False
    s = int.from_bytes(signature[32:], "little")
    if s >= _L:
        return False
    k = int.from_bytes(_sha512(signature[:32] + public_key + message), "little") % _L
    lhs = _scalar_mul(s, _B)
    rhs = _point_add(r_pt, _scalar_mul(k, a_pt))
    return _encode_point(lhs) == _encode_point(rhs)


# =============================================================================
# MNS 1.0 Sender Identity Authentication Primitives
# =============================================================================

@dataclass(frozen=True)
class Ed25519KeyPair:
    expert_id: str
    private_key_hex: str
    public_key_hex: str

    @classmethod
    def generate(cls, expert_id: str) -> "Ed25519KeyPair":
        seed = secrets.token_bytes(32)
        pub = ed25519_public_key(seed)
        return cls(
            expert_id=expert_id,
            private_key_hex=seed.hex(),
            public_key_hex=pub.hex(),
        )

    @classmethod
    def from_seed_hex(cls, expert_id: str, seed_hex: str) -> "Ed25519KeyPair":
        seed = bytes.fromhex(seed_hex)
        pub = ed25519_public_key(seed)
        return cls(
            expert_id=expert_id,
            private_key_hex=seed.hex(),
            public_key_hex=pub.hex(),
        )

    @classmethod
    def from_deterministic_label(cls, expert_id: str, salt: str = "mns-1.0-key") -> "Ed25519KeyPair":
        seed = hashlib.sha256(f"{salt}:{expert_id}".encode("utf-8")).digest()
        pub = ed25519_public_key(seed)
        return cls(
            expert_id=expert_id,
            private_key_hex=seed.hex(),
            public_key_hex=pub.hex(),
        )


@dataclass(frozen=True)
class PacketSignatureEnvelope:
    algorithm: str  # "Ed25519"
    signer_expert_id: str
    public_key_hex: str
    signature_hex: str
    signed_payload_digest: str


@dataclass(frozen=True)
class SignatureVerificationResult:
    valid: bool
    code: Optional[str]  # None | "UNSIGNED_PACKET" | "UNTRUSTED_SENDER" | "INVALID_SIGNATURE"
    reason: str


class TrustedKeyRegistry:
    """Maps trusted sender `expert_id -> Ed25519 public_key_hex` for identity authentication."""

    def __init__(self, initial: Optional[Dict[str, str]] = None) -> None:
        self._keys: Dict[str, str] = dict(initial or {})

    def register(self, expert_id: str, public_key_hex: str) -> None:
        if len(bytes.fromhex(public_key_hex)) != 32:
            raise ValueError("Invalid Ed25519 public key length.")
        self._keys[expert_id] = public_key_hex.lower()

    def revoke(self, expert_id: str) -> None:
        self._keys.pop(expert_id, None)

    def get(self, expert_id: str) -> Optional[str]:
        return self._keys.get(expert_id)

    def export_dict(self) -> Dict[str, str]:
        return dict(self._keys)


def canonical_signing_message(
    *,
    packet_id: str,
    source_expert_id: str,
    target_expert_id: str,
    task_label: str,
    checksum: str,
    created_at: str,
) -> bytes:
    """
    Canonical domain-separated signing payload separating sender identity authentication
    from SHA-256 content checksum integrity.
    """
    msg = f"mns.ed25519.v1|{packet_id}|{source_expert_id}|{target_expert_id}|{task_label}|{checksum}|{created_at}"
    return msg.encode("utf-8")


def sign_knowledge_packet(
    packet: KnowledgePacket,
    keypair: Ed25519KeyPair,
) -> PacketSignatureEnvelope:
    msg = canonical_signing_message(
        packet_id=packet.packet_id,
        source_expert_id=packet.source_expert_id,
        target_expert_id=packet.target_expert_id,
        task_label=packet.task_label,
        checksum=packet.checksum,
        created_at=packet.created_at,
    )
    sig = ed25519_sign(bytes.fromhex(keypair.private_key_hex), msg)
    return PacketSignatureEnvelope(
        algorithm="Ed25519",
        signer_expert_id=keypair.expert_id,
        public_key_hex=keypair.public_key_hex,
        signature_hex=sig.hex(),
        signed_payload_digest=hashlib.sha256(msg).hexdigest(),
    )


def verify_knowledge_packet_signature(
    packet: KnowledgePacket,
    envelope: Optional[PacketSignatureEnvelope],
    registry: TrustedKeyRegistry,
) -> SignatureVerificationResult:
    if envelope is None:
        return SignatureVerificationResult(
            valid=False,
            code="UNSIGNED_PACKET",
            reason="缺少发送者 Ed25519 数字签名",
        )
    if envelope.algorithm != "Ed25519":
        return SignatureVerificationResult(
            valid=False,
            code="INVALID_SIGNATURE",
            reason=f"不支持的签名算法: {envelope.algorithm}",
        )
    if envelope.signer_expert_id != packet.source_expert_id:
        return SignatureVerificationResult(
            valid=False,
            code="UNTRUSTED_SENDER",
            reason=f"签名者身份不匹配: packet.source={packet.source_expert_id}, signer={envelope.signer_expert_id}",
        )
    trusted_pub = registry.get(packet.source_expert_id)
    if trusted_pub is None:
        return SignatureVerificationResult(
            valid=False,
            code="UNTRUSTED_SENDER",
            reason=f"发送者 '{packet.source_expert_id}' 未在受信公钥注册表中登记",
        )
    if trusted_pub.lower() != envelope.public_key_hex.lower():
        return SignatureVerificationResult(
            valid=False,
            code="UNTRUSTED_SENDER",
            reason=f"发送者 '{packet.source_expert_id}' 公钥与受信注册表不一致（疑似冒充）",
        )

    msg = canonical_signing_message(
        packet_id=packet.packet_id,
        source_expert_id=packet.source_expert_id,
        target_expert_id=packet.target_expert_id,
        task_label=packet.task_label,
        checksum=packet.checksum,
        created_at=packet.created_at,
    )
    try:
        ok = ed25519_verify(
            bytes.fromhex(trusted_pub),
            msg,
            bytes.fromhex(envelope.signature_hex),
        )
    except ValueError:
        ok = False
    if not ok:
        return SignatureVerificationResult(
            valid=False,
            code="INVALID_SIGNATURE",
            reason="Ed25519 非对称验签失败（签名伪造或内容被篡改）",
        )
    return SignatureVerificationResult(valid=True, code=None, reason="Ed25519 身份验签通过")


def sign_raw_message(keypair: Ed25519KeyPair, message: str) -> str:
    return ed25519_sign(bytes.fromhex(keypair.private_key_hex), message.encode("utf-8")).hex()


def verify_raw_message(public_key_hex: str, message: str, signature_hex: str) -> bool:
    try:
        return ed25519_verify(
            bytes.fromhex(public_key_hex),
            message.encode("utf-8"),
            bytes.fromhex(signature_hex),
        )
    except ValueError:
        return False
