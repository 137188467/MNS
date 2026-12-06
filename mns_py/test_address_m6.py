from __future__ import annotations

import copy
import dataclasses
import json
import shutil
import subprocess
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from mns_py.address_bundle import (
    build_address_bundle_dict,
    compute_bundle_checksum,
    compute_gazetteer_checksum,
    hot_update_expert_in_runtime,
    load_address_bundle,
    restore_address_bundle,
    save_address_bundle,
)
from mns_py.address_lifecycle import AddressTransferGuard
from mns_py.address_server import (
    DEFAULT_BUNDLE_PATH,
    AddressHttpService,
    create_address_http_server,
    train_and_export_default_bundle,
)
from mns_py.address_tagger import AddressSequenceTagger, emit_sequence_knowledge_packet
from mns_py.crypto import packet_to_canonical_dict
from mns_py.ed25519_auth import (
    Ed25519KeyPair,
    PacketSignatureEnvelope,
    TrustedKeyRegistry,
    ed25519_public_key,
    ed25519_sign,
    ed25519_verify,
    sign_knowledge_packet,
    verify_knowledge_packet_signature,
)


class TestAddressM6(unittest.TestCase):
    """
    M6 (MNS 1.0 Engineering Acceptance) Verification Suite:
      1. RFC 8032 Ed25519 asymmetric digital signature & sender identity authentication
         (distinct from SHA-256 content checksum; rejects unsigned / spoofed / forged packets).
      2. Versioned bundle persistence (experts + calibration + gazetteer checksum + EMA edges
         + Ed25519 signature), tamper detection, sub-second restore, and atomic hot-update.
      3. Live Python HTTP/JSON batch address service (/health, /bundle/status, /parse,
         /parse_batch, /hot_update, error handling).
      4. End-to-end Python -> TypeScript signed bundle & Ed25519 packet verification +
         100% identical 4-step CoT predictions on the exported production bundle.
    """

    def test_01_rfc8032_ed25519_and_sender_authentication_guards(self) -> None:
        # Official RFC 8032 Section 7.1 Test Vector 1
        seed = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
        exp_pub = "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"
        exp_sig = (
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
            "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
        )
        pub = ed25519_public_key(seed)
        sig = ed25519_sign(seed, b"")
        self.assertEqual(pub.hex(), exp_pub)
        self.assertEqual(sig.hex(), exp_sig)
        self.assertTrue(ed25519_verify(pub, b"", sig))
        self.assertFalse(ed25519_verify(pub, b"tampered", sig))

        # KnowledgePacket sender identity authentication via AddressTransferGuard
        teacher = AddressSequenceTagger(expert_id="expert_zh_hans", script_specialty="zh_hans", hidden_dim=32, seed=1)
        student = AddressSequenceTagger(expert_id="student_zh_hant", script_specialty="zh_hant", hidden_dim=32, seed=2)
        pkt = emit_sequence_knowledge_packet(
            teacher=teacher,
            target_expert_id=student.expert_id,
            query_texts=["广东省深圳市南山区粤海街道高新南一道9号"],
            include_soft_probs=False,
        )

        kp_teacher = Ed25519KeyPair.from_deterministic_label(teacher.expert_id)
        kp_rogue = Ed25519KeyPair.from_deterministic_label("rogue_impostor")
        registry = TrustedKeyRegistry()
        registry.register(teacher.expert_id, kp_teacher.public_key_hex)

        valid_env = sign_knowledge_packet(pkt, kp_teacher)
        spoof_env = sign_knowledge_packet(pkt, kp_rogue)
        forged_env = PacketSignatureEnvelope(
            algorithm="Ed25519",
            signer_expert_id=valid_env.signer_expert_id,
            public_key_hex=valid_env.public_key_hex,
            signature_hex=("1" if valid_env.signature_hex[0] == "0" else "0") + valid_env.signature_hex[1:],
            signed_payload_digest=valid_env.signed_payload_digest,
        )

        self.assertTrue(verify_knowledge_packet_signature(pkt, valid_env, registry).valid)
        self.assertEqual(verify_knowledge_packet_signature(pkt, None, registry).code, "UNSIGNED_PACKET")
        self.assertEqual(verify_knowledge_packet_signature(pkt, spoof_env, registry).code, "UNTRUSTED_SENDER")
        self.assertEqual(verify_knowledge_packet_signature(pkt, forged_env, registry).code, "INVALID_SIGNATURE")

        guard = AddressTransferGuard(trusted_keys=registry, require_signature=True)
        self.assertTrue(guard.validate_sequence_packet(student, pkt, signature_envelope=valid_env).valid)
        self.assertFalse(guard.validate_sequence_packet(student, pkt, signature_envelope=None).valid)
        self.assertFalse(guard.validate_sequence_packet(student, pkt, signature_envelope=spoof_env).valid)
        self.assertFalse(guard.validate_sequence_packet(student, pkt, signature_envelope=forged_env).valid)

    def test_02_versioned_bundle_persistence_tamper_and_hot_update(self) -> None:
        self.assertTrue(DEFAULT_BUNDLE_PATH.exists(), "Pre-exported bundle should exist at public/assets/")
        coord_kp = Ed25519KeyPair.from_deterministic_label("coordinator_mns")

        # Fast sub-second recovery from disk
        rt = load_address_bundle(
            DEFAULT_BUNDLE_PATH,
            require_signature=True,
            trusted_coordinator_pub_hex=coord_kp.public_key_hex,
        )
        self.assertTrue(rt.signature_verified)
        self.assertLess(rt.restore_ms, 500.0)
        self.assertEqual(rt.bundle_version, "v1.0.0")
        self.assertEqual(len(rt.engine.experts), 4)

        # Tampering 1 single weight must fail SHA-256 integrity check
        tampered = copy.deepcopy(rt.raw_bundle)
        tampered["experts"][0]["snapshot"]["weights"][0][0][0] += 0.05
        with self.assertRaises(ValueError):
            restore_address_bundle(tampered, require_signature=True, trusted_coordinator_pub_hex=coord_kp.public_key_hex)

        # Tampering signature must fail Ed25519 check
        bad_sig = copy.deepcopy(rt.raw_bundle)
        s = bad_sig["bundleSignature"]
        bad_sig["bundleSignature"] = ("1" if s[0] == "0" else "0") + s[1:]
        with self.assertRaises(ValueError):
            restore_address_bundle(bad_sig, require_signature=True, trusted_coordinator_pub_hex=coord_kp.public_key_hex)

        # Incremental hot-update bumps version v1.0.0 -> v1.1.0 & persists cleanly
        old_snap = rt.engine.experts["expert_zh_hans"].export_snapshot()
        updated_snap = dataclasses.replace(old_snap, model_version="v1.1.0")
        new_bundle = hot_update_expert_in_runtime(
            rt,
            expert_id="expert_zh_hans",
            new_snapshot=updated_snap,
            coordinator_keypair=coord_kp,
        )
        self.assertEqual(new_bundle["bundleVersion"], "v1.1.0")
        with tempfile.TemporaryDirectory() as td:
            p = save_address_bundle(Path(td) / "bundle_v1_1.json", new_bundle)
            rt2 = load_address_bundle(p, require_signature=True, trusted_coordinator_pub_hex=coord_kp.public_key_hex)
            self.assertEqual(rt2.bundle_version, "v1.1.0")
            self.assertTrue(rt2.signature_verified)

    def test_03_http_json_batch_service_end_to_end(self) -> None:
        coord_kp = Ed25519KeyPair.from_deterministic_label("coordinator_mns")
        rt = load_address_bundle(
            DEFAULT_BUNDLE_PATH,
            require_signature=True,
            trusted_coordinator_pub_hex=coord_kp.public_key_hex,
        )
        service = AddressHttpService(rt, bundle_path=None, coordinator_keypair=coord_kp)

        def _req(method: str, path: str, body: dict | None = None):
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else b""
            return service.dispatch_request(method, path, raw)

        st, health = _req("GET", "/health")
        self.assertEqual(st, 200)
        self.assertEqual(health["status"], "ok")
        self.assertTrue(health["signatureVerified"])

        st, bstat = _req("GET", "/bundle/status")
        self.assertEqual(st, 200)
        self.assertEqual(len(bstat["experts"]), 4)

        st, single = _req(
            "POST",
            "/parse",
            {"text": "南山区粤海街到高新南一道９号３冻502室518057（放丰巢快递柜）"},
        )
        self.assertEqual(st, 200)
        self.assertEqual(single["standardizedFields"].get("ADMIN1"), "广东省")
        self.assertEqual(single["standardizedFields"].get("ADMIN2"), "深圳市")
        self.assertEqual(len(single["trace"]["steps"]), 4)

        batch_texts = [
            "江苏省南京市鼓楼区湖南路街道中山北路18号3栋502室210009",
            "700臺灣臺南市中西區赤嵌里民生路一段28號7樓之2",
            "香港新界荃灣區青山公路68號嘉湖山莊翠湖居3座11樓E室林先生轉交 +852 9234 5678",
            "澳門氹仔嘉模堂區地堡街45號3樓A座",
            "FL 8 RM 804 221B WACKER DR MELBOURNE VIC 3000 AUSTRALIA Tel: (415) 555-0192",
            "HK 新界 屯門區 Castle Peak Rd 388號 Block 2 Flat 16C 999077",
        ]
        st, batch = _req("POST", "/parse_batch", {"texts": batch_texts, "strategy": "top2_gating"})
        self.assertEqual(st, 200)
        self.assertEqual(batch["count"], 6)
        self.assertLess(batch["avgLatencyMs"], 8.0)

        # Validation error handling (400 / 404)
        st_bad, _ = _req("POST", "/parse", {"text": ""})
        self.assertEqual(st_bad, 400)
        st_404, _ = _req("GET", "/unknown")
        self.assertEqual(st_404, 404)

        # Live hot_update endpoint
        snap = rt.engine.experts["expert_en"].export_snapshot()
        st, upd = _req(
            "POST",
            "/hot_update",
            {
                "expertId": "expert_en",
                "snapshot": {
                    "weights": snap.weights,
                    "biases": snap.biases,
                    "modelVersion": "v1.1.0",
                    "knownTasks": list(snap.known_tasks),
                    "createdAt": snap.created_at,
                },
            },
        )
        self.assertEqual(st, 200)
        self.assertEqual(upd["status"], "UPDATED")
        self.assertEqual(upd["bundleVersion"], "v1.1.0")

        # Also verify ThreadingHTTPServer factory binds cleanly when TCP loopback is permitted
        try:
            server = create_address_http_server(service, host="127.0.0.1", port=0)
            server.server_close()
        except OSError:
            pass

    def test_04_python_exported_signed_bundle_verified_and_identical_in_ts(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        npx_bin = shutil.which("npx") or shutil.which("npx.cmd")
        if npx_bin is None:
            self.skipTest("npx not available")

        coord_kp = Ed25519KeyPair.from_deterministic_label("coordinator_mns")
        rt = load_address_bundle(
            DEFAULT_BUNDLE_PATH,
            require_signature=True,
            trusted_coordinator_pub_hex=coord_kp.public_key_hex,
        )

        # Also create a Python Ed25519-signed KnowledgePacket to verify cross-language auth in TS!
        teacher = rt.engine.experts["expert_zh_hans"]
        kp_teacher = Ed25519KeyPair.from_deterministic_label(teacher.expert_id)
        pkt = emit_sequence_knowledge_packet(
            teacher=teacher,
            target_expert_id="expert_zh_hant",
            query_texts=["江苏省南京市鼓楼区湖南路街道中山北路18号3栋502室210009"],
            include_soft_probs=False,
        )
        env = sign_knowledge_packet(pkt, kp_teacher)

        probe_texts = [
            "南山区粤海街到高新南一道９号３冻502室518057（放丰巢快递柜）",
            "700臺灣臺南市中西區赤嵌里民生路一段28號7樓之2",
            "香港新界荃灣區青山公路68號嘉湖山莊翠湖居3座11樓E室林先生轉交 +852 9234 5678",
            "澳門氹仔嘉模堂區地堡街45號3樓A座",
            "FL 8 RM 804 221B WACKER DR MELBOURNE VIC 3000 AUSTRALIA Tel: (415) 555-0192",
            "HK 新界 屯門區 Castle Peak Rd 388號 Block 2 Flat 16C 999077",
        ]

        payload = {
            "bundleParity": {
                "bundlePath": str(DEFAULT_BUNDLE_PATH),
                "trustedCoordinatorPubHex": coord_kp.public_key_hex,
                "texts": probe_texts,
                "signedPacketCheck": {
                    "packet": packet_to_canonical_dict(pkt),
                    "envelope": {
                        "algorithm": env.algorithm,
                        "signerExpertId": env.signer_expert_id,
                        "publicKeyHex": env.public_key_hex,
                        "signatureHex": env.signature_hex,
                        "signedPayloadDigest": env.signed_payload_digest,
                    },
                    "trustedKeys": {teacher.expert_id: kp_teacher.public_key_hex},
                },
            }
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as tmp:
            json.dump(payload, tmp, ensure_ascii=False)
            tmp_path = Path(tmp.name)

        try:
            proc = subprocess.run(
                [npx_bin, "tsx", "src/mns/crossImplCli.ts", str(tmp_path)],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=60,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"TS CLI failed: {proc.stderr}")
            ts_b = json.loads(proc.stdout)["bundleResult"]
        finally:
            tmp_path.unlink(missing_ok=True)

        # 1. Bundle SHA-256, Gazetteer SHA-256 & Ed25519 signature cross-verified!
        self.assertEqual(ts_b["bundleChecksum"], rt.bundle_checksum)
        self.assertEqual(ts_b["gazetteerChecksum"], compute_gazetteer_checksum())
        self.assertTrue(ts_b["signatureVerified"])
        self.assertTrue(ts_b["packetSigValid"])
        self.assertFalse(ts_b["packetTamperSigValid"])
        self.assertLess(ts_b["restoreMs"], 500.0)

        # 2. 100% bit-identical 4-step CoT predictions across Python and TypeScript/Browser!
        for text, ts_pred in zip(probe_texts, ts_b["predictions"]):
            py_res = rt.cot.parse(text)
            self.assertEqual(ts_pred["tags"], py_res.tags, text)
            py_spans = [
                {"slot": s.slot, "start": s.start, "end": s.end, "text": s.text}
                for s in py_res.spans
            ]
            self.assertEqual(ts_pred["spans"], py_spans, text)
            self.assertEqual(ts_pred["standardizedFields"], py_res.standardized_fields, text)
            self.assertEqual(ts_pred["inferredFields"], py_res.inferred_fields, text)
            self.assertEqual(ts_pred["bilingualRoadAlt"], py_res.bilingual_road_alt, text)


if __name__ == "__main__":
    unittest.main()
