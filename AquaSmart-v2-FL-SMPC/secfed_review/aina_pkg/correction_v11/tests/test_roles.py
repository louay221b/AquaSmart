import sys
import unittest
from pathlib import Path

import numpy as np
from cryptography.hazmat.primitives.asymmetric import ed25519

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roles import sum_at_coordinator
from settings import SecureAggregationError, SecureClient, SecureServer


class TestPeer:
    sent_bytes = 0
    received_bytes = 0

    def __init__(self, announcement, upload):
        self.packets = {"announce": announcement, "upload": upload}
        self.outputs = []

    def receive(self, kind, field):
        return self.packets[kind]

    def send(self, message):
        self.outputs.append(message)


class TrustBoundaryTest(unittest.TestCase):
    session = "test-fixed-roster"

    def setup_round(self):
        names = ("pond-a", "pond-b", "pond-c")
        signing_keys = {name: ed25519.Ed25519PrivateKey.generate() for name in names}
        keys = {name: key.public_key().public_bytes_raw() for name, key in signing_keys.items()}
        clients = {name: SecureClient(name, signing_key=signing_keys[name]) for name in names}
        roster = [clients[name].start_round(self.session) for name in names]
        peers = {
            name: TestPeer(
                announcement, clients[name].mask_update(
                    np.array([index, 2.0]), roster, keys, names, 2,
                ),
            )
            for index, (name, announcement) in enumerate(zip(names, roster), start=1)
        }
        return peers, keys

    def test_preprovisioned_keys_and_sum(self):
        peers, keys = self.setup_round()
        summed, info = sum_at_coordinator(peers, SecureServer(keys, 2), self.session)
        np.testing.assert_array_equal(summed, [6.0, 6.0])
        self.assertEqual(info["n_masked_uploads"], 3)

    def test_rejects_an_extra_unmasked_field_without_aggregate(self):
        peers, keys = self.setup_round()
        peers["pond-b"].packets["upload"]["plaintext"] = [2.0, 2.0]
        with self.assertRaises(SecureAggregationError):
            sum_at_coordinator(peers, SecureServer(keys, 2), self.session)
        self.assertTrue(all([item["kind"] for item in peer.outputs] == ["roster"]
                            for peer in peers.values()))

    def test_rejects_substituted_pinned_identity_without_aggregate(self):
        peers, keys = self.setup_round()
        keys["pond-b"] = ed25519.Ed25519PrivateKey.generate().public_key().public_bytes_raw()
        with self.assertRaises(SecureAggregationError):
            sum_at_coordinator(peers, SecureServer(keys, 2), self.session)
        self.assertTrue(all([item["kind"] for item in peer.outputs] == ["roster"]
                            for peer in peers.values()))
