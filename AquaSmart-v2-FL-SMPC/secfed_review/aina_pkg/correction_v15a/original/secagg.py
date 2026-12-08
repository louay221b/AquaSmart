"""Re-implementation of the SecFed authenticated pairwise-masked modular aggregation as specified in the paper
(Ed25519 signatures, per-round X25519, HKDF-SHA256 with transcript digest, ChaCha20 keystream mod pi, fixed-point quantization,
signed corrections for absent sites). Sites and coordinator exchange serialized bytes; the coordinator object only ever
touches announcements, masked uploads and corrections. This is NOT the audited V14 service stack (not available here);
it is an in-process, spec-faithful re-implementation for validating the sum-only layer."""
import os, hashlib, struct
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms
from cryptography.exceptions import InvalidSignature

PI = (1 << 61) - 1
RAW = serialization.Encoding.Raw, serialization.PublicFormat.Raw
def pub_bytes(k): return k.public_key().public_bytes(*RAW)

def centered(x): return x - PI if x > PI // 2 else x

class Site:
    def __init__(self, idx, ctx=b'secfed-v1'):
        self.idx = idx; self.ctx = ctx
        self.sk = Ed25519PrivateKey.generate(); self.vk = pub_bytes(self.sk)
        self.bytes_sent = 0; self.bytes_recv = 0; self.used = set()
    def announce(self, rnd):
        self.x = X25519PrivateKey.generate(); X = pub_bytes(self.x)
        msg = self.ctx + rnd + struct.pack('>I', self.idx) + X
        sig = self.sk.sign(msg); out = struct.pack('>I', self.idx) + X + sig
        self.bytes_sent += len(out); return out
    def receive_roster(self, rnd, roster_bytes, vks, d, S):
        self.bytes_recv += len(roster_bytes)
        entries = {}
        for i in range(0, len(roster_bytes), 4 + 32 + 64):
            idx = struct.unpack('>I', roster_bytes[i:i+4])[0]; X = roster_bytes[i+4:i+36]; sig = roster_bytes[i+36:i+100]
            Ed25519PublicKey.from_public_bytes(vks[idx]).verify(sig, self.ctx + rnd + struct.pack('>I', idx) + X)  # raises on forgery
            entries[idx] = X
        self.roster = entries; self.rnd = rnd; self.d = d; self.S = S
        self.h = hashlib.sha256(self.ctx + rnd + roster_bytes + struct.pack('>IQQ', d, S, PI)).digest()
    def _mask(self, j):
        s = self.x.exchange(X25519PublicKey.from_public_bytes(self.roster[j]))
        a, b = min(self.idx, j), max(self.idx, j)
        key = HKDF(hashes.SHA256(), 32, salt=self.h, info=b'mask' + struct.pack('>II', a, b)).derive(s)
        ks = Cipher(algorithms.ChaCha20(key, b'\x00' * 16), mode=None).encryptor().update(b'\x00' * (8 * self.d))
        return [int.from_bytes(ks[8*t:8*t+8], 'little') % PI for t in range(self.d)]
    def upload(self, u, M, stat_id=None, min_roster=2):
        assert len(u) == self.d
        if len(self.roster) < min_roster: raise PermissionError('roster below site policy')
        if stat_id is not None:
            if stat_id in self.used: raise PermissionError('statistic already released once (single-use policy)')
            self.used.add(stat_id)
        q = []
        for x in u:
            if not (x == x) or abs(x) > M: raise ValueError('contribution rejected by quantizer')
            q.append(int(round(x * self.S)) % PI)
        for j in self.roster:
            if j == self.idx: continue
            m = self._mask(j); sg = 1 if self.idx < j else -1
            q = [(a + sg * b) % PI for a, b in zip(q, m)]
        out = struct.pack('>I', self.idx) + b''.join(v.to_bytes(8, 'little') for v in q)
        sig = self.sk.sign(self.h + out); out += sig; self.bytes_sent += len(out); return out
    def correction(self, absent):
        c = [0] * self.d
        for j in absent:
            m = self._mask(j); sg = 1 if self.idx < j else -1
            c = [(a - sg * b) % PI for a, b in zip(c, m)]
        out = struct.pack('>I', self.idx) + b''.join(v.to_bytes(8, 'little') for v in c)
        sig = self.sk.sign(self.h + b'corr' + out); out += sig; self.bytes_sent += len(out); return out

class Coordinator:
    """Sees only announcements, masked uploads and corrections."""
    def __init__(self): self.view = []
    def roster(self, anns):
        self.view += anns; return b''.join(anns)

def secure_sum(vectors, S=10**10, M=1e6, drop=(), rnd=None, sites=None, stats=None, stat_id=None, min_roster=2):
    """vectors: dict idx -> list[float]. Returns decoded sum over uploaders. `drop`: indices that announce but do not upload."""
    idxs = sorted(vectors); d = len(vectors[idxs[0]]); rnd = rnd or os.urandom(8)
    assert len(idxs) * (S * M + 0.5) < PI / 2, 'wrap-around guard violated'
    if sites is None: sites = {i: Site(i) for i in idxs}
    vks = {i: sites[i].vk for i in idxs}
    coord = Coordinator()
    anns = [sites[i].announce(rnd) for i in idxs]; rb = coord.roster(anns)
    for i in idxs: sites[i].receive_roster(rnd, rb, vks, d, S)
    U = [i for i in idxs if i not in drop]; A = [i for i in idxs if i in drop]
    if len(U) < 2: raise RuntimeError('abort: fewer than two uploaders')
    ups = {i: sites[i].upload(vectors[i], M, stat_id, min_roster) for i in U}; coord.view += list(ups.values())
    for i in U: sites[i].bytes_recv += len(rb)
    cors = {i: sites[i].correction(A) for i in U} if A else {}
    coord.view += list(cors.values())
    tot = [0] * d
    for i in U:
        body = ups[i][:-64]
        Ed25519PublicKey.from_public_bytes(vks[i]).verify(ups[i][-64:], sites[i].h + body)
        w = [int.from_bytes(body[4+8*t:12+8*t], 'little') for t in range(d)]
        tot = [(a + b) % PI for a, b in zip(tot, w)]
        if A:
            cb = cors[i][:-64]; w = [int.from_bytes(cb[4+8*t:12+8*t], 'little') for t in range(d)]
            tot = [(a + b) % PI for a, b in zip(tot, w)]
    res = [centered(t) / S for t in tot]
    if stats is not None:
        stats['bytes'] = sum(s.bytes_sent + s.bytes_recv for s in sites.values()); stats['view'] = coord.view; stats['frames'] = (2 if not A else 6) * len(idxs)
    return res
