"""Out-of-band laboratory enrollment. Each actor generates its own secrets."""
import argparse
from datetime import datetime, timedelta, timezone
import os
import re
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from settings import plan_for_seed, write_json


def subject(name):
    return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)])


def secret(path, key):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ))


def enroll(name, secrets_dir, request_dir):
    tls_key = ec.generate_private_key(ec.SECP256R1())
    secret(secrets_dir / "tls.pem", tls_key)
    csr = x509.CertificateSigningRequestBuilder().subject_name(subject(name))
    (request_dir / "tls.csr").write_bytes(csr.sign(tls_key, hashes.SHA256()).public_bytes(
        serialization.Encoding.PEM
    ))
    if name != "coordinator":
        key = ed25519.Ed25519PrivateKey.generate()
        secret(secrets_dir / "identity.pem", key)
        (request_dir / "identity.pub").write_text(
            key.public_key().public_bytes_raw().hex(), encoding="ascii"
        )


def issue(plan_path, inbox, public, server_dns):
    """Offline CA accepts requests only from the preapproved per-actor directories."""
    if not re.fullmatch(r"[A-Za-z0-9.-]+", server_dns):
        raise ValueError("Expected a server DNS name")
    plan, _, _ = plan_for_seed(plan_path, 0)
    valid_from = datetime.now(timezone.utc) - timedelta(minutes=5)
    valid_until = valid_from + timedelta(days=7)
    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca_name = subject("SecFed V11 offline lab CA")

    def builder(name, public_key):
        return (
            x509.CertificateBuilder().subject_name(name).issuer_name(ca_name)
            .public_key(public_key).serial_number(x509.random_serial_number())
            .not_valid_before(valid_from).not_valid_after(valid_until)
        )

    ca = builder(ca_name, ca_key.public_key()).add_extension(
        x509.BasicConstraints(ca=True, path_length=0), critical=True
    ).add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), critical=False).add_extension(
        x509.KeyUsage(digital_signature=False, content_commitment=False, key_encipherment=False, data_encipherment=False, key_agreement=False, key_cert_sign=True, crl_sign=True, encipher_only=False, decipher_only=False), critical=True
    ).sign(ca_key, hashes.SHA256())
    (public / "ca.pem").write_bytes(ca.public_bytes(serialization.Encoding.PEM))

    identities = {}
    for name in ("coordinator", *plan["sites"]):
        actor = inbox / name
        req = x509.load_pem_x509_csr((actor / "tls.csr").read_bytes())
        if req.subject != subject(name) or not req.is_signature_valid:
            raise ValueError(f"Invalid TLS enrollment for {name}")
        is_server = name == "coordinator"
        usage = ExtendedKeyUsageOID.SERVER_AUTH if is_server else ExtendedKeyUsageOID.CLIENT_AUTH
        cert = builder(req.subject, req.public_key()).add_extension(
            x509.BasicConstraints(ca=False, path_length=None), critical=True
        ).add_extension(x509.ExtendedKeyUsage([usage]), critical=False).add_extension(
            x509.SubjectKeyIdentifier.from_public_key(req.public_key()), critical=False
        ).add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False).add_extension(
            x509.KeyUsage(digital_signature=True, content_commitment=False, key_encipherment=False, data_encipherment=False, key_agreement=False, key_cert_sign=False, crl_sign=False, encipher_only=False, decipher_only=False), critical=True
        )
        if is_server:
            cert = cert.add_extension(
                x509.SubjectAlternativeName([x509.DNSName(server_dns)]), critical=False
            )
        else:
            encoded = bytes.fromhex((actor / "identity.pub").read_text(encoding="ascii"))
            ed25519.Ed25519PublicKey.from_public_bytes(encoded)
            if encoded.hex() in identities.values():
                raise ValueError("Multiple sites enrolled with the same signing key")
            identities[name] = encoded.hex()
        (actor / "tls.crt").write_bytes(
            cert.sign(ca_key, hashes.SHA256()).public_bytes(serialization.Encoding.PEM)
        )
    write_json(public / "identities.json", identities)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    actor = commands.add_parser("enroll")
    actor.add_argument("name")
    actor.add_argument("secrets", type=Path)
    actor.add_argument("request", type=Path)
    issuer = commands.add_parser("issue")
    issuer.add_argument("plan", type=Path)
    issuer.add_argument("inbox", type=Path)
    issuer.add_argument("public", type=Path)
    issuer.add_argument("--server-dns", default="localhost")
    args = cli.parse_args()
    if args.action == "enroll":
        enroll(args.name, args.secrets, args.request)
    else:
        issue(args.plan, args.inbox, args.public, args.server_dns)
