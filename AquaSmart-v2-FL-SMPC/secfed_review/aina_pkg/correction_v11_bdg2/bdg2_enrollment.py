"""Out-of-band lab CA with TLS certificates suitable for strict OpenSSL 3.x."""
import argparse
from datetime import datetime,timedelta,timezone
from pathlib import Path
import sys
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519
from cryptography.x509.oid import NameOID,ExtendedKeyUsageOID
from bdg2_settings import BASE,plan_for_seed,read_json
sys.path.insert(0,str(BASE/'correction_v11'))
from enrollment import enroll,subject
from settings import write_json


def issue(plan_path,inbox,public,server_dns):
    import re
    if not re.fullmatch(r'[A-Za-z0-9.-]+',server_dns):raise ValueError('Unsafe server DNS')
    plan,_,_=plan_for_seed(plan_path,0)
    names=('coordinator',*plan['sites'])
    since=datetime.now(timezone.utc)-timedelta(minutes=5)
    until=since+timedelta(days=7)
    ca_key=ec.generate_private_key(ec.SECP256R1())
    ca_name=subject('SecFed BDG2 V11 temporary CA')
    ski=x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key())
    aki=x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key())
    ca_cert=(x509.CertificateBuilder()
        .subject_name(ca_name).issuer_name(ca_name)
        .public_key(ca_key.public_key()).serial_number(x509.random_serial_number())
        .not_valid_before(since).not_valid_after(until)
        .add_extension(x509.BasicConstraints(ca=True,path_length=0),critical=True)
        .add_extension(ski,critical=False)
        .add_extension(aki,critical=False)
        .add_extension(x509.KeyUsage(digital_signature=True,content_commitment=False,key_encipherment=False,
                       data_encipherment=False,key_agreement=False,key_cert_sign=True,crl_sign=True,
                       encipher_only=False,decipher_only=False),critical=True)
        .sign(ca_key,hashes.SHA256()))
    (public/'ca.pem').write_bytes(ca_cert.public_bytes(serialization.Encoding.PEM))
    identities={}
    for name in names:
        folder=inbox/name
        req=x509.load_pem_x509_csr((folder/'tls.csr').read_bytes())
        if not req.is_signature_valid or req.subject!=subject(name):
            raise ValueError('Invalid CSR for '+name)
        is_server=name=='coordinator'
        usage=ExtendedKeyUsageOID.SERVER_AUTH if is_server else ExtendedKeyUsageOID.CLIENT_AUTH
        cert=(x509.CertificateBuilder().subject_name(req.subject).issuer_name(ca_name)
            .public_key(req.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(since).not_valid_after(until)
            .add_extension(x509.BasicConstraints(ca=False,path_length=None),critical=True)
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(req.public_key()),critical=False)
            .add_extension(aki,critical=False)
            .add_extension(x509.KeyUsage(digital_signature=True,content_commitment=False,key_encipherment=False,
                           data_encipherment=False,key_agreement=False,key_cert_sign=False,crl_sign=False,
                           encipher_only=False,decipher_only=False),critical=True)
            .add_extension(x509.ExtendedKeyUsage([usage]),critical=False))
        if is_server:
            cert=cert.add_extension(x509.SubjectAlternativeName([x509.DNSName(server_dns)]),critical=False)
        else:
            encoded=bytes.fromhex((folder/'identity.pub').read_text(encoding='ascii'))
            ed25519.Ed25519PublicKey.from_public_bytes(encoded)
            if encoded.hex() in identities.values():raise ValueError('Reused signature key')
            identities[name]=encoded.hex()
        (folder/'tls.crt').write_bytes(cert.sign(ca_key,hashes.SHA256()).public_bytes(serialization.Encoding.PEM))
    write_json(public/'identities.json',identities)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest='action',required=True)
    p=sub.add_parser('enroll');p.add_argument('name');p.add_argument('secrets',type=Path);p.add_argument('request',type=Path)
    p=sub.add_parser('issue');p.add_argument('plan',type=Path);p.add_argument('inbox',type=Path);p.add_argument('public',type=Path);p.add_argument('--server-dns',default='localhost')
    args=cli.parse_args()
    if args.action=='enroll':enroll(args.name,args.secrets,args.request)
    else:issue(args.plan,args.inbox,args.public,args.server_dns)

if __name__=='__main__':main()
