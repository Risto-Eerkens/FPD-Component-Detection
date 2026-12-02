"""HTTPS between the stations and the central server (one self-signed certificate)"""
import os
import socket
import ssl
import subprocess
from pathlib import Path

DAYS = 1825   # 5 years
PINNED = "server_cert.pem"


def _make_with_cryptography(cert, key, names):
    """The certificate with the `cryptography` package: the same on Linux and Windows, no external program."""
    import datetime
    import ipaddress
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
    k = ec.generate_private_key(ec.SECP256R1())
    me = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "FADA server")])
    san = [x509.DNSName(v) if kind == "DNS" else x509.IPAddress(ipaddress.ip_address(v)) for kind, v in (n.split(":", 1) for n in names)]
    now = datetime.datetime.now(datetime.timezone.utc)
    cert_obj = (x509.CertificateBuilder().subject_name(me).issuer_name(me).public_key(k.public_key()).serial_number(x509.random_serial_number())
                .not_valid_before(now - datetime.timedelta(minutes=5)).not_valid_after(now + datetime.timedelta(days=DAYS))
                .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
                .add_extension(x509.KeyUsage(digital_signature=True, content_commitment=False, key_encipherment=False, data_encipherment=False, key_agreement=False,
                                             key_cert_sign=False, crl_sign=False, encipher_only=False, decipher_only=False), critical=True)
                .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
                .add_extension(x509.SubjectKeyIdentifier.from_public_key(k.public_key()), critical=False)
                .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(k.public_key()), critical=False)
                .add_extension(x509.SubjectAlternativeName(san), critical=False)
                .sign(k, hashes.SHA256()))
    fd = os.open(key, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)   # the key is created readable only by the user of the server
    with os.fdopen(fd, "wb") as f:
        f.write(k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    cert.write_bytes(cert_obj.public_bytes(serialization.Encoding.PEM))


def _make_with_openssl(cert, key, names, d):
    conf = d / "openssl.cnf"
    conf.write_text("[req]\ndistinguished_name = dn\nx509_extensions = ext\nprompt = no\n[dn]\nCN = FADA server\n[ext]\n"
                    "basicConstraints = critical,CA:FALSE\nkeyUsage = critical,digitalSignature\nextendedKeyUsage = serverAuth\n"
                    f"subjectKeyIdentifier = hash\nauthorityKeyIdentifier = keyid\nsubjectAltName = {','.join(names)}\n")
    old = os.umask(0o077)   # the key must only be readable by the user of the server
    try:
        subprocess.run(["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes", "-sha256", "-days", str(DAYS),
                        "-config", str(conf), "-keyout", str(key), "-out", str(cert)], check=True, capture_output=True)
    finally:
        os.umask(old)
        conf.unlink(missing_ok=True)


def server_files(data_dir, addresses=()):
    """(certificate, key) of the server, made at the first start. The addresses are written in it for the web browsers."""
    d = Path(data_dir) / "tls"
    cert, key = d / "cert.pem", d / "key.pem"
    if cert.exists() and key.exists():
        return cert, key
    d.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        d.chmod(0o700)
    host = "".join(c for c in socket.gethostname() if c.isalnum() or c in "-.")[:60] or "fada-server"
    names = ["DNS:localhost", f"DNS:{host}", "IP:127.0.0.1"] + [f"IP:{a}" for a in dict.fromkeys(addresses) if a != "127.0.0.1"]
    try:
        import cryptography   # noqa: F401
    except ImportError:
        _make_with_openssl(cert, key, names, d)
    else:
        _make_with_cryptography(cert, key, names)
    if os.name == "posix":   # Windows: the folder of the user already limits who can read it
        key.chmod(0o600); cert.chmod(0o644)
    return cert, key


def trust_only(pem):
    """A client context that accepts this certificate and no other"""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.check_hostname = False
    try:
        ctx.load_verify_locations(cadata=pem)
    except (ssl.SSLError, TypeError) as e:
        raise ValueError("not a certificate") from e
    return ctx


def station_context(data_dir):
    """The certificate for requests that carry a secret: the token file's, else the system authorities"""
    try:
        return trust_only((Path(data_dir) / PINNED).read_text())
    except (OSError, ValueError):
        return ssl.create_default_context()


def unchecked_context():
    """NOT verified"""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


def has_pinned(data_dir):
    return (Path(data_dir) / PINNED).exists()


def pin(data_dir, pem):
    """Keeps the certificate of the server of this station; None forgets it."""
    f = Path(data_dir) / PINNED
    if pem is None:
        f.unlink(missing_ok=True)
        return
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(pem)
