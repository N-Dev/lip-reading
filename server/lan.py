"""Helpers for serving the app to phones on the same Wi-Fi.

Phones only allow camera access on https pages, so this makes a self-signed
certificate for this computer's LAN address, then prints the URL and a QR code.

Usage: python -m server.lan CERT_DIR PORT
"""

from __future__ import annotations

import datetime as dt
import ipaddress
import socket
import sys
from pathlib import Path


def lan_ip() -> str:
    """The address other devices on the network reach this computer at."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))  # no packet is sent; just picks the outbound interface
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def ensure_cert(cert_dir: Path, ip: str) -> None:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    cert_dir.mkdir(parents=True, exist_ok=True)
    cert_path, key_path, ip_path = cert_dir / "cert.pem", cert_dir / "key.pem", cert_dir / "ip.txt"
    if cert_path.exists() and key_path.exists() and ip_path.exists() and ip_path.read_text().strip() == ip:
        return  # still valid for this address

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Lip Reader (local)")])
    now = dt.datetime.now(dt.timezone.utc)
    sans = [x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
    if ip != "127.0.0.1":
        sans.append(x509.IPAddress(ipaddress.ip_address(ip)))
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(days=1))
        .not_valid_after(now + dt.timedelta(days=397))
        .add_extension(x509.SubjectAlternativeName(sans), critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(x509.ExtendedKeyUsage([x509.oid.ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .sign(key, hashes.SHA256())
    )
    key_path.write_bytes(key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    key_path.chmod(0o600)
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    ip_path.write_text(ip)


def _wsl_nat(ip: str) -> bool:
    """True when running in WSL2's default NAT mode (LAN devices can't reach us)."""
    try:
        is_wsl = "microsoft" in Path("/proc/version").read_text().lower()
    except OSError:
        return False
    return is_wsl and ipaddress.ip_address(ip) in ipaddress.ip_network("172.16.0.0/12")


def main() -> None:
    cert_dir, port = Path(sys.argv[1]), int(sys.argv[2])
    ip = lan_ip()
    ensure_cert(cert_dir, ip)
    url = f"https://{ip}:{port}"
    print(f"\n  Open on your phone (same Wi-Fi):  \033[1m{url}\033[0m\n")
    try:
        import segno
        segno.make(url, error="m").terminal(compact=True, border=2)
    except ImportError:
        pass
    if _wsl_nat(ip):
        print(
            "\n  \033[1;33mWarning: this is WSL's internal address, which your phone can't reach.\033[0m\n"
            "  Turn on WSL 'mirrored' networking (Windows 11): put these two lines in a file\n"
            "  named .wslconfig in your Windows user folder (C:\\Users\\<you>\\.wslconfig):\n"
            "      [wsl2]\n"
            "      networkingMode=mirrored\n"
            "  then run  wsl --shutdown  in PowerShell, reopen Ubuntu and start again.\n"
        )
    print(
        "\n  The certificate is self-signed, so the phone will warn once:\n"
        "    iPhone (Safari):  Show Details → visit this website\n"
        "    Android (Chrome): Advanced → Proceed\n"
    )


if __name__ == "__main__":
    main()
