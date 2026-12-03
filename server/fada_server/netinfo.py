"""The addresses the server can be reached at, shown in the shell when it starts."""
import socket

SKIP = ("lo", "docker", "br-", "veth", "virbr", "nuclio", "tailscale", "zt", "tun", "wg")   # loopback, Docker / virtual machine bridges and VPN interfaces


def addresses(host, port, scheme="http"):
    """[(network interface, "scheme://ip:port")] for a server listening on `host`."""
    if host not in ("0.0.0.0", "::", ""):
        return [("this PC only" if host in ("127.0.0.1", "localhost") else "network", f"{scheme}://{host}:{port}")]
    try:
        import psutil
        found = [(name, f"{scheme}://{a.address}:{port}") for name, items in psutil.net_if_addrs().items() if not name.startswith(SKIP)
                 for a in items if a.family == socket.AF_INET and not a.address.startswith(("127.", "169.254."))]
    except Exception:   # never stop the server because of this message
        found = []
    return found or [("this PC", f"{scheme}://127.0.0.1:{port}")]   # no local network: only this PC


def show(host, port, admin=False, scheme="http"):
    print(f"\nFADA server on port {port}. Reachable at:", flush=True)
    for name, url in addresses(host, port, scheme):
        print(f"  {url}{'/admin' if admin else ''}   ({name})", flush=True)
    if host in ("127.0.0.1", "localhost"):
        print("  Other computers cannot connect. Start with --host 0.0.0.0 to allow it.", flush=True)
    print(flush=True)
