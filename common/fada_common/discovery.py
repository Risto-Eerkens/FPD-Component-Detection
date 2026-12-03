"""Finding the central server on the local network"""
import ipaddress
import json
import socket
import threading
import time

PORT = 8765                      # UDP
QUESTION = b"FADA-DISCOVER-1"
SERVICE = "fada-server"


def start_responder(http_port, port=PORT, name=None, tls=False):
    """Answers the search of the stations (central server only), in a background thread"""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("0.0.0.0", port))
    except OSError as e:
        s.close()
        print(f"Stations cannot search for this server (UDP port {port}: {e}); they can still type its address.", flush=True)
        return None
    answer = json.dumps({"service": SERVICE, "name": (name or socket.gethostname())[:64], "port": int(http_port), "tls": bool(tls)}).encode()

    def loop():
        while True:
            try:
                data, addr = s.recvfrom(256)
                if data == QUESTION and ipaddress.ip_address(addr[0]).is_private:   # local network only
                    s.sendto(answer, addr)
            except OSError:
                if s.fileno() < 0:
                    return   # closed

    threading.Thread(target=loop, daemon=True).start()
    return s


def _broadcast_addresses():
    found = ["255.255.255.255"]
    try:
        import psutil
        found += [a.broadcast for name, items in psutil.net_if_addrs().items() if not name.startswith(("lo", "docker", "br-", "veth", "virbr", "tailscale", "zt", "tun", "wg"))
                  for a in items if a.family == socket.AF_INET and a.broadcast]
    except Exception:   # the general broadcast address is still tried
        pass
    return list(dict.fromkeys(found))


def search(timeout=1.5, port=PORT, targets=None):
    """[{"name": ..., "url": "https://ip:port"}] of the servers that answer within `timeout` seconds. The address is the one the answer came from."""
    found = {}
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        for t in targets or _broadcast_addresses():
            try:
                s.sendto(QUESTION, (t, port))
            except OSError:
                pass
        end = time.time() + timeout
        while (left := end - time.time()) > 0 and len(found) < 20:
            s.settimeout(left)
            try:
                data, addr = s.recvfrom(1024)
                d = json.loads(data.decode())
                http = d["port"]
                if d.get("service") != SERVICE or not isinstance(http, int) or not 0 < http < 65536:
                    continue
                name = "".join(c for c in str(d.get("name", "")) if c.isalnum() or c in "-_. ")[:64]
                found[f"{'https' if d.get('tls') is True else 'http'}://{addr[0]}:{http}"] = name or addr[0]
            except socket.timeout:
                break
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue
    return [{"name": n, "url": u} for u, n in found.items()]
