"""Runs the bundled SearXNG for Nightperch: private to this computer, one key, one session.

Nightperch starts this for a turn that searches and stops it afterwards. It listens on 127.0.0.1
only, on a port the system picks, refuses every request that does not carry this session's key,
and exits by itself if Nightperch goes away.
"""

import hmac
import os
import sys
import threading
import types

# SearXNG imports the Unix `pwd` module to word one error message; Windows has none.
if "pwd" not in sys.modules:
    stub = types.ModuleType("pwd")
    stub.getpwuid = lambda uid: types.SimpleNamespace(pw_name="nightperch", pw_uid=uid)
    sys.modules["pwd"] = stub
if not hasattr(os, "getuid"):
    os.getuid = lambda: 0

KEY = os.environ.pop("NIGHTPERCH_SEARCH_KEY", "")
if len(KEY) < 32:
    sys.exit("no session key")


def watch_parent():
    """Exit when Nightperch does, however it ends (a second guard beside its job object)."""
    pid = int(os.environ.get("NIGHTPERCH_PID", "0") or 0)
    if not pid:
        return
    import ctypes

    kernel = ctypes.windll.kernel32
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
    if handle:
        kernel.WaitForSingleObject(handle, 0xFFFFFFFF)
    os._exit(0)


class Guard:
    def __init__(self, app, host):
        self.app, self.host = app, host

    def __call__(self, environ, start_response):
        given = environ.get("HTTP_X_NIGHTPERCH_KEY", "")
        ours = environ.get("HTTP_HOST", "") == self.host
        if not (ours and hmac.compare_digest(given.encode("utf-8", "replace"), KEY.encode())):
            start_response("403 Forbidden", [("Content-Type", "text/plain"), ("Content-Length", "0")])
            return [b""]
        return self.app(environ, start_response)


def main():
    threading.Thread(target=watch_parent, daemon=True).start()

    from werkzeug.serving import WSGIRequestHandler, make_server
    from searx.webapp import app

    class Quiet(WSGIRequestHandler):
        def log_request(self, *args):  # queries are never written anywhere
            pass

    server = make_server("127.0.0.1", 0, app, threaded=True, request_handler=Quiet)
    app.wsgi_app = Guard(app.wsgi_app, f"127.0.0.1:{server.server_port}")
    print(f"NIGHTPERCH_READY={server.server_port} {os.getpid()}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
