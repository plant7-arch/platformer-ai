"""Tests for the local live platform editor (platformer_ai.editor)."""
from __future__ import annotations

import http.server
import json
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from platformer_ai import editor


def test_encode_policy_and_build_html():
    root = Path(__file__).resolve().parent.parent
    msgpack = root / "runs" / "pretrained" / "params.msgpack"
    if not msgpack.is_file():
        return
    b64 = editor.encode_policy_f16_b64(msgpack)
    assert len(b64) > 100_000

    policies = editor.discover_policies(root)
    assert any(p["path"] == "runs/pretrained/params.msgpack" for p in policies)

    sample_html = '<html><body><script>const POLICY_F16_B64 = "OLD";</script></body></html>'
    out = editor.build_local_html(
        sample_html,
        policy_b64=b64,
        level_path="docs/builtin.txt",
        initial_level_text="P..G\n####\n",
        policies=policies,
        policy_path="runs/pretrained/params.msgpack",
    )
    assert b64 in out
    assert "window.__LOCAL_EDITOR__" in out
    assert "docs/builtin.txt" in out
    assert "runs/pretrained/params.msgpack" in out


def test_local_http_save_policy_and_validation(tmp_path: Path):
    root = Path(__file__).resolve().parent.parent
    msgpack = root / "runs" / "pretrained" / "params.msgpack"
    if msgpack.is_file():
        dest = tmp_path / "runs" / "pretrained" / "params.msgpack"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(msgpack.read_bytes())

    html = b"<html><body>editor</body></html>"
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), editor.make_handler(tmp_path, html))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        # GET /
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as r:
            assert r.status == 200
            assert r.read() == html

        # GET /api/policy
        if msgpack.is_file():
            q = urllib.parse.quote("runs/pretrained/params.msgpack")
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/policy?path={q}") as r:
                assert r.status == 200
                data = json.loads(r.read().decode("utf-8"))
                assert len(data["b64"]) > 100_000

        # GET /api/policy path traversal -> 404
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/policy?path=../../etc/passwd")
            raise AssertionError("Expected HTTPError 404")
        except urllib.error.HTTPError as exc:
            assert exc.code == 404

        # POST /api/save with valid level
        valid_level = "............\nP....o.....G\n############\n"
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/save",
            data=json.dumps({"path": "levels/test_saved.txt", "text": valid_level}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            assert r.status == 200
            resp = json.loads(r.read().decode("utf-8"))
            assert resp["ok"] is True
            assert resp["path"] == "levels/test_saved.txt"
        assert (tmp_path / "levels" / "test_saved.txt").read_text(encoding="utf-8") == valid_level

        # POST /api/save with invalid level (missing spawn P) -> 400
        bad_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/save",
            data=json.dumps({"path": "levels/bad.txt", "text": "......\n######\n"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(bad_req)
            raise AssertionError("Expected HTTPError 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400

        # POST /api/save path traversal -> 403
        trav_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/save",
            data=json.dumps({"path": "../escape.txt", "text": valid_level}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(trav_req)
            raise AssertionError("Expected HTTPError 403")
        except urllib.error.HTTPError as exc:
            assert exc.code == 403
    finally:
        server.shutdown()
        server.server_close()
