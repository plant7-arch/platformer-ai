"""Local live platform editor for platformer-ai (stdlib HTTP server + browser UI).

Serves the exact web/index.html editor locally with direct disk save (`Ctrl+S`),
any local `--level FILE`, and live switching across any `runs/*/params.msgpack`
policy without JAX/Flax startup overhead.

Usage:
    uv run python -m platformer_ai.editor
    uv run python -m platformer_ai.editor --level docs/levels/03_many.txt
    uv run python -m platformer_ai.editor --policy runs/pretrained/params.msgpack --port 8765
"""
from __future__ import annotations

import argparse
import base64
import http.server
import json
import math
import re
import struct
import sys
import threading
import webbrowser
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from platformer_ai import levelcheck


class _MsgpackDecoder:
    """Minimal stdlib-only MessagePack decoder for Flax params.msgpack files."""

    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0

    def read(self, n: int) -> bytes:
        out = self.data[self.pos : self.pos + n]
        self.pos += n
        return out

    def decode(self):
        b = self.read(1)[0]
        if b <= 0x7F:
            return b
        if 0x80 <= b <= 0x8F:
            return {self.decode(): self.decode() for _ in range(b & 0x0F)}
        if 0x90 <= b <= 0x9F:
            return [self.decode() for _ in range(b & 0x0F)]
        if 0xA0 <= b <= 0xBF:
            return self.read(b & 0x1F).decode("utf-8", "replace")
        if b == 0xC0:
            return None
        if b == 0xC2:
            return False
        if b == 0xC3:
            return True
        if b == 0xC4:
            return self.read(self.read(1)[0])
        if b == 0xC5:
            return self.read(struct.unpack(">H", self.read(2))[0])
        if b == 0xC6:
            return self.read(struct.unpack(">I", self.read(4))[0])
        if b == 0xC7:
            n = self.read(1)[0]
            t = struct.unpack(">b", self.read(1))[0]
            return ("ext", t, self.read(n))
        if b == 0xC8:
            n = struct.unpack(">H", self.read(2))[0]
            t = struct.unpack(">b", self.read(1))[0]
            return ("ext", t, self.read(n))
        if b == 0xC9:
            n = struct.unpack(">I", self.read(4))[0]
            t = struct.unpack(">b", self.read(1))[0]
            return ("ext", t, self.read(n))
        if b == 0xCA:
            return struct.unpack(">f", self.read(4))[0]
        if b == 0xCB:
            return struct.unpack(">d", self.read(8))[0]
        if b == 0xCC:
            return self.read(1)[0]
        if b == 0xCD:
            return struct.unpack(">H", self.read(2))[0]
        if b == 0xCE:
            return struct.unpack(">I", self.read(4))[0]
        if b == 0xCF:
            return struct.unpack(">Q", self.read(8))[0]
        if b == 0xD0:
            return struct.unpack(">b", self.read(1))[0]
        if b == 0xD1:
            return struct.unpack(">h", self.read(2))[0]
        if b == 0xD2:
            return struct.unpack(">i", self.read(4))[0]
        if b == 0xD3:
            return struct.unpack(">q", self.read(8))[0]
        if b == 0xD9:
            return self.read(self.read(1)[0]).decode("utf-8", "replace")
        if b == 0xDA:
            return self.read(struct.unpack(">H", self.read(2))[0]).decode("utf-8", "replace")
        if b == 0xDB:
            return self.read(struct.unpack(">I", self.read(4))[0]).decode("utf-8", "replace")
        if b == 0xDC:
            return [self.decode() for _ in range(struct.unpack(">H", self.read(2))[0])]
        if b == 0xDD:
            return [self.decode() for _ in range(struct.unpack(">I", self.read(4))[0])]
        if b == 0xDE:
            return {self.decode(): self.decode() for _ in range(struct.unpack(">H", self.read(2))[0])}
        if b == 0xDF:
            return {self.decode(): self.decode() for _ in range(struct.unpack(">I", self.read(4))[0])}
        if b >= 0xE0:
            return b - 256
        raise ValueError(f"Unknown msgpack byte {hex(b)}")


LAYER_ORDER = [
    ("Dense_0", "kernel"), ("Dense_0", "bias"),
    ("Dense_1", "kernel"), ("Dense_1", "bias"),
    ("Dense_2", "kernel"), ("Dense_2", "bias"),
    ("Dense_3", "kernel"), ("Dense_3", "bias"),
    ("Dense_4", "kernel"), ("Dense_4", "bias"),
    ("Dense_5", "kernel"), ("Dense_5", "bias"),
]


def encode_policy_f16_b64(msgpack_path: Path) -> str:
    """Decode a Flax params.msgpack file and pack its weights as little-endian float16 base64."""
    obj = _MsgpackDecoder(msgpack_path.read_bytes()).decode()["params"]
    parts = []
    for layer, key in LAYER_ORDER:
        shape, dtype, buf = _MsgpackDecoder(obj[layer][key][2]).decode()
        n = math.prod(shape)
        fmt = "<" + str(n) + ("f" if "32" in dtype else "d")
        vals = struct.unpack(fmt, buf)
        parts.append(struct.pack(f"<{n}e", *vals))
    return base64.b64encode(b"".join(parts)).decode("ascii")


def repo_root() -> Path:
    """Locate the repository root (works from editable install or source tree)."""
    here = Path(__file__).resolve()
    for parent in [here.parent.parent.parent, Path.cwd()]:
        if (parent / "web" / "index.html").is_file():
            return parent
    return Path.cwd()


def discover_policies(root: Path) -> list[dict[str, str]]:
    """Find all params.msgpack files under runs/."""
    runs_dir = root / "runs"
    if not runs_dir.is_dir():
        return []
    out = []
    for p in sorted(runs_dir.rglob("params.msgpack")):
        rel = p.relative_to(root).as_posix()
        label = p.parent.name if p.parent != runs_dir else "runs"
        out.append({"label": label, "path": rel})
    return out


_LOCAL_BRIDGE_SCRIPT = r"""
<script>
(function initLocalEditorBridge() {
  const cfg = window.__LOCAL_EDITOR__ || {};
  const extras = document.getElementById("topbarExtras");
  const asciiBtn = document.getElementById("btnAscii");
  if (!extras || !asciiBtn) return;

  // 1. Add Save to Disk button (Ctrl+S, Shift+Click / Ctrl+Shift+S for Save As)
  const saveBtn = document.createElement("button");
  saveBtn.id = "btnLocalSave";
  saveBtn.className = "primary";
  saveBtn.title = "Save level directly to disk (Ctrl+S; Shift+Click or Ctrl+Shift+S for Save As)";
  saveBtn.textContent = cfg.levelPath ? ("Save: " + cfg.levelPath.split("/").pop()) : "Save .txt";
  asciiBtn.parentNode.insertBefore(saveBtn, asciiBtn);

  // 2. Add local policy switcher when runs/*/params.msgpack files exist
  if (Array.isArray(cfg.policies) && cfg.policies.length > 0) {
    const grp = document.createElement("div");
    grp.className = "ctrl-group";
    const sel = document.createElement("select");
    sel.id = "localPolicySelect";
    sel.title = "Switch local params.msgpack policy";
    cfg.policies.forEach(p => {
      const o = document.createElement("option");
      o.value = p.path;
      o.textContent = "Policy: " + p.label;
      if (p.path === cfg.policyPath) o.selected = true;
      sel.appendChild(o);
    });
    grp.appendChild(sel);
    extras.insertBefore(grp, extras.firstChild);

    sel.addEventListener("change", async () => {
      try {
        const res = await fetch("/api/policy?path=" + encodeURIComponent(sel.value));
        const data = await res.json();
        if (!res.ok) { showToast("Policy error: " + (data.error || res.status)); return; }
        Object.assign(POLICY, decodePolicy(data.b64));
        evaluateCurrentObs();
        showToast("Loaded policy: " + sel.value);
      } catch (err) {
        showToast("Failed to load policy");
      }
    });
  }

  // 3. Register opened --level file as a selectable preset before initCustomDropdowns() runs
  if (cfg.initialLevelText) {
    PRESETS.__local__ = cfg.initialLevelText;
    const presetSel = document.getElementById("presetSelect");
    if (presetSel) {
      const opt = document.createElement("option");
      opt.value = "__local__";
      opt.textContent = "Local: " + (cfg.levelPath ? cfg.levelPath.split("/").pop() : "file");
      opt.selected = true;
      presetSel.insertBefore(opt, presetSel.firstChild);
    }
  }

  // 4. Save / Save As modal (sharp-cornered, matching the editor theme)
  const saveModal = document.createElement("div");
  saveModal.className = "modal-backdrop";
  saveModal.innerHTML = `
    <div class="modal" style="width:min(460px,100%)">
      <div class="modal-head">
        <span>SAVE LEVEL TO DISK</span>
        <button id="btnCloseSaveModal" type="button">Close</button>
      </div>
      <div class="modal-body">
        <label style="font-family:var(--mono);font-size:11px;color:var(--muted)">Relative path in repo:</label>
        <input id="inpSavePath" type="text" value="" style="width:100%;background:var(--bg);color:var(--text);border:1px solid var(--border-strong);padding:6px 8px;font-family:var(--mono);font-size:12px" />
        <div id="saveModalErr" style="font-family:var(--mono);font-size:11px;color:var(--red)"></div>
      </div>
      <div class="modal-foot">
        <button id="btnConfirmSave" type="button" class="primary">Save File</button>
      </div>
    </div>`;
  document.body.appendChild(saveModal);

  let currentSavePath = cfg.levelPath || "";

  async function saveToPath(targetPath) {
    const txt = serializeEditor();
    const res = await fetch("/api/save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: targetPath, text: txt }),
    });
    const data = await res.json();
    if (!res.ok) {
      return { ok: false, error: data.error || ("HTTP " + res.status) };
    }
    currentSavePath = data.path;
    saveBtn.textContent = "Save: " + currentSavePath.split("/").pop();
    showToast("Saved " + currentSavePath);
    return { ok: true };
  }

  function openSaveModal() {
    document.getElementById("inpSavePath").value = currentSavePath || "docs/levels/custom_level.txt";
    document.getElementById("saveModalErr").textContent = "";
    saveModal.classList.add("open");
    document.getElementById("inpSavePath").focus();
  }

  saveBtn.addEventListener("click", async e => {
    if (currentSavePath && !e.shiftKey) {
      const r = await saveToPath(currentSavePath);
      if (!r.ok) showToast("Save failed: " + r.error);
    } else {
      openSaveModal();
    }
  });

  document.getElementById("btnCloseSaveModal").addEventListener("click", () => saveModal.classList.remove("open"));
  saveModal.addEventListener("click", e => { if (e.target === saveModal) saveModal.classList.remove("open"); });
  document.getElementById("btnConfirmSave").addEventListener("click", async () => {
    const path = document.getElementById("inpSavePath").value.trim();
    if (!path) { document.getElementById("saveModalErr").textContent = "Enter a file path."; return; }
    const r = await saveToPath(path);
    if (!r.ok) { document.getElementById("saveModalErr").textContent = r.error; return; }
    saveModal.classList.remove("open");
  });

  // Ctrl+S saves directly; Ctrl+Shift+S opens Save As modal
  window.addEventListener("keydown", e => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
      e.preventDefault();
      if (e.shiftKey) openSaveModal();
      else saveBtn.click();
    }
  });

  // 5. If launched with --level FILE, wait deterministically until initial boot finishes
  if (cfg.initialLevelText) {
    const waitBoot = () => {
      if (typeof editorGrid !== "undefined" && editorGrid.length > 0) {
        loadFromAscii(cfg.initialLevelText, true, false);
        showToast("Opened local level: " + cfg.levelPath);
      } else {
        requestAnimationFrame(waitBoot);
      }
    };
    requestAnimationFrame(waitBoot);
  }
})();
</script>
"""


def build_local_html(
    base_html: str,
    policy_b64: str | None = None,
    level_path: str | None = None,
    initial_level_text: str | None = None,
    policies: list[dict[str, str]] | None = None,
    policy_path: str | None = None,
) -> str:
    """Inject local policy weights and the local save/policy bridge into web/index.html."""
    html = base_html
    if policy_b64:
        html, n = re.subn(
            r'const POLICY_F16_B64 = "[^"]+";',
            f'const POLICY_F16_B64 = "{policy_b64}";',
            html,
            count=1,
        )
        if n != 1:
            raise ValueError("web/index.html does not contain POLICY_F16_B64 placeholder")

    local_cfg = {
        "levelPath": level_path or "",
        "initialLevelText": initial_level_text or "",
        "policies": policies or [],
        "policyPath": policy_path or "",
    }
    inject = f"<script>window.__LOCAL_EDITOR__ = {json.dumps(local_cfg)};</script>\n{_LOCAL_BRIDGE_SCRIPT}\n</body>"
    if "</body>" not in html:
        raise ValueError("web/index.html is missing </body>")
    return html.replace("</body>", inject, 1)


def make_handler(root: Path, html_bytes: bytes):
    """Create a localhost-only HTTP handler serving the live editor and local save/policy APIs."""
    root_resolved = root.resolve()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass  # keep terminal clean

        def _send_json(self, code: int, payload: dict):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return

            if parsed.path == "/api/policy":
                qs = parse_qs(parsed.query)
                rel = qs.get("path", [""])[0]
                target = (root_resolved / rel).resolve()
                if not target.is_relative_to(root_resolved) or not target.is_file():
                    self._send_json(404, {"error": f"Policy not found: {rel}"})
                    return
                try:
                    b64 = encode_policy_f16_b64(target)
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                self._send_json(200, {"path": rel, "b64": b64})
                return

            self.send_error(404)

        def do_POST(self):
            parsed = urlparse(self.path)
            if parsed.path != "/api/save":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                req = json.loads(raw.decode("utf-8"))
                rel = str(req.get("path", "")).strip()
                text = str(req.get("text", ""))
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                return

            if not rel:
                self._send_json(400, {"error": "Missing target file path."})
                return
            target = (root_resolved / rel).resolve()
            if not target.is_relative_to(root_resolved):
                self._send_json(403, {"error": "Path must stay inside the repository folder."})
                return
            rep = levelcheck.check(text)
            if not rep.ok:
                self._send_json(400, {"error": "; ".join(str(e) for e in rep.errors)})
                return
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
            self._send_json(200, {"ok": True, "path": target.relative_to(root_resolved).as_posix()})

    return Handler


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m platformer_ai.editor",
        description="Launch the local live platform editor with real-time policy playback and disk save.",
    )
    ap.add_argument("--level", metavar="FILE", help="open a local level .txt file and save directly back to it")
    ap.add_argument(
        "--policy",
        metavar="FILE",
        default="runs/pretrained/params.msgpack",
        help="Flax params.msgpack policy to run (default: runs/pretrained/params.msgpack)",
    )
    ap.add_argument("--port", type=int, default=8765, help="localhost port (default: 8765; 0 = auto)")
    ap.add_argument("--no-browser", action="store_true", help="print URL without opening a browser tab")
    args = ap.parse_args(argv)

    root = repo_root()
    web_html = root / "web" / "index.html"
    if not web_html.is_file():
        print(f"ERROR: {web_html} not found. Run from the platformer-ai repo root.", file=sys.stderr)
        return 1

    policy_file = (root / args.policy).resolve() if not Path(args.policy).is_absolute() else Path(args.policy)
    policy_b64 = None
    policy_rel = args.policy
    if policy_file.is_file():
        policy_b64 = encode_policy_f16_b64(policy_file)
        try:
            policy_rel = policy_file.relative_to(root.resolve()).as_posix()
        except ValueError:
            policy_rel = str(policy_file)

    level_path = None
    initial_level_text = None
    if args.level:
        lf = Path(args.level)
        if not lf.is_absolute():
            lf = (root / lf).resolve()
        if not lf.is_file():
            print(f"ERROR: level file not found: {args.level}", file=sys.stderr)
            return 1
        initial_level_text = lf.read_text(encoding="utf-8")
        try:
            level_path = lf.relative_to(root.resolve()).as_posix()
        except ValueError:
            level_path = str(lf)

    policies = discover_policies(root)
    html = build_local_html(
        web_html.read_text(encoding="utf-8"),
        policy_b64=policy_b64,
        level_path=level_path,
        initial_level_text=initial_level_text,
        policies=policies,
        policy_path=policy_rel,
    )

    server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(root, html.encode("utf-8")))
    port = server.server_address[1]
    url = f"http://127.0.0.1:{port}/"
    print(f"platformer-ai local editor -> {url}")
    if level_path:
        print(f"  level:  {level_path}  (Ctrl+S saves directly)")
    if policy_b64:
        print(f"  policy: {policy_rel}")
    print("Press Ctrl+C to stop.")

    if not args.no_browser:
        threading.Timer(0.3, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
