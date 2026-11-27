#!/usr/bin/env python3
"""Manage the local vLLM and Radiance Docker Compose services."""

import hashlib
import hmac
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import webbrowser
import tempfile
from html import escape
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

ROOT = Path(__file__).resolve().parent
ENV_FILE = ROOT / ".env"
ADDRESS = "127.0.0.1"
FORM_TOKEN = secrets.token_urlsafe(32)

FIELDS = {
    "VLLM_MODEL": "Qwen/Qwen2.5-0.5B-Instruct",
    "VLLM_MAX_MODEL_LEN": "32768",
    "VLLM_GPU_MEMORY_UTILIZATION": "0.5",
    "VLLM_DTYPE": "half",
    "RADIANCE_MODEL": "StillDeadcode/minicpm5-2b-iq8r",
    "RADIANCE_CONTEXT_LENGTH": "4096",
    "RADIANCE_MAX_NUM_SEQS": "2",
}
ENGINES = {"vllm": "vLLM", "radiance": "Radiance"}
SETTINGS_LOCK = threading.Lock()
ASSIGNMENT = re.compile(
    r"^[ \t]*(?:export[ \t]+)?(" + "|".join(FIELDS) + r")[ \t]*=[ \t]*(.*)$"
)
DTYPES = {
    "auto": "Automatic",
    "half": "FP16",
    "bfloat16": "BF16",
    "float": "FP32",
}


def read_env():
    return ENV_FILE.read_text() if ENV_FILE.exists() else ""


def settings_from(source):
    settings = FIELDS.copy()
    for line in source.splitlines():
        match = ASSIGNMENT.fullmatch(line)
        if match:
            key, value = match.groups()
            settings[key] = re.split(r"\s+#", value, maxsplit=1)[0].strip().strip("'\"") or FIELDS[key]
    return settings


def validate(form, engine):
    keys = [key for key in FIELDS if key.startswith(engine.upper() + "_")]
    settings = {key: form.get(key, [""])[0].strip() for key in keys}
    model = settings[f"{engine.upper()}_MODEL"]
    if not re.fullmatch(r"[A-Za-z0-9_/][A-Za-z0-9_./-]{0,255}", model) or ".." in model.split("/"):
        raise ValueError("Enter a Hugging Face model ID or a path inside the container.")
    for key, value in settings.items():
        if key.endswith(("_LEN", "_LENGTH", "_SEQS")) and not re.fullmatch(r"[1-9][0-9]{0,8}", value):
            raise ValueError("Context length and concurrent sequences must be positive whole numbers.")
    if engine == "vllm":
        memory = settings["VLLM_GPU_MEMORY_UTILIZATION"]
        if not re.fullmatch(r"(?:0(?:\.[0-9]+)?|1(?:\.0+)?)", memory) or not 0 < float(memory) <= 1:
            raise ValueError("Enter a GPU memory fraction greater than 0 and at most 1.")
        if settings["VLLM_DTYPE"] not in DTYPES:
            raise ValueError("Choose a supported precision.")
    return settings


def compose(*args):
    docker = shutil.which("docker")
    if not docker:
        raise RuntimeError("Docker CLI was not found. Install Docker Engine or Docker Desktop and start it.")
    command = [docker, "compose", "--env-file", str(ENV_FILE), "-f", str(ROOT / "compose.yaml"), *args]
    environment = {key: value for key, value in os.environ.items() if key not in FIELDS}
    options = dict(cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                   errors="replace", timeout=900, stdin=subprocess.DEVNULL, env=environment)
    result = subprocess.run(command, **options)
    error = result.stderr.lower()
    if (result.returncode and sys.platform.startswith("linux")
            and ("docker.sock" in error or "docker daemon socket" in error)
            and ("permission denied" in error or "operation not permitted" in error)):
        pkexec = shutil.which("pkexec")
        if pkexec:
            result = subprocess.run([pkexec, *command], **options)
    output = "\n".join(part.strip() for part in (result.stdout, result.stderr) if part.strip())
    if result.returncode:
        raise RuntimeError(output or f"Docker exited with status {result.returncode}.")
    return output


def engine_action(engine, action):
    if action in ("apply", "start"):
        other = next(name for name in ENGINES if name != engine)
        compose("config", "--quiet")
        compose("stop", other)
        arguments = ["up", "-d"]
        if action == "apply":
            arguments.append("--force-recreate")
        compose(*arguments, engine)
        return f"{ENGINES[engine]} container started. Check Logs for server readiness."
    if action == "stop":
        compose("stop", engine)
        return f"{ENGINES[engine]} stopped."
    if action == "logs":
        return compose("logs", "--no-color", "--tail", "80", engine) or "No logs available."
    return compose("ps", "-a", engine) or "No container has been created."


def save_settings(source, settings):
    lines = []
    remaining = settings.copy()
    for line in source.splitlines(keepends=True):
        match = ASSIGNMENT.fullmatch(line.rstrip("\r\n"))
        if not match or match[1] not in settings:
            lines.append(line)
        elif match[1] in remaining:
            key = match[1]
            lines.append(f"{key}={remaining.pop(key)}\n")
    updated = "".join(lines)
    if remaining and updated and not updated.endswith("\n"):
        updated += "\n"
    updated += "".join(f"{key}={value}\n" for key, value in remaining.items())
    with tempfile.NamedTemporaryFile(mode="w", dir=ROOT, delete=False) as pending:
        path = Path(pending.name)
        try:
            pending.write(updated)
            pending.close()
            os.replace(path, ENV_FILE)
        finally:
            path.unlink(missing_ok=True)


def revision(source):
    return hashlib.sha256(source.encode()).hexdigest()


def engine_form(engine, settings, hidden):
    name = ENGINES[engine]
    prefix = engine.upper()
    model = escape(settings[f"{prefix}_MODEL"])
    context_key = "VLLM_MAX_MODEL_LEN" if engine == "vllm" else "RADIANCE_CONTEXT_LENGTH"
    context = escape(settings[context_key])
    if engine == "vllm":
        options = "".join(
            f'<option value="{value}"{" selected" if settings["VLLM_DTYPE"] == value else ""}>{label}</option>'
            for value, label in DTYPES.items()
        )
        details = f'''<label>GPU memory fraction
            <input name="VLLM_GPU_MEMORY_UTILIZATION" value="{escape(settings["VLLM_GPU_MEMORY_UTILIZATION"])}"
                   type="number" min="0" max="1" step="any" required></label>
            <label>Precision <select name="VLLM_DTYPE">{options}</select></label>'''
    else:
        details = f'''<label>Concurrent sequences
            <input name="RADIANCE_MAX_NUM_SEQS" value="{escape(settings["RADIANCE_MAX_NUM_SEQS"])}"
                   type="number" min="1" step="1" required></label>'''
    actions = "".join(
        f'<button class="secondary" name="action" value="{action}" formnovalidate>{label}</button>'
        for action, label in (("start", "Start"), ("stop", "Stop"), ("status", "Status"), ("logs", "Logs"))
    )
    return f'''<form method="post" class="card" id="{engine}">
      {hidden}<input type="hidden" name="engine" value="{engine}">
      <h2>{name}</h2>
      <label>Model <input name="{prefix}_MODEL" value="{model}" maxlength="256" required></label>
      <div class="grid">
        <label>Context length <input name="{context_key}" value="{context}" type="number" min="1" step="1" required></label>
        {details}
      </div>
      <div class="actions">
        <button name="action" value="apply">Save &amp; apply</button>{actions}
      </div>
    </form>'''


def render(source, message="", error=False):
    settings = settings_from(source)
    hidden = f'''<input type="hidden" name="token" value="{FORM_TOKEN}">
    <input type="hidden" name="revision" value="{revision(source)}">'''
    cards = "".join(engine_form(engine, settings, hidden) for engine in ENGINES)
    notice = (f'<pre class="{"error" if error else "success"}" role="status">{escape(message)}</pre>'
              if message else "")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Inference Manager</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: #0c1420; color: #ecf1f8; font: 1rem/1.5 system-ui, sans-serif; }}
  main {{ max-width: 47rem; margin: 3rem auto; padding: 0 1.25rem; }}
  h1 {{ font-size: clamp(2rem, 6vw, 3rem); line-height: 1.1; margin: 0; letter-spacing: -.04em; }}
  h2 {{ font-size: 1.1rem; margin-top: 0; }}
  p {{ color: #afbed1; margin: .5rem 0 1.25rem; }}
  .card {{ background: #152131; border: 1px solid #31415a; border-radius: 1rem; padding: 1.5rem; }}
  .card + .card {{ margin-top: 1rem; }}
  button.secondary {{ background: #263852; color: #ecf1f8; }}
  .actions {{ display: flex; flex-wrap: wrap; gap: .5rem; }}
  .actions button {{ margin-top: .75rem; }}
  .exit {{ display: flex; justify-content: flex-end; }}
  pre {{ max-height: 22rem; overflow: auto; white-space: pre-wrap; }}
  label {{ display: block; font-weight: 650; }}
  input, select {{ width: 100%; font: inherit; color: inherit; background: #0c1420;
    border: 1px solid #465873; border-radius: .45rem; padding: .6rem .75rem; margin: .35rem 0; }}
  small {{ display: block; color: #afbed1; font-size: .875rem; }}
  .grid {{ display: grid; gap: 1.15rem; margin: 1.15rem 0; grid-template-columns: 1fr 1fr; }}
  button {{ margin-top: 1.25rem; background: #87ead6; color: #0c2423; border: 0;
    padding: .65rem 1rem; border-radius: .45rem; font: inherit; font-weight: 700; cursor: pointer; }}
  :focus-visible {{ outline: 2px solid #87ead6; outline-offset: 3px; }}
  pre {{ padding: .8rem; border-radius: .45rem; background: #0c1420; overflow-x: auto; margin-bottom: 0; }}
  .success, .error {{ padding: .75rem; border: 1px solid currentColor; border-radius: .45rem; }}
  .success {{ color: #87ead6; }} .error {{ color: #ffb3aa; }}
  @media (max-width: 36rem) {{ .grid {{ grid-template-columns: 1fr; }} main {{ margin-top: 1.5rem; }} }}
</style>
</head>
<body><main>
  <h1>Inference Manager</h1>
  <p>Starting or applying one engine stops the other to free the shared GPU.</p>
  {notice}
  {cards}
  <p>When using Hermes, match its context limit to the selected engine.</p>
  <form method="post" class="exit">{hidden}<button class="secondary" name="action" value="exit">Quit manager</button></form>
</main></body></html>"""


class SettingsHandler(BaseHTTPRequestHandler):
    def allowed(self):
        if self.headers.get("Host") != self.server.authority:
            self.send_error(HTTPStatus.FORBIDDEN)
            return False
        if self.path != "/":
            self.send_error(HTTPStatus.NOT_FOUND)
            return False
        return True

    def page(self, source, message="", status=HTTPStatus.OK):
        self.html(render(source, message, status >= 400), status)

    def html(self, content, status=HTTPStatus.OK):
        body = content.encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.allowed():
            self.page(read_env())

    def do_POST(self):
        if not self.allowed():
            return
        if self.headers.get("Origin") not in (None, f"http://{self.server.authority}"):
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        length = self.headers.get("Content-Length", "")
        if not re.fullmatch(r"[0-9]{1,4}", length) or not 0 < int(length) <= 4096:
            self.send_error(HTTPStatus.BAD_REQUEST)
            return
        try:
            form = parse_qs(self.rfile.read(int(length)).decode(), max_num_fields=12)
        except ValueError:
            self.send_error(HTTPStatus.BAD_REQUEST)
            return
        token = form.get("token", [""])[0]
        if not hmac.compare_digest(token.encode(), FORM_TOKEN.encode()):
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        engine = form.get("engine", [""])[0]
        action = form.get("action", [""])[0]
        if action != "exit" and (engine not in ENGINES or action not in ("apply", "start", "stop", "status", "logs")):
            self.send_error(HTTPStatus.BAD_REQUEST)
            return
        if not SETTINGS_LOCK.acquire(blocking=False):
            self.page(read_env(), "A Docker operation is already in progress.", HTTPStatus.CONFLICT)
            return
        try:
            self.handle_action(form, engine, action)
        finally:
            SETTINGS_LOCK.release()

    def handle_action(self, form, engine, action):
        if action == "exit":
            self.html("<!doctype html><title>Inference Manager</title><p>Manager closed. You can close this tab.</p>")
            self.server.shutdown()
            return
        source = read_env()
        if action == "apply":
            if form.get("revision") != [revision(source)]:
                self.page(source, "Settings changed. Review the latest values and try again.", HTTPStatus.CONFLICT)
                return
            try:
                save_settings(source, validate(form, engine))
            except ValueError as error:
                self.page(source, str(error), HTTPStatus.BAD_REQUEST)
                return
            except OSError:
                self.page(source, "Could not save .env. Check the project directory permissions.",
                          HTTPStatus.INTERNAL_SERVER_ERROR)
                return
        try:
            message = engine_action(engine, action)
        except (RuntimeError, OSError, subprocess.SubprocessError) as error:
            detail = str(error)
            if action == "apply":
                detail = f"Settings saved. Docker could not complete the apply operation.\n\n{detail}"
            self.page(read_env(), detail, HTTPStatus.INTERNAL_SERVER_ERROR)
        else:
            self.page(read_env(), message)


def main():
    with ThreadingHTTPServer((ADDRESS, 0), SettingsHandler) as server:
        server.authority = f"{ADDRESS}:{server.server_port}"
        url = f"http://{server.authority}"
        print(f"Inference Manager is available at {url}", flush=True)
        threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
