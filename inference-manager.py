#!/usr/bin/env python3
"""Manage the local Radiance Docker Compose service.

Engine options are data-driven: every engine is described by one EngineSpec in
ENGINE_SPECS below. To manage another Compose-based engine, add an EngineSpec
here and a matching service in compose.yaml -- nothing else needs to change.
"""

import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import webbrowser
from dataclasses import dataclass
from html import escape
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
ENV_FILE = ROOT / ".env"
BACKUP_FILE = ROOT / ".env.bak"
MODEL_SETTINGS_FILE = ROOT / ".model-settings.json"
ADDRESS = "127.0.0.1"
FORM_TOKEN = secrets.token_urlsafe(32)

# Host directory that compose.yaml mounts read-only at /models inside the
# containers. Used for context-limit checks on local model paths. Override with
# the INFERENCE_MODELS_DIR environment variable when models live elsewhere.
MODELS_DIR = Path(os.environ.get("INFERENCE_MODELS_DIR") or next(
    (candidate for candidate in ("/home/nirusha/nvme-models",          # symlink to wherever udisks mounted the volume
                                 "/run/media/nirusha/New Volume/Models")
     if Path(candidate).is_dir()),
    "/run/media/nirusha/New Volume/Models"))

MODEL_ID = re.compile(r"[A-Za-z0-9_/][A-Za-z0-9_./-]{0,255}")
METADATA_LIMIT = 4 * 1024 * 1024
SETTINGS_LOCK = threading.Lock()


@dataclass(frozen=True)
class FieldSpec:
    """One editable setting. ``name`` is the suffix appended to the engine prefix."""
    name: str
    label: str
    kind: str = "text"          # "text" | "int" | "fraction" | "select" | "model"
    default: str = ""
    choices: tuple = ()         # select fields: ((value, label), ...)
    minimum: int | None = None
    maximum: int | None = None
    pattern: str | None = None  # server-side fullmatch pattern for text fields
    required: bool = True
    maxlength: int | None = None


@dataclass(frozen=True)
class EngineSpec:
    key: str                    # Docker Compose service name
    name: str                    # display name
    prefix: str                  # environment-variable prefix
    context_field: str           # FieldSpec.name holding the context length
    fields: tuple               # tuple[FieldSpec, ...]


ENGINE_SPECS: dict[str, EngineSpec] = {
    "radiance": EngineSpec(
        key="radiance",
        name="Radiance",
        prefix="RADIANCE",
        context_field="CONTEXT_LENGTH",
        fields=(
            FieldSpec("MODEL", "Model", kind="model", pattern=MODEL_ID.pattern, maxlength=256),
            FieldSpec("CONTEXT_LENGTH", "Context length", kind="int", default="32000", minimum=1),
            FieldSpec("MAX_NUM_SEQS", "Max concurrent sequences", kind="int",
                      default="4", minimum=1),
            FieldSpec("TP", "Tensor parallelism", kind="int", default="1", minimum=0),
            FieldSpec("PLACEMENT", "Placement strategy", kind="select", default="expert_tiered",
                      choices=(("all_vram", "All VRAM"), ("layer_offload", "Layer offload"),
                               ("expert_tiered", "Expert tiered"), ("auto", "Auto"))),
            FieldSpec("HOST_POOL_MIB", "Host RAM pool (MiB)", kind="int",
                      default="28000", minimum=0, required=False),
        ),
    ),
}

ENGINES = {spec.key: spec.name for spec in ENGINE_SPECS.values()}
DEFAULTS = {f"{spec.prefix}_{f.name}": f.default for spec in ENGINE_SPECS.values() for f in spec.fields}
MANAGED_KEYS = frozenset(DEFAULTS)
CONTEXT_FIELDS = {spec.key: f"{spec.prefix}_{spec.context_field}" for spec in ENGINE_SPECS.values()}
ASSIGNMENT = re.compile(
    r"^[ \t]*(?:export[ \t]+)?(" + "|".join(sorted(MANAGED_KEYS, key=len, reverse=True)) + r")[ \t]*=[ \t]*(.*)$"
)


def r9700_render_node(pci_devices=Path("/sys/bus/pci/devices")):
    matches = []
    for device in pci_devices.iterdir():
        try:
            if (device / "vendor").read_text().strip() != "0x1002":
                continue
            if (device / "device").read_text().strip() != "0x7551":
                continue
        except FileNotFoundError:
            continue
        matches.extend(device.glob("drm/renderD[0-9]*"))
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one render device for the AMD R9700 (1002:7551), found {len(matches)}."
        )
    return f"/dev/dri/{matches[0].name}"


def read_env():
    return ENV_FILE.read_text() if ENV_FILE.exists() else ""


def settings_from(source):
    settings = DEFAULTS.copy()
    for line in source.splitlines():
        match = ASSIGNMENT.fullmatch(line)
        if match:
            key, value = match.groups()
            settings[key] = re.split(r"\s+#", value, maxsplit=1)[0].strip().strip("'\"") or DEFAULTS[key]
    return settings


SPLIT_GGUF = re.compile(r"^(?P<base>.+)-(?P<part>[0-9]{5})-of-(?P<count>[0-9]{5})\.gguf$", re.IGNORECASE)


AUXILIARY = re.compile(
    r"(mmproj|(^|[-_])mtp([-_.]|$)|engram|draft|drafter|lilicorr|trunk|per_layer|(^|[-_])ple([-_.]|$))",
    re.IGNORECASE)
ARCHIVE_DIRS = {"archive", "_archive", "old", "trash"}


def radiance_container(path):
    """True when the file is a Radiance container (RAD1/RAD2 magic), not a stray file."""
    try:
        with path.open("rb") as handle:
            return handle.read(4) in (b"RAD1", b"RAD2")
    except OSError:
        return False


def gguf_architecture(path):
    """general.architecture from a GGUF header, or None. Bounded so a huge tokenizer cannot stall the page."""
    try:
        total = path.stat().st_size
        with path.open("rb") as handle:
            header = handle.read(24)
            if len(header) != 24 or header[:4] != b"GGUF":
                return None
            if int.from_bytes(header[4:8], "little") not in (2, 3):
                return None
            pairs = int.from_bytes(header[16:24], "little")
            if pairs > 200_000:
                return None
            offset = 24

            def take(count):
                nonlocal offset
                if count < 0 or offset + count > total or offset + count > METADATA_LIMIT:
                    raise ValueError
                offset += count
                data = handle.read(count)
                if len(data) != count:
                    raise ValueError
                return data

            def string():
                return take(int.from_bytes(take(8), "little")).decode("utf-8", "replace")

            for _ in range(pairs):
                key = string()
                kind = int.from_bytes(take(4), "little")
                if kind == 8:
                    value = string()
                elif kind == 9:
                    element = int.from_bytes(take(4), "little")
                    count = int.from_bytes(take(8), "little")
                    take(count * GGUF_FIXED.get(element, 0))
                    value = None
                else:
                    take(GGUF_FIXED.get(kind, 0))
                    value = None
                if key == "general.architecture":
                    return value
    except (OSError, ValueError):
        return None
    return None


def serveable_gguf(path):
    """A GGUF an engine can actually load as a model: real header, model architecture, not a sidecar."""
    if AUXILIARY.search(path.name):
        return False
    architecture = gguf_architecture(path)
    return bool(architecture) and not architecture.startswith("strata")


def hf_checkpoint(path):
    """A directory an engine can load: config.json plus weight files, not a GGUF folder that merely carries one."""
    try:
        names = {entry.name.lower() for entry in path.iterdir()}
    except OSError:
        return False
    return "config.json" in names and any(
        name.endswith((".safetensors", ".bin")) for name in names)


def local_models(engine):
    """Models available on the mounted volume as (container path, label) pairs.

    Radiance serves .rad archives; the scanner also recognizes Hugging Face
    directories (those containing config.json) and standalone .gguf files for
    other engines. Projector fragments
    (mmproj*) are skipped: they are not loadable models on their own. Split
    GGUF files are listed once, through their first shard.
    """
    if not MODELS_DIR.is_dir():
        return []
    radiance = engine == "radiance"
    found = []

    def add(entry, label=None):
        relative = entry.relative_to(MODELS_DIR).as_posix()
        value = f"/models/{relative}"
        found.append((value, label or value))

    def scan(directory, depth):
        if depth > 3:
            return
        try:
            entries = sorted(directory.iterdir(), key=lambda entry: entry.name.lower())
        except OSError:
            return
        for entry in entries:
            if entry.name.startswith(".") or entry.name.lower() in ARCHIVE_DIRS:
                continue
            try:
                if entry.is_dir():
                    if (not radiance and not AUXILIARY.search(entry.name)
                            and hf_checkpoint(entry)):
                        add(entry)
                    scan(entry, depth + 1)
                elif (not radiance and entry.suffix.lower() == ".gguf"
                        and serveable_gguf(entry)):
                    split = SPLIT_GGUF.fullmatch(entry.name)
                    if split is None:
                        add(entry)
                    elif split["part"] == "00001":
                        add(entry, f"/models/{entry.relative_to(MODELS_DIR).as_posix()} "
                                   f"(split 1/{int(split['count'])})")
                elif radiance and entry.suffix.lower() == ".rad" and radiance_container(entry):
                    add(entry)
            except OSError:
                continue

    scan(MODELS_DIR, 1)
    return found


GGUF_FIXED = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def gguf_context_length(path):
    """Declared context length from a GGUF metadata header, or None.

    Walks the key/value header (GGUF v2/v3) for "<arch>.context_length",
    bounded by METADATA_LIMIT so a huge tokenizer array cannot stall the page.
    """
    try:
        total = path.stat().st_size
        with path.open("rb") as handle:
            header = handle.read(24)
            if len(header) != 24 or header[:4] != b"GGUF":
                return None
            if int.from_bytes(header[4:8], "little") not in (2, 3):
                return None
            pairs = int.from_bytes(header[16:24], "little")
            if pairs > 200_000:
                return None
            offset = 24

            def take(count):
                nonlocal offset
                if count < 0 or offset + count > total or offset + count > METADATA_LIMIT:
                    raise ValueError
                offset += count
                data = handle.read(count)
                if len(data) != count:
                    raise ValueError
                return data

            def skip(count):
                nonlocal offset
                if count < 0 or offset + count > total or offset + count > METADATA_LIMIT:
                    raise ValueError
                offset += count
                handle.seek(count, 1)

            def text():
                length = int.from_bytes(take(8), "little")
                if length > 65535:
                    skip(length)
                    return None
                return take(length).decode("utf-8", "replace")

            architecture = None
            for _ in range(pairs):
                key = text()
                value_type = int.from_bytes(take(4), "little")
                interest = architecture is not None and key == f"{architecture}.context_length"
                if value_type == 8:
                    value = text()
                    if key == "general.architecture" and value:
                        architecture = value
                    elif interest and value and value.isdigit():
                        return int(value)
                elif value_type == 9:
                    item_type = int.from_bytes(take(4), "little")
                    count = int.from_bytes(take(8), "little")
                    if item_type == 8:
                        for _ in range(count):
                            text()
                    elif item_type in GGUF_FIXED:
                        skip(GGUF_FIXED[item_type] * count)
                    else:
                        raise ValueError
                elif value_type in GGUF_FIXED:
                    raw = take(GGUF_FIXED[value_type])
                    if interest:
                        number = int.from_bytes(raw, "little", signed=value_type in (1, 3, 5, 11))
                        if 0 < number <= 999_999_999:
                            return number
                else:
                    raise ValueError
    except (OSError, ValueError):
        return None
    return None


def model_path(model):
    """Host path for a /models/... container path, or None when outside the volume."""
    if not model.startswith("/models/"):
        return None
    root = MODELS_DIR.resolve()
    try:
        path = (root / model.removeprefix("/models/")).resolve()
    except OSError:
        return None
    return path if path.is_relative_to(root) else None


def model_context_limit(model, *, remote=False):
    if not MODEL_ID.fullmatch(model) or ".." in model.split("/"):
        return None
    try:
        path = model_path(model)
        if path is not None:
            if path.suffix.lower() == ".rad":
                with path.open("rb") as weights:
                    header = weights.read(METADATA_LIMIT)
                if header.startswith(b"RAD1"):
                    match = re.search(rb"[\x00.]max_position_embeddings\x00([1-9][0-9]{0,8})\x00", header)
                    if match:
                        return int(match[1])
                return None
            if path.suffix.lower() == ".gguf":
                return gguf_context_length(path)
            config_path = (path if path.is_dir() else path.parent) / "config.json"
            if not config_path.is_relative_to(MODELS_DIR.resolve()):
                return None
            with config_path.open("rb") as config_file:
                metadata = config_file.read(METADATA_LIMIT + 1)
        elif remote and re.fullmatch(r"[\w.-]+/[\w.-]+", model, re.ASCII):
            with urlopen(f"https://huggingface.co/{model}/resolve/main/config.json", timeout=4) as response:
                metadata = response.read(METADATA_LIMIT + 1)
        else:
            return None
        if len(metadata) > METADATA_LIMIT:
            return None
        config = json.loads(metadata)
    except (OSError, RuntimeError, ValueError):
        return None
    if not isinstance(config, dict):
        return None
    text_config = config.get("text_config")
    for section in (text_config, config):
        if isinstance(section, dict):
            for key in ("max_position_embeddings", "n_positions", "max_seq_len", "max_seq_length", "seq_length",
                        "max_sequence_length", "model_max_length"):
                value = section.get(key)
                if type(value) is int and 0 < value <= 999_999_999:
                    return value
    return None


def validate_context(settings, engine):
    spec = ENGINE_SPECS[engine]
    model = settings[f"{spec.prefix}_MODEL"]
    context = settings[CONTEXT_FIELDS[engine]]
    if not re.fullmatch(r"[1-9][0-9]{0,8}", context):
        raise ValueError("Context length must be a positive whole number.")
    path = model_path(model)
    if path is not None and not path.exists():
        # Catch a stale or mistyped model before the other engine is stopped.
        raise ValueError(f"Model path not found on the model volume: {model}")
    limit = model_context_limit(model, remote=True)
    if limit is not None and limit > 0 and int(context) > limit:
        raise ValueError(f"{model} declares a maximum context length of {limit:,} tokens. "
                         "Enter that value or a smaller one.")


def validate(form, engine):
    spec = ENGINE_SPECS[engine]
    settings = {}
    for field_spec in spec.fields:
        key = f"{spec.prefix}_{field_spec.name}"
        value = form.get(key, [""])[0].strip()
        settings[key] = value
        if field_spec.required and not value:
            raise ValueError(f"{field_spec.label} is required.")
        if not value:
            continue
        if field_spec.kind == "int":
            if not re.fullmatch(r"[0-9]{1,9}", value):
                raise ValueError(f"{field_spec.label} must be a whole number.")
            number = int(value)
            if field_spec.minimum is not None and number < field_spec.minimum:
                raise ValueError(f"{field_spec.label} must be at least {field_spec.minimum}.")
            if field_spec.maximum is not None and number > field_spec.maximum:
                raise ValueError(f"{field_spec.label} must be at most {field_spec.maximum}.")
        elif field_spec.kind == "fraction":
            if not re.fullmatch(r"(?:0(?:\.[0-9]+)?|1(?:\.0+)?)", value) or not 0 < float(value) <= 1:
                raise ValueError(f"{field_spec.label} must be greater than 0 and at most 1.")
        elif field_spec.kind == "select":
            if value not in dict(field_spec.choices):
                raise ValueError(f"Choose a supported {field_spec.label.lower()}.")
        elif field_spec.pattern and not re.fullmatch(field_spec.pattern, value):
            if field_spec.name == "MODEL":
                raise ValueError("Enter a Hugging Face model ID or a path inside the container.")
            raise ValueError(f"{field_spec.label} contains unsupported characters.")
        if field_spec.name == "MODEL" and ".." in value.split("/"):
            raise ValueError("Enter a Hugging Face model ID or a path inside the container.")
    validate_context(settings, engine)
    return settings


def compose(*args, render_node=None):
    docker = shutil.which("docker")
    if not docker:
        raise RuntimeError("Docker CLI was not found. Install Docker Engine or Docker Desktop and start it.")
    command = [docker, "compose", "--env-file", str(ENV_FILE)]
    environment = {key: value for key, value in os.environ.items() if key not in MANAGED_KEYS}
    if render_node is None:
        return run_compose(command, environment, args)
    # PolicyKit sanitizes the environment, so pass the detected node through Compose.
    environment.pop("R9700_RENDER_NODE", None)
    with tempfile.TemporaryDirectory(prefix="inference-gpu-") as directory:
        gpu_env = Path(directory) / "gpu.env"
        gpu_env.write_text(f"R9700_RENDER_NODE={render_node}\n")
        return run_compose([*command, "--env-file", str(gpu_env)], environment, args)


def run_compose(command, environment, args):
    command.extend(("-f", str(ROOT / "compose.yaml"), *args))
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
        others = [name for name in ENGINES if name != engine]
        render_node = r9700_render_node() if sys.platform.startswith("linux") else None
        compose("config", "--quiet", render_node=render_node)
        # Create (or recreate) the container without starting it first, so a bad
        # compose config fails before the other engines are stopped and you are
        # left with nothing running. Then free the shared GPU and start it.
        arguments = ["up", "--no-start"]
        if action == "apply":
            arguments.append("--force-recreate")
        compose(*arguments, engine, render_node=render_node)
        if others:
            compose("stop", *others)
        compose("start", engine)
        return f"{ENGINES[engine]} container started. Check Logs for server readiness."
    if action == "stop":
        compose("stop", engine)
        return f"{ENGINES[engine]} stopped."
    if action == "logs":
        return compose("logs", "--no-color", "--tail", "80", engine) or "No logs available."
    return compose("ps", "-a", engine) or "No container has been created."


def write_env(text, *, backup=False):
    """Atomically replace .env; keep the outgoing version as .env.bak when asked."""
    with tempfile.NamedTemporaryFile(mode="w", dir=ROOT, delete=False) as pending:
        path = Path(pending.name)
        try:
            pending.write(text)
            pending.close()
            if backup and ENV_FILE.exists():
                shutil.copy2(ENV_FILE, BACKUP_FILE)
            os.replace(path, ENV_FILE)
        finally:
            path.unlink(missing_ok=True)


def restore_backup():
    """Put back the .env version captured before the most recent write."""
    if not BACKUP_FILE.exists():
        raise ValueError("No previous version of .env has been saved yet.")
    write_env(BACKUP_FILE.read_text())


def load_model_settings():
    """Per-model memory: {"engine": {"model": {"<PREFIX>_FIELD": "value", ...}}}."""
    try:
        data = json.loads(MODEL_SETTINGS_FILE.read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def remember_model_settings(engine, settings):
    """Record the values just saved for this engine's current model (best effort)."""
    spec = ENGINE_SPECS[engine]
    model = settings.get(f"{spec.prefix}_MODEL", "")
    if not model:
        return
    try:
        data = load_model_settings()
        bucket = data.get(engine)
        if not isinstance(bucket, dict):
            bucket = {}
        bucket.pop(model, None)  # re-insert at the end so pruning keeps it
        bucket[model] = {f"{spec.prefix}_{field.name}": settings.get(f"{spec.prefix}_{field.name}", "")
                         for field in spec.fields if field.name != "MODEL"}
        while len(bucket) > 100:
            bucket.pop(next(iter(bucket)))
        data[engine] = bucket
        with tempfile.NamedTemporaryFile(mode="w", dir=ROOT, delete=False) as pending:
            path = Path(pending.name)
            try:
                json.dump(data, pending, indent=2, sort_keys=True)
                pending.close()
                os.replace(path, MODEL_SETTINGS_FILE)
            finally:
                path.unlink(missing_ok=True)
    except OSError:
        pass  # remembering is a convenience; never break a successful save


def model_defaults(engine, model):
    """Saved values and declared context limit for one engine+model."""
    fields, limit = {}, None
    if engine in ENGINES and MODEL_ID.fullmatch(model) and ".." not in model.split("/"):
        bucket = load_model_settings().get(engine)
        if isinstance(bucket, dict):
            stored = bucket.get(model)
            if isinstance(stored, dict):
                fields = {key: value for key, value in stored.items()
                          if isinstance(key, str) and isinstance(value, str)}
        limit = model_context_limit(model)
    return {"fields": fields, "limit": limit}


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
    write_env(updated, backup=True)


def revision(source):
    return hashlib.sha256(source.encode()).hexdigest()


SCRIPT_NONCE = secrets.token_urlsafe(16)
MODEL_SCRIPT = """
function modelToggle(select) {
  var box = document.getElementById(select.name + "_custom");
  if (!box) return;
  var custom = select.value === "__custom__";
  box.style.display = custom ? "" : "none";
  box.required = custom;
}
function modelDefaults(select) {
  if (select.value === "__custom__") return;
  var form = select.form;
  var query = "?engine=" + encodeURIComponent(select.dataset.engine) +
              "&model=" + encodeURIComponent(select.value);
  fetch("/defaults" + query, {headers: {"Accept": "application/json"}})
    .then(function (response) { return response.ok ? response.json() : null; })
    .then(function (data) {
      if (!data) return;
      var fields = data.fields || {};
      Object.keys(fields).forEach(function (key) {
        var input = form.querySelector('[name="' + key + '"]');
        if (input) input.value = fields[key];
      });
      var context = form.querySelector('[name="' + select.dataset.context + '"]');
      var hint = context && context.closest("label") ? context.closest("label").querySelector("small") : null;
      if (hint) {
        hint.textContent = data.limit
          ? "Saved model maximum: " + Number(data.limit).toLocaleString("en-US") + " tokens"
          : "Context limit is checked when model metadata is available.";
      }
    })
    .catch(function () {});
}
document.addEventListener("change", function (event) {
  var target = event.target;
  if (!target || !target.matches || !target.matches("select[data-model]")) return;
  modelToggle(target);
  modelDefaults(target);
});
document.addEventListener("submit", function (event) {
  var form = event.target;
  if (!form.querySelectorAll) return;
  form.querySelectorAll("select[data-model]").forEach(function (select) {
    if (select.value !== "__custom__") return;
    var box = document.getElementById(select.name + "_custom");
    if (!box) return;
    select.disabled = true;
    box.name = select.name;
  });
}, true);
"""


def render_field(env_key, field_spec, raw, hint="", options=(), extra=""):
    raw = raw if raw is not None else ""
    if field_spec.kind == "select":
        options_html = "".join(
            f'<option value="{escape(value)}"{" selected" if raw == value else ""}>{escape(label)}</option>'
            for value, label in field_spec.choices)
        control = f'<select name="{env_key}">{options_html}</select>'
    elif field_spec.kind == "model":
        # A real dropdown of models found on the volume. "Custom..." reveals a
        # text box so Hugging Face IDs can still be typed; MODEL_SCRIPT swaps
        # that box into the field's name on submit when it is chosen.
        if options:
            rows = "".join(
                f'<option{" selected" if value == raw else ""} value="{escape(value)}">{escape(label)}</option>'
                for value, label in options)
            if raw and raw not in [value for value, _ in options]:
                rows = f'<option selected value="{escape(raw)}">{escape(raw)} (current)</option>' + rows
            control = (f'<select name="{env_key}" data-model{extra}>{rows}'
                       '<option value="__custom__">Custom Hugging Face ID…</option></select>'
                       f'<input type="text" id="{escape(env_key)}_custom" style="display:none" '
                       f'placeholder="org/model or /models/..." maxlength="{field_spec.maxlength or 256}">')
        else:
            attributes = 'type="text"'
            if field_spec.maxlength:
                attributes += f' maxlength="{field_spec.maxlength}"'
            if field_spec.required:
                attributes += " required"
            control = f'<input name="{env_key}" value="{escape(raw)}" {attributes}>'
    elif field_spec.kind in ("int", "fraction"):
        step = "any" if field_spec.kind == "fraction" else "1"
        attributes = f'type="number" step="{step}"'
        if field_spec.minimum is not None:
            attributes += f' min="{field_spec.minimum}"'
        if field_spec.maximum is not None:
            attributes += f' max="{field_spec.maximum}"'
        if field_spec.required:
            attributes += " required"
        control = f'<input name="{env_key}" value="{escape(raw)}" {attributes}>'
    else:
        attributes = 'type="text"'
        if field_spec.maxlength:
            attributes += f' maxlength="{field_spec.maxlength}"'
        if field_spec.pattern:
            attributes += f' pattern="{escape(field_spec.pattern)}"'
        if field_spec.required:
            attributes += " required"
        control = f'<input name="{env_key}" value="{escape(raw)}" {attributes}>'
    hint_html = f"<small>{escape(hint)}</small>" if hint else ""
    return f'<label>{escape(field_spec.label)} {control}{hint_html}</label>'


def engine_form(engine, settings, hidden):
    spec = ENGINE_SPECS[engine]
    context_key = CONTEXT_FIELDS[engine]
    model = settings.get(f"{spec.prefix}_MODEL", "")
    model_options = local_models(engine)
    if model and model not in [value for value, _ in model_options]:
        model_options.insert(0, (model, f"{model} (current)"))
    limit = model_context_limit(model)
    limit_hint = (f"Saved model maximum: {limit:,} tokens" if limit is not None else
                  "Context limit is checked when model metadata is available.")
    model_hint = ("Pick a local model, or choose Custom… for a Hugging Face ID." if model_options else
                  "No local models found: check the model volume is mounted, or type a Hugging Face ID.")
    inputs = []
    for field_spec in spec.fields:
        env_key = f"{spec.prefix}_{field_spec.name}"
        if field_spec.kind == "model":
            inputs.append(render_field(env_key, field_spec, settings.get(env_key, field_spec.default),
                                       model_hint, options=model_options,
                                       extra=f' data-engine="{engine}" data-context="{context_key}"'))
            continue
        hint = limit_hint if env_key == context_key else ""
        inputs.append(render_field(env_key, field_spec, settings.get(env_key, field_spec.default), hint))
    model_input, *rest = inputs
    actions = "".join(
        f'<button class="secondary" name="action" value="{action}" formnovalidate>{label}</button>'
        for action, label in (("start", "Start"), ("stop", "Stop"), ("status", "Status"), ("logs", "Logs"))
    )
    return f'''<form method="post" class="card" id="{engine}">
      {hidden}<input type="hidden" name="engine" value="{engine}">
      <h2>{spec.name}</h2>
      {model_input}
      <div class="grid">
        {"".join(rest)}
      </div>
      <div class="actions">
        <button name="action" value="apply">Save &amp; apply</button>{actions}
      </div>
    </form>'''


def render(source, message="", error=False):
    settings = settings_from(source)
    hidden = f'''<input type="hidden" name="token" value="{FORM_TOKEN}">
    <input type="hidden" name="revision" value="{revision(source)}">'''
    cards = "".join(engine_form(engine, settings, hidden) for engine in ENGINE_SPECS)
    restore = ('<button class="secondary" name="action" value="revert" formnovalidate>'
               'Restore previous settings</button>' if BACKUP_FILE.exists() else "")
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
  body {{ margin: 0; background: #0c1420; color: #ecf1f8; font: 1rem/1.5 system-ui, sans-serif;
    color-scheme: dark; }}
  main {{ max-width: 47rem; margin: 3rem auto; padding: 0 1.25rem; }}
  h1 {{ font-size: clamp(2rem, 6vw, 3rem); line-height: 1.1; margin: 0; letter-spacing: -.04em; }}
  h2 {{ font-size: 1.1rem; margin-top: 0; }}
  p {{ color: #afbed1; margin: .5rem 0 1.25rem; }}
  .card {{ background: #152131; border: 1px solid #31415a; border-radius: 1rem; padding: 1.5rem; }}
  .card + .card {{ margin-top: 1rem; }}
  button.secondary {{ background: #263852; color: #ecf1f8; }}
  .actions {{ display: flex; flex-wrap: wrap; gap: .5rem; }}
  .actions button {{ margin-top: .75rem; }}
  .exit {{ display: flex; justify-content: flex-end; gap: .5rem; }}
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
  <form method="post" class="exit">{hidden}{restore}<button class="secondary" name="action" value="exit">Quit manager</button></form>
</main>
<script nonce="{SCRIPT_NONCE}">{MODEL_SCRIPT}</script>
</body></html>"""


class SettingsHandler(BaseHTTPRequestHandler):
    def allowed(self):
        if self.headers.get("Host") != self.server.authority:
            self.send_error(HTTPStatus.FORBIDDEN)
            return False
        return True

    def page(self, source, message="", status=HTTPStatus.OK):
        self.html(render(source, message, status >= 400), status)

    def json_response(self, payload):
        body = json.dumps(payload).encode()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def html(self, content, status=HTTPStatus.OK):
        body = content.encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; style-src 'unsafe-inline'; connect-src 'self'; "
                         f"script-src 'nonce-{SCRIPT_NONCE}'; form-action 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self.allowed():
            return
        if self.path == "/":
            self.page(read_env())
        elif self.path.startswith("/defaults?"):
            query = parse_qs(self.path.partition("?")[2], max_num_fields=4)
            self.json_response(model_defaults(query.get("engine", [""])[0], query.get("model", [""])[0]))
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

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
            form = parse_qs(self.rfile.read(int(length)).decode(), max_num_fields=30)
        except ValueError:
            self.send_error(HTTPStatus.BAD_REQUEST)
            return
        token = form.get("token", [""])[0]
        if not hmac.compare_digest(token.encode(), FORM_TOKEN.encode()):
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        engine = form.get("engine", [""])[0]
        action = form.get("action", [""])[0]
        if action not in ("exit", "revert") and (engine not in ENGINES
                or action not in ("apply", "start", "stop", "status", "logs")):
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
        if action == "revert":
            try:
                restore_backup()
            except (OSError, ValueError) as error:
                self.page(read_env(), str(error), HTTPStatus.BAD_REQUEST)
                return
            self.page(read_env(), "Previous settings restored from .env.bak.")
            return
        source = read_env()
        if action == "start":
            try:
                validate_context(settings_from(source), engine)
            except ValueError as error:
                self.page(source, str(error), HTTPStatus.BAD_REQUEST)
                return
        if action == "apply":
            if form.get("revision") != [revision(source)]:
                self.page(source, "Settings changed. Review the latest values and try again.", HTTPStatus.CONFLICT)
                return
            try:
                settings = validate(form, engine)
                save_settings(source, settings)
                remember_model_settings(engine, settings)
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
    try:
        preferred = int(os.environ.get("INFERENCE_MANAGER_PORT", "8765"))
    except ValueError:
        preferred = 8765
    try:
        server = ThreadingHTTPServer((ADDRESS, preferred), SettingsHandler)
    except OSError:
        # Preferred port busy: fall back to a random one so the manager still starts.
        server = ThreadingHTTPServer((ADDRESS, 0), SettingsHandler)
    with server:
        server.authority = f"{ADDRESS}:{server.server_port}"
        url = f"http://{server.authority}"
        print(f"Inference Manager is available at {url}", flush=True)
        threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    if sys.argv[1:] == ["--render-node"]:
        try:
            print(r9700_render_node())
        except (RuntimeError, OSError) as error:
            sys.exit(str(error))
    else:
        main()