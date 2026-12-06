# Radeon AI PRO R9700 inference

## Inference Manager

On a fresh checkout, copy `.env.example` to `.env` and adjust it for your machine.
On Linux, run `./launch-inference-manager.sh` or open **Inference Manager** from
the application menu if its launcher is installed. On Windows, double-click
`Launch Inference Manager.cmd`. The app needs Python 3.10+ and the Docker Compose
v2 CLI on your PATH. It opens a local browser tab automatically.

Use **Save & apply** to write the selected engine's settings and recreate its
container. **Start** uses saved settings. Both actions stop the other engine
first because the engines share the GPU. **Status**, **Logs** and **Stop** work
on the selected engine. Linux may prompt for Docker access through PolicyKit.
Use **Quit manager** to close the app while leaving the containers running.

The manager runs on Linux and Windows. The supplied Compose file is for a
Linux ROCm host and requires access to `/dev/kfd` and the configured render
device. On Windows, Docker Desktop needs a Compose configuration and backend
that support your GPU and engine images. The launcher does not provide GPU
passthrough.

On Linux, the manager finds the R9700 by PCI vendor and device ID at each
start, so GPU device renumbering across reboots is handled automatically.
If the manager finds zero or multiple matching render devices, it reports an
error before stopping the other engine.

To start a service from the terminal on Linux, resolve the current render
device first:

```bash
node=$(python3 inference-manager.py --render-node) &&
  R9700_RENDER_NODE="$node" docker compose up -d vllm  # http://127.0.0.1:8000
# Substitute radiance for vllm to use http://127.0.0.1:8001.
```

Both use the same GPU. Run one at a time to give each engine access to the card's memory. Stop either service with `docker compose stop vllm` or `docker compose stop radiance`.

The default settings serve Qwen2.5-0.5B-Instruct through vLLM and the Nemotron-74B IQ8R `.rad` file through Radiance. Models are mounted read-only from the host model directory (`/run/media/nirusha/New Volume/Models` on this machine; the manager's context-limit checks look there too, override with `INFERENCE_MODELS_DIR`). Edit `VLLM_MODEL` or `RADIANCE_MODEL` in `.env` to select a different model, then use **Save & apply**. Use `/models/...` for a local model or a Hugging Face repository ID to download to the service's Docker volume.

```bash
docker compose logs -f vllm
docker compose logs -f radiance
python3 smoke-test.py vllm
python3 smoke-test.py radiance
```

If Docker requires sudo, use `sudo env R9700_RENDER_NODE="$node" docker compose up -d vllm` after resolving the render device. Set `RENDER_GID` in `.env` if the group owning `/dev/kfd` changes.

## Engine settings

The manager exposes these settings per engine. Every value is written to `.env`
and interpolated by `compose.yaml`, so **Save & apply** makes it take effect.
The Model field is a dropdown of models found on the mounted volume (vLLM:
Hugging Face directories and `.gguf` files; Radiance: `.rad` archives) and
still accepts free-text Hugging Face IDs:

| Setting | vLLM | Radiance |
| --- | --- | --- |
| Model | `VLLM_MODEL` | `RADIANCE_MODEL` |
| Context length | `VLLM_MAX_MODEL_LEN` | `RADIANCE_CONTEXT_LENGTH` |
| Max concurrent sequences | `VLLM_MAX_NUM_SEQS` | `RADIANCE_MAX_NUM_SEQS` |
| Precision / dtype | `VLLM_DTYPE` | — |
| GPU memory fraction | `VLLM_GPU_MEMORY_UTILIZATION` | — |
| Tool call parser | `VLLM_TOOL_CALL_PARSER` | — |
| Tensor parallelism | — | `RADIANCE_TP` |
| Placement strategy | — | `RADIANCE_PLACEMENT` |
| Host RAM pool (MiB) | — | `RADIANCE_HOST_POOL_MIB` |

Engines are defined data-driven in `ENGINE_SPECS` at the top of
`inference-manager.py`: adding an engine means adding one `EngineSpec` there
and a matching service in `compose.yaml` — no other code changes. Starting or
applying one engine stops every other engine so the shared GPU is free.

## Safety

- Every **Save & apply** first copies the outgoing `.env` to `.env.bak`, and the
  manager shows a **Restore previous settings** button when that file exists.
  `Save & apply` also starts the engine, so use it deliberately.
- The container is **created before** the other engine is stopped: a bad compose
  config or a missing model path fails without leaving you with nothing running.
- A model path under `/models/...` that does not exist on the volume is rejected
  before anything is stopped.
- Context limits are read from the model itself where possible: `config.json`
  for Hugging Face directories, the header of `.rad` files, and the metadata
  header of `.gguf` files. Split GGUFs are listed once via their first shard.

## Per-model settings memory

Every **Save & apply** also records that engine's field values for the model in
`.model-settings.json` (gitignored, kept to the 100 most recent models per
engine). Picking a model in the dropdown fetches `/defaults` and refills the
form with the values you last saved for it — including the context hint, which
follows the selected model's declared maximum. A model with no history keeps
the current values. Delete `.model-settings.json` to forget everything.

## Hermes Agent

Hermes uses Radiance's local OpenAI-compatible API at `http://127.0.0.1:8001/v1`. Match Hermes's context window to `RADIANCE_CONTEXT_LENGTH` in `.env` (default 32,000; the manager validates it against the model's declared maximum).

```bash
node=$(python3 inference-manager.py --render-node) &&
  R9700_RENDER_NODE="$node" docker compose up -d radiance &&
  ~/.local/bin/hermes
```

If Radiance is still starting, use `docker compose logs -f radiance` and wait for the server to report that it is listening.
