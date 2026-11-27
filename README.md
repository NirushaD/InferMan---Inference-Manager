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

From this directory, start either service:

```bash
docker compose up -d vllm       # http://127.0.0.1:8000
docker compose up -d radiance   # http://127.0.0.1:8001
```

Both use the same GPU. Run one at a time to give each engine access to the card's memory. Stop either service with `docker compose stop vllm` or `docker compose stop radiance`.

The local settings use Qwen2.5-0.5B-Instruct for vLLM and MiniCPM5-2B IQ8R for Radiance. Both are stored under `~/models` and mounted read-only. Edit `VLLM_MODEL` or `RADIANCE_MODEL` in `.env` to select a different model, then run `docker compose up -d --force-recreate SERVICE`. Use `/models/...` for a local model or a Hugging Face repository ID to download to the service's Docker volume.

```bash
docker compose logs -f vllm
docker compose logs -f radiance
python3 smoke-test.py vllm
python3 smoke-test.py radiance
```

If GPU numbering changes, set `R9700_RENDER_NODE` in `.env` to the output of `readlink -f /dev/dri/by-path/pci-0000:03:00.0-render`. Set `RENDER_GID` if the group owning `/dev/kfd` changes.

## Hermes Agent

Hermes uses Radiance's local OpenAI-compatible API at `http://127.0.0.1:8001/v1`. The Radiance context limit is set to 65,536 tokens in `.env` for Hermes.

```bash
docker compose up -d radiance
~/.local/bin/hermes
```

If Radiance is still starting, use `docker compose logs -f radiance` and wait for the server to report that it is listening.
