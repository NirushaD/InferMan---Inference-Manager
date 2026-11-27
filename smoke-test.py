#!/usr/bin/env python3
"""Send one chat completion to the selected local inference server."""

import argparse
import json
from urllib.request import Request, urlopen

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("service", choices=["vllm", "radiance"])
args = parser.parse_args()
port = {"vllm": 8000, "radiance": 8001}[args.service]
base = f"http://127.0.0.1:{port}/v1"

with urlopen(f"{base}/models", timeout=10) as response:
    model = json.load(response)["data"][0]["id"]

request = Request(
    f"{base}/chat/completions",
    data=json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": "Reply with the word hello."}],
        "max_tokens": 32,
        "temperature": 0,
    }).encode(),
    headers={"Content-Type": "application/json"},
)
with urlopen(request, timeout=120) as response:
    completion = json.load(response)

message = completion["choices"][0]["message"]
if not (message.get("content") or message.get("reasoning_content")):
    raise SystemExit(f"{args.service} returned an empty completion")
print(f"{args.service} ({model}): {message}")
