# OpenAI-compatible server and browser chat

## Send your first request

1. Open **Qwen4 OpenAI API Server** in [`launchers/`](../launchers/README.md) on the PC with the model.
2. In your client, select **OpenAI Chat Completions** and use the printed **API base**, **Model ID**, and **API key**. The starter uses `http://127.0.0.1:8000/v1`. If the key is optional and your client requires one, use `local`.
3. Try a short text message. For images, use **Attach image** in the browser or send an inline image through the API.

This example uses the OpenAI Python SDK and one PNG. Add another image part to compare images in one request.

```python
import base64
from pathlib import Path

from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
model = client.models.list().data[0].id
encoded = base64.b64encode(Path("screenshot.png").read_bytes()).decode("ascii")
result = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": [
        {"type": "text", "text": "What does this screenshot show?"},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}},
    ]}],
)
print(result.choices[0].message.content)
```

### Image uploads

Qwen4 accepts inline PNG with the default `--max-batch-size 1`. Install `warp-nn[vision]` in the server's
Python environment for direct JPEG and WebP uploads. The browser composer
accepts all three formats and converts attachments to PNG before sending.
Use `data:image/jpeg;base64,...` or `data:image/webp;base64,...` for those
formats. Download remote images in your client before submitting them.

The limits are 16 images, 16,777,216 pixels per image, 33,554,432 image pixels
across the request, and 32 MiB for the JSON body. Keep the encoded prompt and
output within the model's context window. The model's image preprocessing
determines the resolution used for inference.

## Qwen with DFlash: one command

On this machine, the installed Qwen GGUF and cached DFlash assistant are discovered
automatically:

```bash
.venv/bin/python examples/qwen_dflash_server.py
```

On another installation, give their paths:

```bash
.venv/bin/python examples/qwen_dflash_server.py /path/to/Qwen3.8-27B-GGUF \
  --dflash-path /path/to/Qwen3.8-27B-DFlash2
```

This shortcut uses the shared server implementation. It enables DFlash, listens on
`0.0.0.0:8000`, generates an API key, and defaults to a 32,768-token context with
up to 16,384 generated tokens. No checkpoint downloads happen automatically.
Use `--host 127.0.0.1` for local-only access, `--port` to change the port, or
`--api-key YOUR_SECRET` to retain a fixed key across restarts. Qwen thinking uses
medium effort by default; `--no-thinking` selects the non-thinking sampling defaults.

After loading, startup prints all connection settings, including:

```text
Model ID: qwen3.8-27b
API key: <generated key>
This PC browser: http://127.0.0.1:8000/
This PC API base: http://127.0.0.1:8000/v1
LAN browser: http://192.168.1.42:8000/
LAN API base: http://192.168.1.42:8000/v1
```

The LAN address is detected on your machine; use the actual printed address.
It also prints ready-to-copy terminal-chat and Aider commands for each address.
On machines with multiple network interfaces, the detected preferred address may
need replacing with the address of the interface shared with the client.

## Qwen4 FP8

Download Alibaba Cloud's official FP8 checkpoint (60.2 GB) and serve it on the
local GPU.

```bash
hf download Qwen/Qwen4-35B-A3B-FP8 \
  --local-dir ~/Models/warp-nn/Qwen/Qwen4-35B-A3B-FP8
.venv/bin/python examples/openai_server.py \
  ~/Models/warp-nn/Qwen/Qwen4-35B-A3B-FP8
```

The server defaults to a 32,768-token context and serves one sequence at a time.
Qwen4 supports streaming, tool calls, and image input. For image input through
Chat Completions, send a user content part of type `image_url` with
`image_url.url` set to a `data:image/png;base64,...` URL. Text follow-ups can
reuse the cached prompt, including images present in the same chat history.

For local image chat, run `examples/qwen_chat.py` with the same checkpoint and
`--multimodal`. Use `/image PATH QUESTION` to ask about an image.

Add `--mtp` to use the checkpoint's embedded predictor for text requests. Image
requests use ordinary decoding.

For opt-in DFlash2 decoding, download the Qwen4 draft and pass its directory to
`--dflash-path`:

```bash
hf download RadixArk/Qwen4-35B-A3B-Dflash2 config.json model.safetensors \
  --local-dir ~/Models/warp-nn/Qwen/Qwen4-35B-A3B-Dflash2
.venv/bin/python examples/openai_server.py \
  ~/Models/warp-nn/Qwen/Qwen4-35B-A3B-FP8 \
  --dflash-path ~/Models/warp-nn/Qwen/Qwen4-35B-A3B-Dflash2
```

DFlash2 uses a row-consistent projection schedule for both ordinary decode and
verification. Its speed depends on how many draft tokens the target accepts.

## Browser chat

Open the printed browser URL. If the server uses a key, enter it in **Settings**.
The **Think before answering** control is in the same menu. The page is served by
the inference server itself: no separate web application, dependencies, account,
CORS setup or browser extension is required. It supports streaming responses,
collapsible thinking, conversation history, new chat and stop. The browser saves
history locally and keeps the API key in page memory. Model text and code render
as text. The Qwen4 desktop launcher opens this same page in its own window.

Browser chat is for conversation and code generation. It does not access or edit
repositories. For file edits and command execution, use a coding client.

## Connect a coding agent

For Aider, follow its [official OpenAI-compatible setup instructions](https://aider.chat/docs/llms/openai-compat.html).
Install it **on the client PC**, then run the command printed by the server from
the repository you want to work on. It looks like:

```bash
aider --model openai/qwen3.8-27b \
  --openai-api-base http://192.168.1.42:8000/v1 \
  --openai-api-key YOUR_PRINTED_KEY
```

Use the printed loopback URL when Aider runs on the server PC. Aider's edits and
commands operate on the client PC; the inference server does not execute tool
calls or provide the coding example's sandbox to external clients. Client-specific
approval and execution policies remain the client's responsibility.

Other clients can use the same base URL, model ID and API key if they support
**OpenAI Chat Completions**. This server implements `/v1/chat/completions` (including
streaming and tool-call responses) and `/v1/models`. It does **not** implement
`/v1/responses`, so select a Chat Completions provider rather than a Responses-only
provider. Compatibility with a particular coding agent still depends on the
agent's requested API features and the model's output.

A dependency-free terminal client is also included:

```bash
python examples/openai_client.py --url http://192.168.1.42:8000/v1 \
  --model qwen3.8-27b --api-key YOUR_PRINTED_KEY
```

Copy that single client file to another PC if desired; it requires only Python.

## General server and concurrency

The underlying example supports Qwen, Muse and Nemotron checkpoints:

```bash
.venv/bin/python examples/openai_server.py /path/to/model \
  --host 0.0.0.0 --port 8000 --api-key YOUR_SECRET
```

Add `--dflash-path` for supported Qwen/Muse assistants. DFlash currently uses one
active inference request at a time; additional requests wait. Without DFlash,
`--max-batch-size 1|2|4|8` enables adaptive native continuous batching. Larger
limits reserve more per-request state. DFlash plus multi-request batching is
rejected explicitly instead of silently disabling acceleration.

`--max-inflight` bounds admitted Chat Completions requests, including requests
waiting for inference. Excess requests receive HTTP 429 with `Retry-After: 1`.
`GET /healthz` reports readiness after model loading. Use the `X-Request-ID`
response header when correlating errors with server logs.

Chat Completions compacts older history as the prompt approaches the context
limit, including image conversations. The server leaves the full transcript
with the client. When a request is compacted, usage includes
`warp_nn_compaction.prompt_tokens_before`. Stream clients can request usage
with `stream_options.include_usage`.

The general server binds to loopback and has no API key by default. Both launchers
serve the browser page and print connection details. The first request can compile
Warp kernels before generation starts.

LAN clients must be able to reach the selected TCP port; allow it through the
host firewall if necessary. This is a small HTTP server without TLS, intended for
a trusted LAN, not direct Internet exposure. The API key controls inference access
but does not encrypt network traffic.
