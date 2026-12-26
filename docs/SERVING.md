# Serving

`hemoptx serve` loads a GGUF model and speaks an OpenAI-compatible HTTP API on loopback. It runs in user space and does not need root.

## Start the server

```text
hemoptx serve model.gguf
hemoptx serve model.gguf --host 127.0.0.1 --port 8081 --max-ctx 4096 --model-id Qwen4-35B-A3B-Q4_K_M --thinking medium
```

| Flag | Default | Meaning |
|------|---------|---------|
| `--host` | `127.0.0.1` | Bind address. Keep the default unless a reverse proxy on the same machine will connect locally. |
| `--port` | `8081` | TCP port. |
| `--max-ctx` | `4096` | Context window used for decode state. Must be greater than 0 and at most the model's context length. |
| `--model-id` | GGUF basename, then `general.name` | Model id reported by `/health` and `/v1/models`. |
| `--thinking` | `medium` | Default thinking level: `off`, `low`, `medium`, `high`, or `xhigh`. |

The process prints `serving <model-id> on <host>:<port>` after weights, decode state, and the listener are ready.

## Endpoints

| Method | Path | Result |
|--------|------|--------|
| `GET` | `/health` | `{"status":"ok","model":"<model-id>"}` |
| `GET` | `/v1/models` | OpenAI model list with the served id |
| `POST` | `/v1/chat/completions` | Chat completion JSON, or SSE when `"stream": true` |

`POST /v1/chat/completions` accepts `messages`, optional `stream`, `stream_options.include_usage`, sampling fields, `stop`, `seed`, `max_tokens`, `reasoning_effort`, `chat_template_kwargs`, `tools`, and `tool_choice`.

Non-streaming replies use `choices[0].message.content`. When the model emits think tags, the reply also includes `choices[0].message.reasoning_content`. Tool calls appear as `choices[0].message.tool_calls` with `finish_reason` `tool_calls`. The parser accepts Qwen4 XML tool markup and Hermes/DeepSeek JSON tool markup.

Streaming replies use `Content-Type: text/event-stream`, send `X-Accel-Buffering: no`, and finish with `data: [DONE]`. Role, `reasoning_content`, `content`, tool-call deltas, and the finish chunk are separate SSE events.

A dummy `Authorization` header is ignored. Other methods on these paths return 405. Unknown paths return 404.

## OpenCode

Point an OpenAI-compatible provider at `http://127.0.0.1:8081/v1`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "hemoptx": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "hemoptx",
      "options": {
        "baseURL": "http://127.0.0.1:8081/v1",
        "apiKey": "dummy"
      },
      "models": {
        "Qwen4-35B-A3B-Q4_K_M": {
          "name": "Qwen4-35B-A3B-Q4_K_M"
        }
      }
    }
  },
  "model": "hemoptx/Qwen4-35B-A3B-Q4_K_M"
}
```

Use the same model id you passed to `--model-id`, or the id printed at startup.

## Hermes Agent

Configure a custom OpenAI-compatible provider:

```yaml
model:
  default: Qwen4-35B-A3B-Q4_K_M
  provider: custom
  base_url: http://127.0.0.1:8081/v1
  api_key: dummy
```

## Reverse proxy

Keep `hemoptx serve` on loopback and terminate TLS or auth in Nginx or Caddy. Disable response buffering so SSE tokens flush immediately.

### Nginx

```nginx
server {
    listen 443 ssl;
    server_name example.com;

    location / {
        proxy_pass http://127.0.0.1:8081;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header Connection "";
        proxy_buffering off;
        proxy_cache off;
        proxy_read_timeout 3600s;
        add_header X-Accel-Buffering no;
    }
}
```

### Caddy

```caddy
example.com {
    reverse_proxy 127.0.0.1:8081 {
        flush_interval -1
    }
}
```

## Graceful shutdown

`SIGINT` (Ctrl-C) and `SIGTERM` stop the server. An idle accept loop wakes promptly. If a completion is in flight, decode cancels on the next token. The process then closes the listener, frees decode state, weights, the expert cache, the CUDA module, and the session, and exits 0.

`SIGPIPE` is ignored, so a client that disconnects mid-stream does not kill the process. The failed write cancels that request and the server keeps listening.
