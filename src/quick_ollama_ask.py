#!/usr/bin/env python3
"""quick-ollama-ask — query the local Ollama server and print the answer.

Deliberately stdlib-only, so it runs with zero install step. Mirrors the quick-ai-search CLI contract
(one-shot query, --continue for follow-ups, same format flags and exit codes).
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

VERSION = "0.1.0"
DEFAULT_HOST = os.environ.get("QOA_HOST", "http://127.0.0.1:11434")
# Override with QOA_MODEL, or per call with --model.
DEFAULT_MODEL = os.environ.get("QOA_MODEL", "gemma4:latest")
DEFAULT_CTX = int(os.environ.get("QOA_CTX", "32768"))

ROOT = Path(__file__).resolve().parent.parent
SESSION_DIR = ROOT / ".sessions"

HELP = f"""quick-ollama-ask v{VERSION} — Ask the local Ollama server, from the shell.

Usage:
  quick-ollama-ask <prompt...>          Render Markdown to stdout
  quick-ollama-ask --json <prompt...>   Emit JSON (answer + timing metrics)
  quick-ollama-ask --quiet <prompt...>  Print only the answer text
  quick-ollama-ask --plain <prompt...>  Plain text, no Markdown heading

Model / inference:
  --model=<name>        Model tag (default: {DEFAULT_MODEL}, env QOA_MODEL)
  --ctx=<n>             Context window (default: {DEFAULT_CTX}, env QOA_CTX)
  --temp=<f>            Temperature (default: 0 — deterministic, best for extraction)
  --predict=<n>         Max tokens to generate (default: unlimited)
  --system=<text>       System prompt for this turn / new session
  --timeout=<sec>       Wall timeout (default: 600)

Context input:
  --file=<path>         Append a file as context. Repeatable. Use for HTML/DOM dumps.
  (stdin)               Piped stdin is appended as context automatically:
                          curl -s $URL | quick-ollama-ask "extract the price selector"

Session:
  --continue, -c        Continue the previous thread instead of starting fresh
  --session=<name>      Named thread (default: "last"). One-shot calls always
                        overwrite "last", so name a session to protect a thread
                        from being clobbered by an unrelated question.
  --new                 Wipe the named session before asking
  --history             Print the stored thread and exit
  --sessions            List stored sessions and exit

Other:
  --stream              Stream tokens to stdout as they arrive
  --think               Also print the model's reasoning block, if it emits one
  --stats               Print prefill / generate throughput to stderr
  --models              List models available on the server and exit
  --host=<url>          Ollama base URL (default: {DEFAULT_HOST}, env QOA_HOST)
  --help, -h            Show this help
  --version, -v         Show version

Notes:
  • Multi-word prompts can be passed unquoted.
  • Sessions are stored as JSON under {SESSION_DIR}.
  • --stats reports prefill tok/s separately from generate tok/s. Prefill is the
    number that matters for DOM-scale prompts.
  • Exit codes: 0 success · 1 runtime error · 2 bad arguments · 3 server unreachable.

Examples:
  quick-ollama-ask what is the CDP command to dump a DOM
  quick-ollama-ask --file=page.html --quiet "return only the product CSS selector"
  quick-ollama-ask --model=qwen3-coder:30b --stats write a CDP pagination loop
  quick-ollama-ask -c "now handle the case where the price is in a data attribute"
  quick-ollama-ask --json --file=page.html "selectors as JSON" | jq .answer
"""


class Bad(Exception):
    """Bad arguments — exit 2."""


class Unreachable(Exception):
    """Server not answering — exit 3."""


def parse_args(argv):
    a = {
        "prompt": "", "format": "markdown", "model": DEFAULT_MODEL,
        "ctx": DEFAULT_CTX, "temp": 0.0, "predict": None, "system": None,
        "timeout": 600.0, "files": [], "cont": False, "session": "last",
        "new": False, "history": False, "sessions": False, "stream": False,
        "think": False, "stats": False, "models": False, "host": DEFAULT_HOST,
        "help": False, "version": False,
    }
    pos = []
    for x in argv:
        if x in ("--help", "-h"):        a["help"] = True
        elif x in ("--version", "-v"):   a["version"] = True
        elif x == "--json":              a["format"] = "json"
        elif x in ("--quiet", "-q"):     a["format"] = "quiet"
        elif x == "--plain":             a["format"] = "plain"
        elif x in ("--continue", "-c"):  a["cont"] = True
        elif x == "--new":               a["new"] = True
        elif x == "--history":           a["history"] = True
        elif x == "--sessions":          a["sessions"] = True
        elif x == "--stream":            a["stream"] = True
        elif x == "--think":             a["think"] = True
        elif x == "--stats":             a["stats"] = True
        elif x == "--models":            a["models"] = True
        elif x.startswith("--model="):   a["model"] = x[8:]
        elif x.startswith("--session="): a["session"] = x[10:]
        elif x.startswith("--system="):  a["system"] = x[9:]
        elif x.startswith("--host="):    a["host"] = x[7:].rstrip("/")
        elif x.startswith("--file="):    a["files"].append(x[7:])
        elif x.startswith("--ctx="):     a["ctx"] = int(x[6:])
        elif x.startswith("--temp="):    a["temp"] = float(x[7:])
        elif x.startswith("--predict="): a["predict"] = int(x[10:])
        elif x.startswith("--timeout="): a["timeout"] = max(5.0, float(x[10:]))
        elif x.startswith("--"):         raise Bad(f"Unknown flag: {x}")
        else:                            pos.append(x)
    a["prompt"] = " ".join(pos).strip()
    return a


def post(host, path, payload, timeout, stream=False):
    req = urllib.request.Request(
        host + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")[:400]
        raise RuntimeError(f"server returned HTTP {e.code}: {body}")
    except urllib.error.URLError as e:
        raise Unreachable(f"cannot reach Ollama at {host} ({e.reason}). "
                          f"Is `ollama serve` running?")


def get_models(host, timeout=10):
    try:
        with urllib.request.urlopen(host + "/api/tags", timeout=timeout) as r:
            return [m["name"] for m in json.load(r).get("models", [])]
    except urllib.error.URLError as e:
        raise Unreachable(f"cannot reach Ollama at {host} ({e.reason}).")


def session_path(name):
    return SESSION_DIR / f"{name}.json"


def load_session(name):
    p = session_path(name)
    if not p.exists():
        return []
    try:
        return json.loads(p.read_text()).get("messages", [])
    except (json.JSONDecodeError, OSError):
        return []


def save_session(name, model, messages):
    SESSION_DIR.mkdir(parents=True, exist_ok=True)
    session_path(name).write_text(json.dumps(
        {"model": model, "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
         "messages": messages}, indent=2))


def build_context(files):
    """Read --file inputs plus piped stdin into one context block."""
    parts = []
    for f in files:
        p = Path(f)
        if not p.exists():
            raise Bad(f"--file not found: {f}")
        parts.append(f"--- file: {p.name} ---\n{p.read_text(errors='replace')}")
    if not sys.stdin.isatty():
        piped = sys.stdin.read().strip()
        if piped:
            parts.append(f"--- stdin ---\n{piped}")
    return "\n\n".join(parts)


def chat(a):
    messages = load_session(a["session"]) if a["cont"] else []
    if a["cont"] and not messages:
        sys.stderr.write(f"Note: session '{a['session']}' was empty — starting a new thread.\n")
    if a["system"] and not any(m["role"] == "system" for m in messages):
        messages.insert(0, {"role": "system", "content": a["system"]})

    ctx_block = build_context(a["files"])
    user = f"{a['prompt']}\n\n{ctx_block}" if ctx_block else a["prompt"]
    messages.append({"role": "user", "content": user})

    opts = {"num_ctx": a["ctx"], "temperature": a["temp"]}
    if a["predict"] is not None:
        opts["num_predict"] = a["predict"]
    payload = {"model": a["model"], "messages": messages,
               "stream": a["stream"], "options": opts}

    t0 = time.time()
    resp = post(a["host"], "/api/chat", payload, a["timeout"])

    if a["stream"]:
        chunks, thinks, final = [], [], {}
        for line in resp:
            if not line.strip():
                continue
            d = json.loads(line)
            msg = d.get("message", {})
            # Reasoning models stream `thinking` separately from `content`; without
            # capturing it, eval_count looks wildly larger than the visible answer.
            if msg.get("thinking"):
                thinks.append(msg["thinking"])
            piece = msg.get("content", "")
            if piece:
                chunks.append(piece)
                sys.stdout.write(piece)
                sys.stdout.flush()
            if d.get("done"):
                final = d
        sys.stdout.write("\n")
        answer, thinking, meta = "".join(chunks), "".join(thinks), final
    else:
        meta = json.load(resp)
        answer = meta.get("message", {}).get("content", "")
        thinking = meta.get("message", {}).get("thinking", "") or ""

    if not answer.strip():
        raise RuntimeError(f"model '{a['model']}' returned an empty response.")

    messages.append({"role": "assistant", "content": answer})
    save_session(a["session"], a["model"], messages)

    pe, ped = meta.get("prompt_eval_count", 0), meta.get("prompt_eval_duration", 0)
    ec, ed = meta.get("eval_count", 0), meta.get("eval_duration", 0)
    return {
        "prompt": a["prompt"], "model": a["model"], "session": a["session"],
        "answer": answer.strip(), "thinking": thinking.strip(),
        "metrics": {
            "prompt_tokens": pe,
            "prefill_tok_s": round(pe / (ped / 1e9), 1) if ped else None,
            "generated_tokens": ec,
            "generate_tok_s": round(ec / (ed / 1e9), 1) if ed else None,
            "wall_s": round(time.time() - t0, 2),
        },
    }


def render(r, fmt):
    if fmt == "json":
        return json.dumps(r, indent=2) + "\n"
    if fmt == "quiet":
        return r["answer"] + "\n"
    if fmt == "plain":
        return f"{r['prompt']}\n{'=' * len(r['prompt'])}\n\n{r['answer']}\n"
    return f"# {r['prompt']}\n\n{r['answer']}\n"


def stats_line(m, model):
    pf = f"{m['prefill_tok_s']} tok/s" if m["prefill_tok_s"] else "n/a"
    gn = f"{m['generate_tok_s']} tok/s" if m["generate_tok_s"] else "n/a"
    return (f"[{model}] prefill {m['prompt_tokens']} tok @ {pf} | "
            f"gen {m['generated_tokens']} tok @ {gn} | wall {m['wall_s']}s\n")


def main():
    try:
        a = parse_args(sys.argv[1:])
    except (Bad, ValueError) as e:
        sys.stderr.write(f"{e}\n\n{HELP}")
        return 2

    if a["help"]:
        sys.stdout.write(HELP)
        return 0
    if a["version"]:
        sys.stdout.write(f"quick-ollama-ask v{VERSION}\n")
        return 0

    try:
        if a["models"]:
            for m in get_models(a["host"]):
                sys.stdout.write(m + "\n")
            return 0

        if a["sessions"]:
            if not SESSION_DIR.exists():
                sys.stderr.write("No sessions yet.\n")
                return 0
            for p in sorted(SESSION_DIR.glob("*.json")):
                d = json.loads(p.read_text())
                turns = sum(1 for m in d.get("messages", []) if m["role"] == "user")
                sys.stdout.write(f"{p.stem:20s} {turns:3d} turns  "
                                 f"{d.get('model','?'):22s} {d.get('updated','')}\n")
            return 0

        if a["history"]:
            for m in load_session(a["session"]):
                sys.stdout.write(f"\n## {m['role']}\n\n{m['content']}\n")
            return 0

        if a["new"]:
            session_path(a["session"]).unlink(missing_ok=True)

        if not a["prompt"]:
            sys.stderr.write(f"Error: prompt required.\n\n{HELP}")
            return 2

        r = chat(a)
        if a["think"] and r["thinking"]:
            sys.stderr.write(f"--- thinking ---\n{r['thinking']}\n--- /thinking ---\n")
        if a["stats"]:
            sys.stderr.write(stats_line(r["metrics"], r["model"]))
        # --stream already emitted the answer; only non-default formats need a re-render.
        if not a["stream"] or a["format"] == "json":
            sys.stdout.write(render(r, a["format"]))
        return 0

    except Bad as e:
        sys.stderr.write(f"Error: {e}\n")
        return 2
    except Unreachable as e:
        sys.stderr.write(f"Error: {e}\n")
        return 3
    except KeyboardInterrupt:
        sys.stderr.write("\nInterrupted.\n")
        return 1
    except Exception as e:
        sys.stderr.write(f"Error: {e}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
