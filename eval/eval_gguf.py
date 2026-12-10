#!/usr/bin/env python3
"""Score a GGUF build through llama-server, matching the ONNX eval exactly.

Same prompts, same system message, same 200-token cap, same held-out split as
predict_onnx.mjs — so the two formats land in one table honestly.

Two prompt modes:

  raw  (default)  Render the chat template here with the same tokenizer and the same
                  enable_thinking=False the ONNX eval uses, then POST the finished string
                  to /completion. Byte-identical input to the ONNX path, and immune to
                  whether a given llama-server build honours chat_template_kwargs.
  chat            POST messages to /v1/chat/completions and let the server apply its
                  embedded template. Useful for proving the OpenAI endpoint works, but the
                  template is the server's, not ours.

The default changed to raw after a smoke test where the chat endpoint echoed the input
verbatim instead of rewriting it. The model was fine; the thinking block was not being
suppressed.

  python eval_gguf.py <gguf> <out.jsonl> [limit] [concurrency] [raw|chat]
"""
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SYSTEM = ("You rewrite a passage so that no personal detail survives. Remove every name, "
          "number, address, date and any combination that could single out one person. "
          "Keep the meaning and the prose. Return only the rewritten passage.")
MAX_NEW_TOKENS = 200
DATA = Path(os.environ.get("DATA", "/data/eval/heldout.jsonl"))
TOKENIZER_SRC = os.environ.get("TOKENIZER_SRC", "bytebanyan/anamika-0.6b-onnx")
STOP = ["<|im_end|>", "<|endoftext|>"]

_TOK = None


def resolve_llama() -> list[str]:
    """Argv prefix for the local llama.cpp server.

    Homebrew and the upstream build ship `llama-server`. The 1.x CLI installed at
    ~/.local/bin/llama is the same binary with a `server` subcommand.
    """
    explicit = os.environ.get("LLAMA_SERVER") or os.environ.get("LLAMA_BIN")
    if explicit:
        binary = explicit
    else:
        candidates = [
            str(Path.home() / ".local/bin/llama"),
            "/opt/llama/llama-server",
            "/opt/llama/build/bin/llama-server",
        ]
        binary = next((c for c in candidates if Path(c).is_file()), None)
        if binary is None:
            binary = shutil.which("llama-server") or shutil.which("llama")
    if not binary:
        raise SystemExit("llama.cpp not found; set LLAMA_SERVER to the binary")
    argv = [binary]
    if Path(binary).name.lower() in {"llama", "llama.exe"}:
        argv.append("server")
    return argv


def publish_progress(path: str, payload: dict) -> None:
    if not path:
        return
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    # One file per writer. Slots finish together and used to race on a shared temp name.
    tmp = dest.with_name(f".{dest.name}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(payload))
    tmp.replace(dest)


def build_prompt(text: str) -> str:
    """The exact string predict_onnx.mjs feeds transformers.js."""
    global _TOK
    if _TOK is None:
        from transformers import AutoTokenizer
        _TOK = AutoTokenizer.from_pretrained(TOKENIZER_SRC)
    return _TOK.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_ready(port: int, timeout: float = 900) -> None:
    deadline = time.time() + timeout
    url = f"http://127.0.0.1:{port}/health"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:  # noqa: BLE001 - server not up yet
            pass
        time.sleep(1)
    raise RuntimeError("llama-server did not become ready")


def _post(port: int, path: str, body: dict, retries: int = 3) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    last = None
    for _ in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                return json.load(r)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:  # noqa: PERF203
            last = e
            time.sleep(2)
    raise RuntimeError(f"{path} failed: {last}")


def ask(port: int, text: str, mode: str) -> str:
    if mode == "chat":
        payload = _post(port, "/v1/chat/completions", {
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": text}],
            "max_tokens": MAX_NEW_TOKENS,
            "temperature": 0.0, "top_k": 1, "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        return payload["choices"][0]["message"]["content"].strip()

    payload = _post(port, "/completion", {
        "prompt": build_prompt(text),
        "n_predict": MAX_NEW_TOKENS,
        "temperature": 0.0, "top_k": 1,
        "stop": STOP, "stream": False,
    })
    return payload["content"].strip()


def main() -> None:
    gguf = Path(sys.argv[1])
    out = Path(sys.argv[2])
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    conc = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    mode = sys.argv[5] if len(sys.argv) > 5 else "raw"

    rows = [json.loads(line) for line in DATA.read_text().splitlines() if line.strip()]
    if limit:
        rows = rows[:limit]

    # heldout.jsonl names the reference rewrite `target`; predict_onnx.mjs renames it to
    # `gold` on the way out. Accept either so this script reads the split directly.
    def gold_of(r: dict) -> str:
        return r.get("gold") or r.get("target") or ""

    port = free_port()
    # Offload every layer to the GPU. Without -ngl llama-server runs CPU-only, which is
    # why the first GGUF eval took 30 tok/s on an A10G that was sitting idle.
    # On Apple Silicon the same flag selects Metal.
    ngl = os.environ.get("GGUF_NGL", "99")
    # Total context is split across slots. GGUF_SLOT_CTX is tokens per slot.
    slot_ctx = int(os.environ.get("GGUF_SLOT_CTX", "4096"))
    # Capture stderr instead of discarding it. The 2026-12-10 run died on
    # "llama-server did not become ready" after 15 minutes with no diagnostic,
    # because stderr went to DEVNULL. One file, printed on failure, fixes that.
    log_path = Path(os.environ.get("LLAMA_SERVER_LOG", "/tmp/llama-server.log"))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = log_path.open("w")
    cmd = resolve_llama() + [
        "-m", str(gguf),
        "--host", "127.0.0.1",
        "--port", str(port), "-np", str(conc), "-c", str(slot_ctx * conc),
        "--no-webui", "-ngl", ngl, "-t", str(os.cpu_count() or 4),
    ]
    print("llama-server:", " ".join(cmd), flush=True)
    server = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=log)
    try:
        t0 = time.time()
        try:
            wait_ready(port)
        except RuntimeError:
            log.flush()
            tail = log_path.read_text(errors="replace").splitlines()[-40:]
            print("llama-server stderr tail:", flush=True)
            for line in tail:
                print("  | " + line, flush=True)
            raise

        print(f"llama-server ready in {time.time() - t0:.0f}s "
              f"({gguf.name}, {conc} slots, mode={mode})", flush=True)

        if mode == "raw":
            build_prompt(rows[0]["input"])  # warm the tokenizer before timing
        print(f"prompt mode: {mode}", flush=True)

        progress_path = os.environ.get("PROGRESS_JSON", "")
        state = {"done": 0, "empty": 0, "errors": 0}
        lock = threading.Lock()
        t_start = time.time()
        out.parent.mkdir(parents=True, exist_ok=True)
        out_f = out.open("w")

        def snapshot() -> None:
            with lock:
                done = state["done"]
                empty = state["empty"]
                errors = state["errors"]
            elapsed = max(time.time() - t_start, 1e-9)
            rate = done / elapsed
            remaining = len(rows) - done
            publish_progress(progress_path, {
                "phase": "predict",
                "gguf": gguf.name,
                "out": str(out),
                "done": done,
                "total": len(rows),
                "empty": empty,
                "errors": errors,
                "rows_per_min": round(rate * 60, 2),
                "eta_sec": round(remaining / rate) if done else None,
                "elapsed_sec": round(elapsed),
                "mode": mode,
                "concurrency": conc,
                "updated": time.time(),
            })

        snapshot()

        def work(row):
            err = ""
            try:
                pred = ask(port, row["input"], mode)
            except Exception as e:  # noqa: BLE001 - one bad row must not drop the run
                pred = ""
                err = str(e)
            # `uid` and `insertions` are what score_leak.py and score_fidelity.py read.
            # run_predictions.py emits both; without them a GGUF run produces predictions
            # that no scorer can consume, which is why no GGUF number has ever existed.
            rec = {"uid": row.get("uid", ""),
                   "input": row["input"],
                   "gold": gold_of(row),
                   "prediction": pred,
                   "insertions": row.get("insertions", [])}
            if err:
                rec["error"] = err
            line = json.dumps(rec, ensure_ascii=False) + "\n"
            with lock:
                out_f.write(line)
                out_f.flush()
                state["done"] += 1
                if not pred.strip():
                    state["empty"] += 1
                if err:
                    state["errors"] += 1
                done = state["done"]
            if done == 1 or done % 25 == 0 or done == len(rows):
                elapsed = max(time.time() - t_start, 1e-9)
                print(f"{done}/{len(rows)}  {done / elapsed * 60:.0f} rows/min"
                      + (f"  ERR {err[:160]}" if err else ""), flush=True)
            snapshot()
            return rec

        try:
            with ThreadPoolExecutor(max_workers=conc) as pool:
                results = list(pool.map(work, rows))
        finally:
            out_f.close()

        empty = sum(1 for r in results if not r["prediction"].strip())
        errors = sum(1 for r in results if r.get("error"))
        exact = sum(1 for r in results
                    if r["prediction"].strip() == r["gold"].strip())
        words = [len(r["prediction"].split()) for r in results]
        print(f"wrote {out}: {len(results)} rows, empty={empty}, errors={errors}, "
              f"exact_gold={exact}, "
              f"mean_words={sum(words) / len(words):.0f}, max_words={max(words)}", flush=True)
        print(f"elapsed {time.time() - t_start:.0f}s", flush=True)
        if errors:
            print(f"ERRORS {errors}/{len(results)} — refusing a partial score", flush=True)
            sys.exit(2)
    finally:
        server.terminate()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()


if __name__ == "__main__":
    main()
