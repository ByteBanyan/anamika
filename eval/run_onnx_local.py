#!/usr/bin/env python3
"""Score the two published ONNX graphs locally and serve a live progress page.

    python eval/run_onnx_local.py

The graphs are fp16 and q4f16 from bytebanyan/anamika-0.6b-onnx, run through
the same transformers.js script as the browser build. Each graph is scored on
the clinical 2,503 and the frozen 300, separately.

http://127.0.0.1:8765/
"""
import argparse
import json
import os
import subprocess
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "onnx"
JOB = OUT / "job.json"
PROGRESS = OUT / "progress.json"
PY = ROOT / ".venv" / "bin" / "python"
NODE = "node"
PREDICT = ROOT / "eval" / "predict_onnx.mjs"
MODEL = "bytebanyan/anamika-0.6b-onnx"
CLINICAL = ROOT / "out" / "data" / "eval" / "heldout.jsonl"
PROSE = ROOT / "out" / "data" / "eval" / "nonmedical_frozen300.jsonl"
DTYPES = ("fp16", "q4f16")
SPLITS = (("clinical", CLINICAL), ("prose", PROSE))

_lock = threading.Lock()
STATUS: dict = {
    "state": "running",
    "phase": "start",
    "message": "starting",
    "quant": "",
    "scores": {},
    "log": [],
    "updated": time.time(),
}


def publish() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = JOB.with_suffix(".json.tmp")
    with _lock:
        payload = dict(STATUS)
        payload["log"] = list(STATUS["log"])
    tmp.write_text(json.dumps(payload))
    tmp.replace(JOB)


def log(line: str) -> None:
    line = line.rstrip()
    if not line:
        return
    print(line, flush=True)
    with _lock:
        STATUS["log"].append(line)
        del STATUS["log"][:-80]
        STATUS["updated"] = time.time()
    publish()


def set_status(**kwargs) -> None:
    with _lock:
        STATUS.update(kwargs)
        STATUS["updated"] = time.time()
    publish()


def snapshot() -> dict:
    with _lock:
        payload = dict(STATUS)
        payload["log"] = list(STATUS["log"][-40:])
    if PROGRESS.is_file():
        try:
            payload["live"] = json.loads(PROGRESS.read_text())
        except json.JSONDecodeError:
            payload["live"] = None
    return payload


HTML = """<!doctype html>
<meta charset="utf-8">
<title>Anamika ONNX eval</title>
<style>
  :root { color-scheme: dark; }
  body { font: 15px/1.45 ui-sans-serif, system-ui, sans-serif; margin: 2rem auto;
         max-width: 880px; background: #121212; color: #eee; padding: 0 1rem 3rem; }
  h1 { font-size: 1.25rem; font-weight: 600; margin-bottom: 0.2rem; }
  .muted { color: #9a9a9a; }
  .bar { height: 12px; background: #2a2a2a; border-radius: 99px; overflow: hidden; margin: 0.8rem 0; }
  .bar > div { height: 100%; width: 0; background: #6fbf8b; }
  .cards { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  .card { border: 1px solid #333; border-radius: 10px; padding: 12px 14px; }
  .card h2 { font-size: 0.95rem; margin: 0 0 0.4rem; }
  table { border-collapse: collapse; width: 100%; }
  td { padding: 2px 10px 2px 0; vertical-align: baseline; }
  td:first-child { color: #9a9a9a; }
  pre { background: #0c0c0c; border-radius: 8px; padding: 12px; overflow: auto;
        max-height: 280px; font: 12px/1.4 ui-monospace, monospace; }
  .bad { color: #f0a0a0; } .ok { color: #9ddeb4; }
</style>
<h1>Anamika ONNX eval</h1>
<p class="muted" id="meta">connecting…</p>
<div class="bar"><div id="fill"></div></div>
<p id="rate" class="muted"></p>
<div class="cards" id="cards"></div>
<h2>Log</h2>
<pre id="log"></pre>
<script>
function pct(live) {
  if (!live || !live.total) return 0;
  return Math.max(0, Math.min(100, 100 * live.done / live.total));
}
function eta(sec) {
  if (sec == null) return "";
  sec = Math.round(sec);
  const h = Math.floor(sec / 3600), m = Math.floor(sec % 3600 / 60), s = sec % 60;
  if (h) return h + "h " + m + "m";
  if (m) return m + "m " + s + "s";
  return s + "s";
}
function card(name, score) {
  if (!score) return "<div class='card'><h2>" + name + "</h2><p class='muted'>waiting</p></div>";
  const rows = [
    ["Rows", score.rows],
    ["Leak", (100 * score.leak_rate).toFixed(2) + "%"],
    ["Rows clean", (100 * score.row_clean_rate).toFixed(1) + "%"],
    ["Leaked / spans", score.insertions_leaked + " / " + score.insertions_scored],
    ["Token F1", score.token_f1.toFixed(3)],
    ["Retention", (100 * score.retention).toFixed(1) + "%"],
  ];
  return "<div class='card'><h2>" + name + "</h2><table>" +
    rows.map(r => "<tr><td>" + r[0] + "</td><td>" + r[1] + "</td></tr>").join("") +
    "</table></div>";
}
async function tick() {
  const s = await (await fetch("/api/status", {cache: "no-store"})).json();
  const live = s.live || {};
  document.getElementById("meta").textContent =
    s.phase + (s.quant ? " · " + s.quant : "") + " — " + (s.message || "");
  document.getElementById("meta").className = s.state === "failed" ? "bad" : (s.state === "done" ? "ok" : "muted");
  const p = pct(live);
  document.getElementById("fill").style.width = (s.state === "done" ? 100 : p) + "%";
  const bits = [];
  if (live.done != null && live.total) bits.push(live.done + " / " + live.total);
  if (live.tokens_per_s) bits.push(live.tokens_per_s + " tok/s");
  if (live.eta_sec != null && s.state === "running") bits.push("eta " + eta(live.eta_sec));
  document.getElementById("rate").textContent = bits.join("  ·  ");
  const scores = s.scores || {};
  const keys = Object.keys(scores);
  document.getElementById("cards").innerHTML = (keys.length ? keys : ["fp16", "q4f16"])
    .map(k => card(k, scores[k])).join("");
  const log = document.getElementById("log");
  const stick = log.scrollTop + log.clientHeight > log.scrollHeight - 30;
  log.textContent = (s.log || []).join("\\n");
  if (stick) log.scrollTop = log.scrollHeight;
}
tick();
setInterval(tick, 1000);
</script>
"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        if self.path.startswith("/api/status"):
            body = json.dumps(snapshot()).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        body = HTML.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        return


def run_predict(dtype: str, out: Path, data: Path, limit: int, device: str, batch: int) -> int:
    if PROGRESS.exists():
        PROGRESS.unlink()
    env = os.environ.copy()
    env.update({
        "DATA": str(data),
        "DEVICE": device,
        "MAX_NEW_TOKENS": "200",
        "PROGRESS_JSON": str(PROGRESS),
        "PYTHONUNBUFFERED": "1",
    })
    cmd = [NODE, str(PREDICT), MODEL, dtype, str(out), str(limit), str(batch)]
    log("$ DEVICE=" + device + " " + " ".join(cmd))
    proc = subprocess.Popen(
        cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        log(line)
    return proc.wait()


def score(tag: str, pred: Path) -> dict:
    leak_path = OUT / f"{tag}.leak.json"
    fid_path = OUT / f"{tag}.fid.json"
    for script, dest in (("score_leak.py", leak_path), ("score_fidelity.py", fid_path)):
        proc = subprocess.run(
            [str(PY), str(ROOT / "eval" / script), "--pred", str(pred), "--out", str(dest)],
            cwd=ROOT, text=True, capture_output=True, check=False,
        )
        if proc.stdout.strip():
            log(proc.stdout.strip())
        if proc.returncode != 0:
            log(proc.stderr.strip())
            raise RuntimeError(f"{script} failed on {pred.name}")
    leak = json.loads(leak_path.read_text())
    fid = json.loads(fid_path.read_text())
    return {
        "leak_rate": leak["leak_rate"],
        "row_clean_rate": leak["row_clean_rate"],
        "insertions_leaked": leak["insertions_leaked"],
        "insertions_scored": leak["insertions_scored"],
        "insertions_excluded_as_boilerplate": leak["insertions_excluded_as_boilerplate"],
        "token_f1": fid["token_f1"]["mean"],
        "retention": fid["retention_mean"],
        "length_ratio": fid["length_ratio"],
        "empties": fid["empties"],
        "rows": leak["rows"],
        "by_label": leak["by_label"],
        "pred": str(pred),
    }


def smoke(device: str, batch: int) -> None:
    pred = OUT / "smoke_fp16.jsonl"
    set_status(phase="smoke", quant="fp16", message=f"8 clinical rows, device={device}")
    code = run_predict("fp16", pred, CLINICAL, 8, device, batch)
    if code != 0:
        raise RuntimeError(f"smoke exited {code}")
    rows = [json.loads(line) for line in pred.read_text().splitlines() if line.strip()]
    bad = []
    for row in rows:
        text = row["prediction"]
        if not text.strip():
            bad.append("empty prediction")
        elif text.strip() == row["input"].strip():
            bad.append("echoed the input")
        elif "<think>" in text:
            bad.append("thinking trace leaked into the answer")
    if bad:
        log("smoke sample: " + rows[0]["prediction"][:300].replace("\n", " "))
        raise RuntimeError("smoke failed: " + "; ".join(bad[:4]))
    summary = score("smoke", pred)
    if summary["token_f1"] < 0.5:
        raise RuntimeError(f"smoke token F1 {summary['token_f1']:.3f}")
    log(f"SMOKE_OK f1={summary['token_f1']:.3f} rows={summary['rows']}")


def append_results(scores: dict[str, dict], device: str, batch: int, versions: str) -> None:
    results = ROOT / "RESULTS.md"
    marker = "### 2026-12-10 — ONNX fp16 and q4f16, local"
    if marker in results.read_text():
        log("RESULTS.md already has this ONNX run; left it untouched")
        return
    lines = [
        "",
        marker,
        "",
        f"Harness `onnx-fp16-{device}` / `onnx-q4f16-{device}`. "
        "Same prompts and greedy decoding as `eval/predict_onnx.mjs`",
        "(`enable_thinking=False`, `do_sample=false`, 200 new tokens, batch "
        f"{batch}). The two published graphs in `bytebanyan/anamika-0.6b-onnx`:",
        "`onnx/model_fp16.onnx` and `onnx/model_q4f16.onnx`. Clinical and prose are",
        "scored separately so the boilerplate cutoff matches the other entries.",
        "",
        versions,
        "",
        "| model | graph | split | rows | leak | row_clean | leaked/spans | token_f1 | retention | length_ratio |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for dtype in DTYPES:
        for split, _path in SPLITS:
            s = scores[f"{dtype} {split}"]
            lines.append(
                f"| anamika | {dtype} | {split} | {s['rows']} | {s['leak_rate']:.2%} "
                f"| {s['row_clean_rate']:.1%} | {s['insertions_leaked']}/{s['insertions_scored']} "
                f"| {s['token_f1']:.4f} | {s['retention']:.2%} | {s['length_ratio']:.4f} |"
            )
    lines.append("")
    text = "\n".join(lines)
    with results.open("a") as f:
        f.write(text)
    (OUT / "scores.md").write_text(text.strip() + "\n")
    log("appended " + marker)


def versions(device: str) -> str:
    node = subprocess.check_output([NODE, "-v"], text=True).strip()
    pkg = json.loads((ROOT / "out" / "onnx-js" / "node_modules" / "@huggingface" / "transformers" / "package.json").read_text())
    ort = json.loads((ROOT / "out" / "onnx-js" / "node_modules" / "onnxruntime-node" / "package.json").read_text())
    return (
        "**Environment.** Same machine as the Metal GGUF entry: MacBook Pro (Mac14,9), "
        "Apple M2 Pro, 10 CPU cores (6 performance, 4 efficiency), 16-core GPU, 16 GB "
        "unified memory, Metal 4, macOS 26.6.2 (25G83). "
        f"Node {node}, `@huggingface/transformers` {pkg['version']}, "
        f"`onnxruntime-node` {ort['version']}, execution provider `{device}`. "
        "On this machine CoreML and WebGPU each ran the same graphs at about 11 tok/s; "
        "the CPU provider ran them at about 21 tok/s, so the scored run uses CPU. "
        "Python 3.13.1 only scores; it does not run the graph."
    )


def pipeline(device: str, batch: int) -> None:
    try:
        missing = [str(p) for p in (CLINICAL, PROSE, PREDICT, PY) if not p.exists()]
        if missing:
            raise RuntimeError("missing: " + ", ".join(missing))
        if not (ROOT / "eval" / "node_modules" / "@huggingface" / "transformers").exists():
            raise RuntimeError("eval/node_modules missing; transformers.js is not installed")
        note = versions(device)
        log(note)
        smoke(device, batch)
        scores = {}
        for dtype in DTYPES:
            for split, data in SPLITS:
                key = f"{dtype} {split}"
                pred = OUT / f"pred_{dtype}_{split}.jsonl"
                set_status(phase="predict", quant=key, message=f"{dtype} on {split}, device={device}")
                code = run_predict(dtype, pred, data, 0, device, batch)
                if code != 0:
                    raise RuntimeError(f"{key} exited {code}")
                set_status(phase="score", quant=key, message=f"scoring {key}")
                scores[key] = score(key.replace(" ", "-"), pred)
                with _lock:
                    STATUS["scores"][key] = scores[key]
                publish()
                s = scores[key]
                log(f"{key} leak={s['leak_rate']:.2%} f1={s['token_f1']:.3f} "
                    f"retention={s['retention']:.2%} rows={s['rows']}")
        append_results(scores, device, batch, note)
        set_status(state="done", phase="done", quant="", message="fp16 and q4f16, both splits")
        log("DONE")
    except Exception as e:  # noqa: BLE001
        log(traceback.format_exc())
        set_status(state="failed", phase="failed", message=str(e))
        log("FAILED: " + str(e))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=1)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    publish()
    threading.Thread(target=pipeline, args=(args.device, args.batch), daemon=True).start()
    httpd = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    log(f"progress page http://127.0.0.1:{args.port}/")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        httpd.shutdown()


if __name__ == "__main__":
    main()
