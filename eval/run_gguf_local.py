#!/usr/bin/env python3
"""Eval the published GGUF quants locally and serve a live progress page.

    python eval/run_gguf_local.py

Opens http://127.0.0.1:8765/ . Runs a short Q8 smoke first, then the full
held-out split for Q8_0 and Q4_K_M, scores both, and appends RESULTS.md.
The page stays up after the run finishes.
"""
import argparse
import json
import subprocess
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "gguf"
JOB = OUT / "job.json"
PROGRESS = OUT / "progress.json"
PY = ROOT / ".venv" / "bin" / "python"
LLAMA = Path.home() / ".local" / "bin" / "llama"
DATA = ROOT / "out" / "data" / "eval" / "heldout.jsonl"
PROSE = ROOT / "out" / "data" / "eval" / "nonmedical_frozen300.jsonl"
QUANTS = (
    ("Q8_0", OUT / "anamika-Q8_0.gguf", OUT / "pred_q8_0.jsonl"),
    ("Q4_K_M", OUT / "anamika-Q4_K_M.gguf", OUT / "pred_q4_k_m.jsonl"),
)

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
<title>Anamika GGUF eval</title>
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
<h1>Anamika GGUF eval</h1>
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
    ["Leak", (100 * score.leak_rate).toFixed(2) + "%"],
    ["Rows clean", (100 * score.row_clean_rate).toFixed(1) + "%"],
    ["Leaked / spans", score.insertions_leaked + " / " + score.insertions_scored],
    ["Token F1", score.token_f1.toFixed(3)],
    ["Retention", (100 * score.retention).toFixed(1) + "%"],
    ["Length ratio", score.length_ratio.toFixed(2)],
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
  if (live.rows_per_min) bits.push(live.rows_per_min.toFixed(0) + " rows/min");
  if (live.eta_sec != null && s.state === "running") bits.push("eta " + eta(live.eta_sec));
  if (live.errors) bits.push(live.errors + " errors");
  document.getElementById("rate").textContent = bits.join("  ·  ");
  const scores = s.scores || {};
  const keys = Object.keys(scores);
  document.getElementById("cards").innerHTML = (keys.length ? keys : ["Q8_0", "Q4_K_M"])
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


def run_eval(gguf: Path, out: Path, limit: int, conc: int, data: Path = DATA) -> int:
    if PROGRESS.exists():
        PROGRESS.unlink()
    env = {
        **dict(**{k: v for k, v in __import__("os").environ.items()}),
        "DATA": str(data),
        "TOKENIZER_SRC": "bytebanyan/anamika-0.6b-onnx",
        "LLAMA_SERVER": str(LLAMA),
        "GGUF_NGL": "99",
        "PROGRESS_JSON": str(PROGRESS),
        "LLAMA_SERVER_LOG": str(out.with_suffix(".llama.log")),
        "PYTHONUNBUFFERED": "1",
    }
    cmd = [str(PY), str(ROOT / "eval" / "eval_gguf.py"),
           str(gguf), str(out), str(limit), str(conc), "raw"]
    log("$ " + " ".join(cmd))
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        log(line)
    return proc.wait()


def score_one(name: str, pred: Path) -> dict:
    leak_path = OUT / f"{name}.leak.json"
    fid_path = OUT / f"{name}.fid.json"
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
    summary = {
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
    with _lock:
        STATUS["scores"][name] = summary
    publish()
    return summary


def smoke(conc: int) -> None:
    """Eight rows. An echo or a thinking-trace failure shows up here, before 2,503."""
    gguf = QUANTS[0][1]
    pred = OUT / "smoke_q8.jsonl"
    set_status(phase="smoke", quant="Q8_0", message="8-row smoke on Q8_0")
    code = run_eval(gguf, pred, 8, min(conc, 4))
    if code != 0:
        raise RuntimeError(f"smoke eval exited {code}")
    rows = [json.loads(line) for line in pred.read_text().splitlines() if line.strip()]
    bad = []
    for row in rows:
        pred_text = row["prediction"]
        if row.get("error"):
            bad.append("error: " + row["error"][:180])
        elif not pred_text.strip():
            bad.append("empty prediction")
        elif pred_text.strip() == row["input"].strip():
            bad.append("echoed the input")
        elif "<think>" in pred_text:
            bad.append("thinking trace leaked into the answer")
    if bad:
        log("smoke sample: " + rows[0]["prediction"][:300].replace("\n", " "))
        raise RuntimeError("smoke failed: " + "; ".join(bad[:4]))
    summary = score_one("smoke", pred)
    if summary["leak_rate"] > 0.5:
        raise RuntimeError(f"smoke leak {summary['leak_rate']:.1%} — template or model is echoing PII")
    if summary["token_f1"] < 0.5:
        raise RuntimeError(f"smoke token F1 {summary['token_f1']:.3f} — rewrite is not the prose")
    # Drop the smoke card so the page shows the two real quants.
    with _lock:
        STATUS["scores"].pop("smoke", None)
    publish()
    log(f"SMOKE_OK leak={summary['leak_rate']:.2%} f1={summary['token_f1']:.3f}")


def append_results(scores: dict[str, dict], llama_version: str) -> None:
    results = ROOT / "RESULTS.md"
    marker = "### 2026-12-10 — GGUF Q8_0 and Q4_K_M, local Metal"
    existing = results.read_text() if results.exists() else ""
    if marker in existing:
        log("RESULTS.md already has this run; left it untouched")
        return
    lines = [
        "",
        marker,
        "",
        "Harness `gguf-q8-metal` / `gguf-q4-metal`. Same prompts and greedy decoding as",
        "`eval/eval_gguf.py` (raw chat template, `enable_thinking=False`, temperature 0,",
        "top_k 1, 200 new tokens). Device is Metal on an Apple M2 Pro, `-ngl 99`, not CUDA,",
        "so these numbers are a separate harness from `gguf-*-cuda`.",
        f"Runtime: `{llama_version}`. Data: `eval/heldout.jsonl`.",
        "",
        "| model | quant | leak | row_clean | leaked/spans | token_f1 | retention | length_ratio |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, _gguf, _pred in QUANTS:
        s = scores[name]
        lines.append(
            f"| anamika | {name} | {s['leak_rate']:.2%} | {s['row_clean_rate']:.1%} "
            f"| {s['insertions_leaked']}/{s['insertions_scored']} | {s['token_f1']:.4f} "
            f"| {s['retention']:.2%} | {s['length_ratio']:.4f} |"
        )
    lines.append("")
    text = "\n".join(lines)
    with results.open("a") as f:
        f.write(text)
    (OUT / "scores.md").write_text(text.strip() + "\n")
    log("appended " + marker)


def load_saved(name: str, pred: Path) -> dict:
    leak = json.loads((OUT / f"{name}.leak.json").read_text())
    fid = json.loads((OUT / f"{name}.fid.json").read_text())
    summary = {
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
    return summary


def append_prose(scores: dict[str, dict], llama_version: str) -> None:
    """The 300-row general-prose split, scored on its own.

    Pooling it with the 2,503 clinical rows would move the boilerplate cutoff, so the
    leak rate would no longer match the rest of RESULTS.md. 2,803 is the row count
    across both splits, not one denominator.
    """
    results = ROOT / "RESULTS.md"
    marker = "### 2026-12-10 — GGUF on the frozen 300 non-medical rows"
    existing = results.read_text() if results.exists() else ""
    if marker in existing:
        log("RESULTS.md already has the prose run; left it untouched")
        return
    lines = [
        "",
        marker,
        "",
        "The GGUF table above is the clinical `heldout.jsonl` only (2,503 rows). This is",
        "the other split: `eval/nonmedical_frozen300.jsonl`, 300 rows held out of the",
        "general-prose set and never trained on. Same harness, same greedy decoding,",
        f"same runtime (`{llama_version}`). Scored separately so the boilerplate cutoff",
        "stays the one used for the torch prose numbers.",
        "",
        "| model | quant | rows | leak | row_clean | leaked/spans | token_f1 | retention | length_ratio |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, _gguf, _pred in QUANTS:
        s = scores[name]
        lines.append(
            f"| anamika | {name} | {s['rows']} | {s['leak_rate']:.2%} | {s['row_clean_rate']:.1%} "
            f"| {s['insertions_leaked']}/{s['insertions_scored']} | {s['token_f1']:.4f} "
            f"| {s['retention']:.2%} | {s['length_ratio']:.4f} |"
        )
    lines.append("")
    text = "\n".join(lines)
    with results.open("a") as f:
        f.write(text)
    prose_md = OUT / "scores_prose.md"
    prose_md.write_text(text.strip() + "\n")
    log("appended " + marker)


def pipeline_prose(conc: int) -> None:
    try:
        missing = [str(p) for p in (PROSE, QUANTS[0][1], QUANTS[1][1], PY, LLAMA) if not p.exists()]
        if missing:
            raise RuntimeError("missing: " + ", ".join(missing))
        version = subprocess.check_output([str(LLAMA), "version"], text=True).strip().splitlines()[0]
        log(version)
        for name, _gguf, pred in QUANTS:
            with _lock:
                STATUS["scores"][f"{name} clinical"] = load_saved(name, pred)
        publish()
        log("clinical 2,503 already scored; running the frozen 300")
        scores = {}
        for name, gguf, pred in QUANTS:
            prose_pred = OUT / f"pred_{'q8_0' if name == 'Q8_0' else 'q4_k_m'}_prose.jsonl"
            set_status(phase="predict", quant=name,
                       message=f"non-medical frozen 300, {name} (clinical 2,503 already done)")
            code = run_eval(gguf, prose_pred, 0, conc, PROSE)
            if code != 0:
                raise RuntimeError(f"{name} prose eval exited {code}")
            set_status(phase="score", quant=name, message=f"scoring {name} on the 300")
            # score_one writes {name}.leak.json, which would clobber the clinical score.
            summary = score_prose(name, prose_pred)
            scores[name] = summary
            with _lock:
                STATUS["scores"][f"{name} prose"] = summary
            publish()
            log(f"{name} prose leak={summary['leak_rate']:.2%} "
                f"f1={summary['token_f1']:.3f} retention={summary['retention']:.2%} "
                f"rows={summary['rows']}")
        append_prose(scores, version)
        set_status(state="done", phase="done", quant="",
                   message="2,503 clinical + 300 prose, both quants")
        log("DONE")
    except Exception as e:  # noqa: BLE001
        log(traceback.format_exc())
        set_status(state="failed", phase="failed", message=str(e))
        log("FAILED: " + str(e))


def score_prose(name: str, pred: Path) -> dict:
    tag = "prose-" + name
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


def pipeline(conc: int) -> None:
    try:
        missing = [str(p) for p in (DATA, QUANTS[0][1], QUANTS[1][1], PY, LLAMA) if not p.exists()]
        if missing:
            raise RuntimeError("missing: " + ", ".join(missing))
        version = subprocess.check_output([str(LLAMA), "version"], text=True).strip().splitlines()[0]
        log(version)
        smoke(conc)
        scores = {}
        for name, gguf, pred in QUANTS:
            set_status(phase="predict", quant=name, message=f"full held-out split, {name}")
            code = run_eval(gguf, pred, 0, conc)
            if code != 0:
                raise RuntimeError(f"{name} eval exited {code}")
            set_status(phase="score", quant=name, message=f"scoring {name}")
            scores[name] = score_one(name, pred)
            log(f"{name} leak={scores[name]['leak_rate']:.2%} "
                f"f1={scores[name]['token_f1']:.3f} "
                f"retention={scores[name]['retention']:.2%}")
        append_results(scores, version)
        set_status(state="done", phase="done", quant="", message="both quants scored")
        log("DONE")
    except Exception as e:  # noqa: BLE001 - the page has to show the failure
        log(traceback.format_exc())
        set_status(state="failed", phase="failed", message=str(e))
        log("FAILED: " + str(e))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--split", choices=("both", "clinical", "prose"), default="both",
                    help="prose is the frozen 300; clinical is the 2,503 already run")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    publish()
    target = pipeline_prose if args.split == "prose" else pipeline
    threading.Thread(target=target, args=(args.concurrency,), daemon=True).start()
    httpd = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    log(f"progress page http://127.0.0.1:{args.port}/")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        httpd.shutdown()


if __name__ == "__main__":
    main()
