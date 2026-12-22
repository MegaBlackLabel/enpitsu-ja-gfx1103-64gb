#!/usr/bin/env python3
"""Benchmark Enpitsu-JA Q4_K_M with the gfx1103 HIP build + MTP.

Environment overrides:
  WORK_DIR       build directory (default: <repo>/.build-gfx1103)
  MODELS_DIR     directory with the two Enpitsu Q4_K_M shards
  LLAMA_SERVER   path to llama-server (default: <WORK_DIR>/build/bin/llama-server)
  CASES          comma-separated cases (default: q4-0,q4-3,q4-3-rank)
                 format: <q4|iq>-<draft_n>[-rank]
  BENCH_OUT      output directory for result.md / measurements.jsonl
  MIN_GTT_GIB    required GTT size (default: 40)
"""
import ast
import http.client
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("WORK_DIR", ROOT / ".build-gfx1103"))
MODELS = Path(os.environ.get("MODELS_DIR", Path.home() / "models" / "qwen4-enpitsu-ja"))
BIN = Path(os.environ.get("LLAMA_SERVER", WORK / "build" / "bin" / "llama-server"))
SHORTLIST = ROOT / "config" / "shortlist-ja-code.txt"
OUT = Path(os.environ.get("BENCH_OUT", ROOT / "benchmarks" / time.strftime("run-%Y%m%d-%H%M%S")))
CASES = [c.strip() for c in os.environ.get("CASES", "q4-0,q4-3,q4-3-rank").split(",") if c.strip()]
MIN_GTT_GIB = float(os.environ.get("MIN_GTT_GIB", "40"))

Q4_NAME = "Qwen4-35B-A3B-Enpitsu-JA-v2.1-Q4_K_M-00001-of-00002.gguf"
PATHS = {
    "q4": MODELS / Q4_NAME,
    "iq": MODELS / "enpitsu-iq4xs.gguf",
}

CHECKS = [
    ([], []),
    ([(4, 5)], [(4, 5)]),
    ([(5, 8), (1, 3), (4, 6)], [(1, 3), (4, 8)]),
    ([(2, 2), (-4, 2), (2, 3)], [(-4, 3)]),
    ([(3, 9), (4, 5), (3, 9)], [(3, 9)]),
    ([(9, 10), (4, 5), (3, 4), (5, 9)], [(3, 10)]),
]
CODE_PROMPT = (
    "Pythonで merge_intervals(intervals: list[tuple[int,int]]) -> list[tuple[int,int]] を実装してください。"
    "重複する閉区間（端点が同じ場合を含む）を結合し、開始値順のタプルのリストを返す。"
    "入力を変更せず、空入力は空リスト。標準の組み込みだけを使い、短い日本語docstring付きで、関数のコードだけ出力。"
)
JA_PROMPT = (
    "会議を12月25日14時から12月26日15時に変更します。変更後の日時だけを入れた丁寧な日本語の連絡文を1文で書いてください。"
    "数字は半角、日時は12月26日15時の形式。"
)
RECORDS = "\n".join(
    f"記録{i:04d} 担当:開発室 チケット:{(i * 7121 + 8021) % 10000:04d}"
    for i in range(160)
)
LONG_PROMPT = RECORDS + "\n記録0093のチケット番号を半角4桁だけで答えてください。"
LONG_NEEDLE = f"{(93 * 7121 + 8021) % 10000:04d}"


def gtt_gib():
    best = 0.0
    for p in Path("/sys/class/drm").glob("card*/device/mem_info_gtt_total"):
        try:
            best = max(best, int(p.read_text().strip()) / 1024**3)
        except Exception:
            pass
    return best


def make_env():
    sdk = Path(os.environ.get("SDK", WORK / "sdk"))
    rocm = Path(os.environ.get("ROCM", sdk / "opt" / "rocm"))
    env = os.environ.copy()
    env.update(
        ROCM_PATH=str(rocm),
        HIP_PATH=str(rocm),
        LD_LIBRARY_PATH=f"{rocm}/lib:{rocm}/lib/llvm/lib:{sdk}/usr/lib",
        ROCBLAS_TENSILE_LIBPATH=str(rocm / "lib" / "rocblas" / "library"),
        HSA_USE_SVM="0",
        GPU_PINNED_MIN_XFER_SIZE="4194304",
    )
    return env


def verify_code(text):
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.S | re.I)
    src = m[1] if m else text.strip()
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return "syntax"
    if (
        len(tree.body) != 1
        or not isinstance(tree.body[0], ast.FunctionDef)
        or tree.body[0].name != "merge_intervals"
    ):
        return "format"
    doc = ast.get_docstring(tree.body[0]) or ""
    prefix = Path(sys.base_prefix)
    cmd = [
        "bwrap", "--unshare-all", "--die-with-parent", "--new-session",
        "--clearenv", "--ro-bind", str(prefix), "/py",
        "--ro-bind", "/usr/lib", "/usr/lib",
        "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib", "/lib64",
        "--dev", "/dev", "--tmpfs", "/tmp", "--chdir", "/tmp", "--",
        "/py/bin/python3.13", "-I", "-S", "-B", "-",
    ]
    test = (
        "\nfor x, expected in "
        + repr(CHECKS)
        + ":\n original=x.copy()\n assert merge_intervals(x)==expected and x==original\nprint('passed')\n"
    )
    result = subprocess.run(cmd, input=src + test, text=True, capture_output=True, timeout=4)
    if result.stderr.startswith("bwrap:"):
        raise RuntimeError(result.stderr)
    if result.returncode or result.stdout.strip() != "passed":
        return "wrong"
    return "6/6" if re.search("[ぁ-んァ-ン一-龯]", doc) else "6/6:no-ja-doc"


def run(case):
    model, depth_s, *extras = case.split("-")
    depth = int(depth_s)
    if model not in PATHS:
        raise RuntimeError(f"unknown model prefix: {case}")
    if not PATHS[model].exists():
        raise RuntimeError(f"model file not found: {PATHS[model]}")

    OUT.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="enpitsu-bench-", dir="/tmp"))
    sock = str(tmp / (case + ".sock"))
    log = OUT / (case + ".log")
    args = [
        str(BIN), "-m", str(PATHS[model]), "--host", sock, "--alias", "enpitsu",
        "--no-webui", "--no-mmproj", "--jinja", "--no-cache-prompt", "--cache-ram", "0",
        "-np", "1", "-c", "8192", "-ngl", "999", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
        "-b", "2048", "-ub", "1024", "--kv-unified", "-t", "8",
        "--checkpoint-pinned-mib", "0", "--no-cache-idle-slots", "--fit", "off",
    ]
    if depth:
        args += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(depth), "--spec-draft-n-ubatch", "1024"]
    if "rank" in extras:
        args += ["--spec-draft-shortlist", str(SHORTLIST), "--spec-draft-shortlist-n", "32768"]

    ready = threading.Event()
    p = subprocess.Popen(
        args, env=make_env(), stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
    )

    def read_log():
        with log.open("w") as out:
            print(json.dumps(args), file=out)
            for line in p.stdout:
                out.write(line)
                if "model loaded" in line:
                    ready.set()
            ready.set()

    th = threading.Thread(target=read_log, daemon=True)
    th.start()
    rows = []
    try:
        if not ready.wait(180) or p.poll() is not None:
            raise RuntimeError("startup failed (see " + str(log) + ")")

        def post(path, body):
            conn = http.client.HTTPConnection("localhost", timeout=180)
            conn.sock = socket.socket(socket.AF_UNIX)
            conn.sock.settimeout(180)
            conn.sock.connect(sock)
            conn.request("POST", path, json.dumps(body, ensure_ascii=False).encode(), {"Content-Type": "application/json"})
            res = conn.getresponse()
            data = json.loads(res.read())
            conn.close()
            if res.status != 200:
                raise RuntimeError(str(data)[:600])
            return data

        tasks = [("ja", JA_PROMPT, 80), ("code", CODE_PROMPT, 384), ("long", LONG_PROMPT, 16)]
        for task, prompt, n in tasks:
            t0 = time.monotonic()
            data = post("/v1/chat/completions", {
                "model": "enpitsu",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0, "seed": 42,
                "chat_template_kwargs": {"reasoning_effort": "off", "enable_thinking": False},
                "max_tokens": n, "stream": False, "cache_prompt": False,
            })
            wall = time.monotonic() - t0
            text = data["choices"][0]["message"]["content"] or ""
            ti = data["timings"]
            if task == "code":
                result = verify_code(text)
            elif task == "ja":
                result = "ok" if (
                    "12月26日15時" in text and "25日" not in text and "14時" not in text
                    and re.search("[ぁ-ん]", text) and not re.search("[A-Za-z]", text)
                ) else "wrong"
            else:
                result = "ok" if text.strip() == LONG_NEEDLE else "wrong"
            row = {
                "case": case, "task": task, "result": result,
                "wall_s": round(wall, 3), "timings": ti, "response": text,
            }
            rows.append(row)
            with (OUT / "measurements.jsonl").open("a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(
                f"{case} {task} {result} wall={wall:.2f} "
                f"pp={ti.get('prompt_per_second', 0):.1f} "
                f"tg={ti.get('predicted_per_second', 0):.2f} "
                f"draft={ti.get('draft_n_accepted', 0)}/{ti.get('draft_n', 0)}",
                flush=True,
            )
    except Exception as e:
        rows.append({"case": case, "task": "error", "result": str(e)})
        print(f"{case} ERROR {e}", flush=True)
    finally:
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(15)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        th.join(timeout=5)
        try:
            os.unlink(sock)
        except FileNotFoundError:
            pass
        shutil.rmtree(tmp, ignore_errors=True)
    return rows


def main():
    if not shutil.which("bwrap"):
        print("bwrap is required for the sandboxed code test", file=sys.stderr)
        return 1
    if not BIN.exists():
        print(f"llama-server not found: {BIN}", file=sys.stderr)
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    gtt = gtt_gib()
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    summary = OUT / "result.md"
    with summary.open("w") as f:
        f.write(f"# Enpitsu-JA benchmark ({stamp})\n\n")
        f.write(f"- GTT total: {gtt:.2f} GiB\n")
        f.write(f"- llama-server: `{BIN}`\n")
    print(f"GTT total: {gtt:.2f} GiB; output: {OUT}", flush=True)
    if gtt < MIN_GTT_GIB:
        msg = f"GTT is {gtt:.2f} GiB, below MIN_GTT_GIB={MIN_GTT_GIB}; apply the GTT fix and reboot first"
        with summary.open("a") as f:
            f.write(f"- エラー: {msg}\n")
        print(msg, file=sys.stderr)
        return 1

    all_rows = []
    for case in CASES:
        all_rows += run(case)

    with summary.open("a") as f:
        f.write("\n| case | task | result | wall s | pp tok/s | tg tok/s | draft |\n|---|---|---|---:|---:|---:|---|\n")
        for r in all_rows:
            if r.get("task") == "error":
                f.write(f"| {r['case']} | error | {r['result']} | | | | |\n")
                continue
            t = r["timings"]
            f.write(
                f"| {r['case']} | {r['task']} | {r['result']} | {r['wall_s']} | "
                f"{t.get('prompt_per_second', 0):.1f} | {t.get('predicted_per_second', 0):.2f} | "
                f"{t.get('draft_n_accepted', 0)}/{t.get('draft_n', 0)} |\n"
            )
    print(f"done: {summary}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
