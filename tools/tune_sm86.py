#!/usr/bin/env python3
"""tune_sm86.py - an autonomous opt-in-flag sweep for Strata on sm_86 (RTX 3000) hosts.

The engine ships its Ampere tuning as STRATA_* environment switches.  Some are
already on by default on sm_86 (nv_defaults.cpp turns a set of them on at
start-up), some are genuinely opt-in, and which of them pay off on a given card
is a measurement only that card can give.  This script runs that measurement:

  1. a baseline pass with no switches added (the engine's own defaults apply,
     exactly as in production), capturing the reference answer at temperature 0;
  2. one fresh server per candidate configuration - the switches are read once
     at engine start, so a running server cannot be re-flagged;
  3. a configuration is kept only when its answer comes back character-identical
     to the reference (and with the same completion count).  Anything else is
     reported UNSAFE / MISMATCH and excluded from the recommendation.

The output is a table of median decode rates against the baseline and, when a
safe configuration wins, the exact environment prefix and serve line that make
it the production default.  The script starts and stops only the servers it
started itself, stays inside the standard library, and records everything it
measured to JSON for the report.

Usage, launch mode (the script owns the server lifecycle):

    tools/tune_sm86.py --exe terminal/strata.py --profile run.json [--model LABEL]

Usage, attach mode (a server you started yourself; the switches cannot be
applied to it after start, so this measures the baseline alone):

    tools/tune_sm86.py --url http://127.0.0.1:8080 [--model LABEL]

Run it from a shell where no other STRATA_* variables are set unless you want
them in the baseline: the engine lets the user's environment win over its own
defaults, so an inherited switch silently becomes part of the reference.
"""

import argparse
import json
import os
import shlex
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request

# ---------------------------------------------------------------------------
# The sweep.  Each entry is (name, environment delta, one-line note).  The
# baseline is implicit: no delta at all.  Notes cite the engine evidence; see
# plan/plan7.md section C for the audit behind this list.
# ---------------------------------------------------------------------------
CONFIGS = [
    ("attn_daily1", {"STRATA_ATTN_DAILY": "1"},
     "pre75 attention family, explicit (already the sm_86 default via nv_defaults)"),
    ("attn_daily0", {"STRATA_ATTN_DAILY": "0"},
     "A/B: upstream attn_chunk_kernel instead of the pre75 family"),
    ("attn_pipe1", {"STRATA_ATTN_DAILY": "1", "STRATA_ATTN_PRE75_PIPE": "1"},
     "full 0-ULP pipeline: FP8 specialization + smem conflict fix + register lookahead + dead-write skip"),
    ("attn_pipe2", {"STRATA_ATTN_DAILY": "1", "STRATA_ATTN_PRE75_PIPE": "2"},
     "stage-1 ablation: FP8 specialization + smem conflict fix only"),
    ("attn_pipe3", {"STRATA_ATTN_DAILY": "1", "STRATA_ATTN_PRE75_PIPE": "3"},
     "stage 1+2 with lookahead, dead writes kept"),
    ("attn_pf1", {"STRATA_ATTN_PF": "1"},
     "STRATA_ATTN_PF prefetch kernels (q4_lite build + sm_86 required; default-on via nv_defaults)"),
    ("attn_pf0", {"STRATA_ATTN_PF": "0"},
     "the same kernels explicitly off - what they cost when they are on"),
    ("attn_lanecell", {"STRATA_ATTN_LANECELL": "1"},
     "score phase one cell per thread, no shuffle reductions"),
    ("attn_merge_v2", {"STRATA_ATTN_MERGE_V2": "1"},
     "v2 merge, bitwise-same output; follows DAILY on sm_86, so expect no change"),
    ("qsa_batch_opt", {"STRATA_BATCH_QSA_STREAM_OPT": "1"},
     "batched multi-slot pre75 attention"),
    ("qsa_batch64", {"STRATA_QSA_ATTN_BATCH64": "1"},
     "batch64 slot attention"),
    ("qsa_slots", {"STRATA_ATTN_DAILY": "1", "STRATA_ATTN_PRE75_SLOTS": "1"},
     "explicit slots unlock for the pre75 family"),
    ("l2_pf", {"STRATA_L2_PF": "1"},
     "L2-prefetch the next layer's dense weights while the graph waits for the CPU pool; hints write nothing"),
    ("spec_adapt_sm86", {"STRATA_SPEC_ADAPT_SM86": "1"},
     "sm_86 speculation adaptation (+ADAPT_EVERY=2, +ADAPT_WARM=200); the earlier claim did not reproduce in owner round 9"),
    ("q6k_cpasync", {"STRATA_Q6K_CPASYNC": "1"},
     "cp.async pipeline in the dense Q6_K kernel"),
    ("grouped_pair4", {"STRATA_GROUPED_PAIR_MIN_HITS": "4"},
     "previous per-hit grouped kernels below 4 hits of capacity (A/B at low hit counts)"),
    ("old_grouped", {"STRATA_OLD_GROUPED": "1"},
     "the previous grouped kernels everywhere (canary A/B)"),
    ("row_pf0", {"STRATA_ROW_PF": "0"},
     "CPU row prefetch off (the default distance now comes from the machine profile)"),
    ("row_pf16k", {"STRATA_ROW_PF": "16384"},
     "CPU row prefetch at 16 KiB instead of the profile default"),
    ("sm86_perf0", {"STRATA_SM86_PERF": "0"},
     "canary: every Ampere speed default off at once"),
    # The plan8 optimization waves' knobs (2026-12): each is a new switch or a new
    # default-off behaviour; the sweep tells the owner which of them his model and
    # his card actually like.
    ("ink_vision_keep", {"STRATA_INK_VISION_KEEP": "1"},
     "vision weights stay resident instead of being released after the turn (A/B against the release default; no-op without images)"),
    ("nvfp4_repack_off", {"STRATA_NVFP4_REPACK": "0"},
     "original NVFP4 kernels without the load-time repack (A/B against the repack default; no-op for non-NVFP4 experts)"),
    ("mtp_experts_host", {"STRATA_MTP_EXPERTS_HOST": "1"},
     "the MTP drafter's 512 experts in zero-copy pinned host RAM instead of VRAM (needs --mtp; A/B for VRAM headroom)"),
    ("basinkv", {"STRATA_BASINKV": "1"},
     "BasinKV: the resident KV window capped by a VRAM budget (128 MiB default; matters for streamed long-context sessions)"),
    ("sealkv2", {"STRATA_SEALKV": "1"},
     "SealKV seal2 rows selected (2.56 bits/value format; the attention dispatch is the follow-up, so today this confirms the no-op)"),
    ("sealkv3", {"STRATA_SEALKV": "2"},
     "SealKV seal3 rows selected (3.56 bits/value; same status as sealkv2)"),
]

DEFAULT_PROMPT = "Count from 1 to 80, one number per line, and nothing else."


def eprint(*a):
    print(*a, file=sys.stderr, flush=True)


def http_json(url, payload=None, headers=None, timeout=30.0):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers or {},
                                 method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def port_free(host, port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def serve_command(exe, profile, host, port):
    cmd = [sys.executable, os.path.abspath(exe)] if exe.endswith(".py") else [os.path.abspath(exe)]
    return cmd + ["serve", "--profile", os.path.abspath(profile), "--host", host,
                  "--port", str(port), "--quiet"]


def measure_once(base, prompt, max_tokens, api_key, timeout):
    """One streamed temperature-0 completion.  Returns the metrics dict."""
    payload = {"messages": [{"role": "user", "content": prompt}],
               "stream": True, "max_tokens": max_tokens, "temperature": 0}
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream",
               "User-Agent": "tune_sm86/1.0"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    req = urllib.request.Request(base + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(), headers=headers, method="POST")
    t0 = time.monotonic_ns()
    parts, first_ns, last_ns, chunks, completion_tokens = [], None, None, 0, None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[len("data:"):].strip()
            if data == "[DONE]":
                break
            try:
                ev = json.loads(data)
            except ValueError:
                continue
            if isinstance(ev.get("error"), dict) or "error" in ev:
                return {"error": str(ev.get("error"))[:200]}
            choices = ev.get("choices")
            if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                piece = (choices[0].get("delta") or {}).get("content")
                if piece:
                    now = time.monotonic_ns()
                    if first_ns is None:
                        first_ns = now
                    last_ns = now
                    chunks += 1
                    parts.append(piece)
            usage = ev.get("usage")
            if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
                completion_tokens = usage["completion_tokens"]
    t1 = time.monotonic_ns()
    text = "".join(parts)
    tokens = completion_tokens if completion_tokens is not None else chunks
    decode = e2e = None
    if tokens is not None and tokens > 1:
        if first_ns is not None and last_ns is not None and last_ns > first_ns:
            decode = (tokens - 1) / ((last_ns - first_ns) / 1e9)
        if t1 > t0:
            e2e = tokens / ((t1 - t0) / 1e9)
    return {"text": text, "tokens": tokens, "chunks": chunks,
            "decode_tok_s": decode, "e2e_tok_s": e2e, "wall_s": (t1 - t0) / 1e9}


class ServerDied(RuntimeError):
    pass


def start_server(exe, profile, host, port, delta, log_path):
    cmd = serve_command(exe, profile, host, port)
    env = dict(os.environ)
    env.update(delta)
    log = open(log_path, "ab")
    proc = subprocess.Popen(cmd, cwd=os.path.dirname(os.path.abspath(exe)) or None,
                            stdout=log, stderr=subprocess.STDOUT, env=env,
                            start_new_session=True)
    return proc, log


def wait_health(base, timeout_s, proc, log_path):
    deadline = time.monotonic() + timeout_s
    announced = 0.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise ServerDied(tail(log_path))
        try:
            h = http_json(base + "/health", timeout=5)
            if h.get("service") == "strata" and h.get("loaded"):
                return
        except Exception:
            pass
        if time.monotonic() - announced > 60:
            announced = time.monotonic()
            eprint(f"    waiting for the model to load ... ({int(timeout_s - (deadline - time.monotonic()))} s elapsed)")
        time.sleep(2)
    raise ServerDied("health check timed out")


def tail(path, n=4000):
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - n))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def engine_defaults_line(log_path):
    for line in tail(log_path, 200000).splitlines():
        if "speed switches on by default" in line:
            return line.strip()
    return None


def stop_server(proc, log):
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
    finally:
        log.close()


def run_config(args, url, name, delta, log_path):
    """Measure one configuration, `name`, under environment `delta`.

    Launch mode starts its own server per configuration and stops it after;
    attach mode measures the given URL once and reports that no sweep is
    possible there.  Returns the result dict.
    """
    result = {"name": name, "env": delta, "verdict": None, "error": None,
              "reps": [], "decode_tok_s": None, "text": None, "tokens": None}
    if args.url:
        if name != "baseline":
            result["error"] = "attach mode: switches cannot be applied to a running server"
            result["verdict"] = "SKIPPED"
            return result
        # The baseline of a server we did not start: measure it, stop nothing.
        try:
            texts = []
            for _ in range(args.reps):
                m = measure_once(url, args.prompt, args.max_tokens, args.api_key, args.req_timeout)
                if m.get("error"):
                    raise RuntimeError(f"request error: {m['error']}")
                result["reps"].append({k: m[k] for k in ("tokens", "decode_tok_s", "e2e_tok_s", "wall_s")})
                texts.append(m["text"])
                result["text"], result["tokens"] = m["text"], m["tokens"]
            if len(set(texts)) > 1:
                result["nondeterministic"] = True
            decs = [r["decode_tok_s"] for r in result["reps"] if r["decode_tok_s"]]
            result["decode_tok_s"] = statistics.median(decs) if decs else None
            result["verdict"] = "ok"
        except Exception as e:
            result["verdict"] = "ERROR"
            result["error"] = str(e)[:400]
        return result
    proc = log = None
    try:
        proc, log = start_server(args.exe, args.profile, args.host, args.port, delta, log_path)
        result["engine_defaults"] = None  # filled after health
        wait_health(url, args.load_timeout, proc, log_path)
        result["engine_defaults"] = engine_defaults_line(log_path)
        texts = []
        for i in range(args.reps):
            m = measure_once(url, args.prompt, args.max_tokens, args.api_key, args.req_timeout)
            if m.get("error"):
                raise RuntimeError(f"request error: {m['error']}")
            result["reps"].append({k: m[k] for k in ("tokens", "decode_tok_s", "e2e_tok_s", "wall_s")})
            texts.append(m["text"])
            result["text"], result["tokens"] = m["text"], m["tokens"]
        if len(set(texts)) > 1:
            result["nondeterministic"] = True
        decs = [r["decode_tok_s"] for r in result["reps"] if r["decode_tok_s"]]
        result["decode_tok_s"] = statistics.median(decs) if decs else None
        result["verdict"] = "ok"
    except ServerDied as e:
        result["verdict"] = "ERROR"
        result["error"] = f"server died: {e}"
    except Exception as e:  # a failed configuration must not kill the sweep
        result["verdict"] = "ERROR"
        result["error"] = str(e)[:400]
    finally:
        if proc is not None:
            stop_server(proc, log)
    return result


def base_url(args):
    return args.url or f"http://{args.host}:{args.port}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="See plan/plan7.md section C for what each switch does and where the evidence is.")
    ap.add_argument("--exe", help="path to the strata launcher (strata.py or the strata command)")
    ap.add_argument("--profile", help="serving CONFIG.json the profile names (serve is profile-driven)")
    ap.add_argument("--url", help="measure an already-running server instead (baseline only)")
    ap.add_argument("--model", help="model path or id, recorded in the report (the profile carries the real one)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8390)
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--reps", type=int, default=2, help="requests per configuration; the median decode rate is reported")
    ap.add_argument("--load-timeout", type=float, default=1200.0, help="seconds to wait for /health loaded")
    ap.add_argument("--req-timeout", type=float, default=900.0)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--baseline-out", default="tune_sm86_baseline.json")
    ap.add_argument("--results-out", default="tune_sm86_results.json")
    ap.add_argument("--only", help="comma-separated configuration names to sweep (baseline always runs)")
    ap.add_argument("--skip", help="comma-separated configuration names to leave out")
    ap.add_argument("--min-gain", type=float, default=1.0, help="percent decode gain a safe config must beat to be recommended")
    ap.add_argument("--list", action="store_true", help="print the sweep table and exit")
    args = ap.parse_args()

    if args.list:
        print(f"{'configuration':<18} {'switches':<52} note")
        for name, delta, note in CONFIGS:
            sw = " ".join(f"{k}={v}" for k, v in delta.items()) or "(none - baseline)"
            print(f"{name:<18} {sw:<52} {note}")
        print(f"\n{len(CONFIGS)} configurations + baseline; every configuration restarts the server, "
              f"so a large model makes this a long run.  Narrow it with --only/--skip.")
        return 0

    if not args.url and (not args.exe or not args.profile):
        ap.error("launch mode needs --exe and --profile (or pass --url to measure a running server)")
    if args.url and args.exe:
        eprint("note: --exe/--profile given together with --url; --url wins and the sweep is skipped "
               "(switches are read at server start, a running server cannot be re-flagged)")

    only = {s.strip() for s in args.only.split(",")} if args.only else None
    skip = {s.strip() for s in args.skip.split(",")} if args.skip else None
    configs = [(n, d, note) for (n, d, note) in CONFIGS
               if (only is None or n in only) and (skip is None or n not in skip)]
    if only:
        unknown = only - {n for n, _, _ in CONFIGS}
        if unknown:
            eprint(f"unknown configuration names: {', '.join(sorted(unknown))}")
            return 2
    if args.url:
        eprint("attach mode: measuring the baseline only - the sweep needs servers this script owns")
        configs = []

    if not args.url and not port_free(args.host, args.port):
        eprint(f"port {args.port} is taken on {args.host}; pass another --port")
        return 2

    meta = {"when": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "exe": args.exe, "profile": args.profile,
            "model": args.model, "url": args.url, "host": args.host, "port": args.port,
            "prompt": args.prompt, "max_tokens": args.max_tokens, "reps": args.reps,
            "engine": None}
    log_path = os.path.splitext(args.results_out)[0] + ".server.log"
    with open(log_path, "w") as f:
        f.write(f"# server log of the sweep started {meta['when']}\n")

    eprint(f"baseline: {base_url(args)}  (prompt {args.max_tokens} max-tokens, {args.reps} reps)")
    base = run_config(args, base_url(args), "baseline", {}, log_path)
    if base["verdict"] != "ok":
        eprint(f"baseline failed: {base['error']}")
        return 1
    if base.get("nondeterministic"):
        eprint("WARNING: the engine answered differently across identical requests at temperature 0; "
               "comparisons below are unreliable")
    bdec = base["decode_tok_s"]
    meta["engine"] = base.get("engine_defaults")

    with open(args.baseline_out, "w") as f:
        json.dump({"meta": meta, "baseline": {k: base[k] for k in ("text", "tokens", "decode_tok_s", "reps")}},
                  f, indent=1, ensure_ascii=False)
    eprint(f"baseline decode {bdec if bdec else 'n/a'} tok/s, {base['tokens']} tokens; "
           f"reference saved to {args.baseline_out}")

    results = []
    for name, delta, note in configs:
        eprint(f"[{name}] {note}")
        r = run_config(args, base_url(args), name, delta, log_path)
        if r["verdict"] == "ok" and r["decode_tok_s"] is not None and bdec:
            r["delta_pct"] = (r["decode_tok_s"] - bdec) / bdec * 100.0
            same = r["text"] == base["text"] and r["tokens"] == base["tokens"]
            r["verdict"] = "ok" if same else "UNSAFE / MISMATCH"
            if r.get("nondeterministic"):
                r["verdict"] += " (nondeterministic)"
        results.append(r)
        if r["verdict"] == "ok" and r.get("decode_tok_s") and bdec:
            eprint(f"    decode {r['decode_tok_s']:.2f} tok/s  ({r['delta_pct']:+.1f}%)  answer identical")
        elif r["verdict"] == "ok":
            eprint("    measured, but no comparable decode rate (baseline or this config produced none)")
        else:
            eprint(f"    {r['verdict']}: {r.get('error') or 'answer differs from the reference'}")

    # ---- the table -------------------------------------------------------
    print()
    print(f"{'configuration':<18} {'decode tok/s':>12} {'delta':>8}  verdict")
    print(f"{'baseline':<18} {(f'{bdec:.2f}' if bdec else '—'):>12} {'—':>8}  reference")
    safe_best = None
    for r in results:
        dec = f"{r['decode_tok_s']:.2f}" if r["decode_tok_s"] else "—"
        dlt = f"{r['delta_pct']:+.1f}%" if "delta_pct" in r else "—"
        print(f"{r['name']:<18} {dec:>12} {dlt:>8}  {r['verdict']}")
        if r["verdict"] == "ok" and "delta_pct" in r and r["delta_pct"] >= args.min_gain:
            if safe_best is None or r["delta_pct"] > safe_best["delta_pct"]:
                safe_best = r
    print()
    if safe_best is None:
        print(f"No safe configuration beat the baseline by {args.min_gain:g}% - the defaults are already "
              f"the best line for this card.  Anything marked UNSAFE / MISMATCH changed the answer and must "
              f"not be enabled.")
    else:
        env_prefix = " ".join(f"{k}={v}" for k, v in sorted(safe_best["env"].items()))
        cmd_parts = ([sys.executable, os.path.abspath(args.exe)] if args.exe.endswith(".py") else [os.path.abspath(args.exe)]) \
            + ["serve", "--profile", os.path.abspath(args.profile), "--host", args.host, "--port", str(args.port)]
        launch = shlex.join(cmd_parts) if args.exe else "(attach mode)"
        print(f"Recommended for this card: {env_prefix}")
        print(f"  {launch}")
        print(f"  (+{safe_best['delta_pct']:.1f}% decode over the baseline; answer verified character-identical "
              f"in this sweep - re-run the parity tests before shipping it as a default)")

    with open(args.results_out, "w") as f:
        json.dump({"meta": meta, "baseline": base, "configs": results}, f, indent=1, ensure_ascii=False)
    print(f"\nresults: {args.results_out}   server log: {log_path}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        eprint("\ninterrupted")
        sys.exit(130)