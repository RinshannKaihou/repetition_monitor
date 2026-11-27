#!/usr/bin/env python3
"""Lightweight zero-dependency smoke test for a running `vllm serve` with repetition-monitor.

Usage:
  1. Check plugin entry-point registration in the current Python environment:
       python scripts/smoke_vllm.py --check-plugin
  2. Probe a running vLLM OpenAI server started with REP_MONITOR_MODE=intercept:
       python scripts/smoke_vllm.py --url http://127.0.0.1:8000 --model <served-model-name>
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
import urllib.request


def check_plugin() -> int:
    eps = importlib.metadata.entry_points(group="vllm.general_plugins")
    found = [ep for ep in eps if ep.name == "repetition_monitor"]
    if not found:
        print("FAIL: entry point 'repetition_monitor' not found in group 'vllm.general_plugins'. Run `pip install -e .`.", file=sys.stderr)
        return 1
    ep = found[0]
    fn = ep.load()
    print(f"OK: found vllm.general_plugins entry point {ep.name}={ep.value} (callable={callable(fn)})")
    return 0


def _post_chat(url: str, model: str, prompt: str, max_tokens: int) -> dict:
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def probe_server(url: str, model: str, stop_prefix: str) -> int:
    # 1) Normal request must finish cleanly without repetition stop_reason
    normal = _post_chat(url, model, "Reply with the single word: OK", max_tokens=32)
    ch0 = normal["choices"][0]
    sr0 = ch0.get("stop_reason")
    print(f"[normal] finish_reason={ch0.get('finish_reason')!r} stop_reason={sr0!r}")
    if isinstance(sr0, str) and sr0.startswith(stop_prefix):
        print("FAIL: normal request unexpectedly intercepted!", file=sys.stderr)
        return 1

    # 2) Deliberate verbatim loop must be intercepted early in REP_MONITOR_MODE=intercept
    loop_prompt = (
        "Repeat the following sentence verbatim 100 times with no extra commentary or numbering:\n"
        "The quick brown fox jumps over the lazy dog while humming a steady rhythmic melody across the quiet valley."
    )
    looped = _post_chat(url, model, loop_prompt, max_tokens=2048)
    ch1 = looped["choices"][0]
    fr1 = ch1.get("finish_reason")
    sr1 = ch1.get("stop_reason")
    ctok = (looped.get("usage") or {}).get("completion_tokens")
    print(f"[loop]   finish_reason={fr1!r} stop_reason={sr1!r} completion_tokens={ctok}")
    if fr1 != "stop" or not (isinstance(sr1, str) and sr1.startswith(stop_prefix)):
        print(
            f"FAIL: expected finish_reason='stop' and stop_reason starting with {stop_prefix!r}; "
            "verify server was started with REP_MONITOR_MODE=intercept.",
            file=sys.stderr,
        )
        return 1

    print("OK: plug-and-play vLLM interception smoke check passed.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-plugin", action="store_true", help="Verify vllm.general_plugins entry-point discovery")
    ap.add_argument("--url", help="Base URL of running vLLM OpenAI server (e.g. http://127.0.0.1:8000)")
    ap.add_argument("--model", help="Served model name for /v1/chat/completions")
    ap.add_argument("--stop-prefix", default="repetition_monitor: ", help="Expected REP_MONITOR_STOP_PREFIX")
    args = ap.parse_args()

    rc = 0
    if args.check_plugin:
        rc |= check_plugin()
    if args.url:
        if not args.model:
            ap.error("--model is required when --url is set")
        rc |= probe_server(args.url, args.model, args.stop_prefix)
    if not args.check_plugin and not args.url:
        ap.print_help()
        return 2
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
