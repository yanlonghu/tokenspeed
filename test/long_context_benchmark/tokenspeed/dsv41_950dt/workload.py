# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Stream fixed-token completions and report phase-specific latency and throughput."""

import argparse
import json
import random
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor


def request(url, prompt, output):
    body = dict(
        model="dsv41-950dt",
        prompt=prompt,
        max_tokens=output,
        temperature=0,
        ignore_eos=True,
        stream=True,
        stream_options={"include_usage": True},
    )
    req = urllib.request.Request(
        url + "/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    first = last = usage = None
    done = False
    with urllib.request.urlopen(req, timeout=3600) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(event["error"])
            if event.get("usage"):
                usage = event["usage"]
            if any(choice.get("text") for choice in event.get("choices", [])):
                last = time.perf_counter()
                if first is None:
                    first = last
    if (
        not done
        or first is None
        or usage is None
        or usage["prompt_tokens"] != len(prompt)
        or usage["completion_tokens"] != output
    ):
        raise RuntimeError(
            f"Incomplete completion stream (requested {output} tokens, usage={usage})"
        )
    return usage["prompt_tokens"], first - start, last - first


def run(url, mode, length, output, concurrency, seed):
    # Prepare token IDs before the timed interval; each request has a distinct prefix.
    rng = random.Random(seed)
    vocabulary = list(range(256, 32000))
    prompts = [rng.choices(vocabulary, k=length) for _ in range(concurrency)]
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        start = time.perf_counter()
        results = list(pool.map(lambda prompt: request(url, prompt, output), prompts))
        elapsed = time.perf_counter() - start
    tokens, ttft, decode_time = zip(*results)
    print(
        json.dumps(
            dict(
                mode=mode,
                prompt_length=length,
                output_length=output,
                concurrency=concurrency,
                measured_prompt_tokens=sum(tokens),
                elapsed_s=elapsed,
                input_tokens_per_s=sum(tokens) / elapsed,
                output_tokens_per_s=output * concurrency / elapsed,
                mean_ttft_ms=1000 * statistics.mean(ttft),
                mean_tpot_ms=(
                    1000 * statistics.mean(decode_time) / (output - 1)
                    if output > 1
                    else None
                ),
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prefill", "decode"))
    parser.add_argument("url")
    parser.add_argument("--prefill-lengths", type=int, nargs="+", required=True)
    parser.add_argument("--decode-context", type=int, required=True)
    parser.add_argument("--decode-tokens", type=int, required=True)
    parser.add_argument("--concurrencies", type=int, nargs="+", required=True)
    args = parser.parse_args()
    if (
        min(*args.prefill_lengths, *args.concurrencies, args.decode_context) < 1
        or args.decode_tokens < 2
    ):
        parser.error(
            "lengths and concurrencies must be positive; decode needs at least two output tokens"
        )
    request(args.url, [1024] * 2048, 2)
    if args.mode == "prefill":
        for length in args.prefill_lengths:
            run(args.url, args.mode, length, 1, 1, length)
    else:
        for count in args.concurrencies:
            run(
                args.url,
                args.mode,
                args.decode_context,
                args.decode_tokens,
                count,
                count,
            )
