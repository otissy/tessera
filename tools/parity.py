"""Compare Tessera with llama.cpp on real models: token ids for a set of texts, and greedy generated text.
Usage: python tools/parity.py <llama.cpp bin dir> <tessera binary> <model.gguf>:<prompt> ...
Exit code 1 if tokenisation differs anywhere or generation differs right away."""
import os
import subprocess
import sys

TEXTS = [
    "Hello world",
    "Hello world's 12345 !!\n\n  x",
    "  leading spaces and trailing  ",
    "naïve café — ünïcödé 中文 日本語 🙂",
    "<|im_start|>user\nHi there<|im_end|>\n",
    "def f(x):\n    return x*2\n",
    "I'm, you're, they'll, we'd, it's, I'LL",
    "tabs\tand\r\nwindows newlines 3.14159 1,000,000",
]

llama_dir, tessera = sys.argv[1], sys.argv[2]
env = dict(os.environ, LD_LIBRARY_PATH=llama_dir + ":" + os.environ.get("LD_LIBRARY_PATH", ""))


def sh(cmd):
    r = subprocess.run(cmd, capture_output=True, env=env, timeout=1800)
    return r.returncode, r.stdout.decode("utf-8", "replace"), r.stderr.decode("utf-8", "replace")


def llama_tokens(model, prompt, n):
    """llama.cpp's greedy continuation as token ids (llama-server, return_tokens), or None."""
    import json
    import socket
    import time
    import urllib.request
    with socket.socket() as so:
        so.bind(("127.0.0.1", 0))
        port = so.getsockname()[1]
    srv = subprocess.Popen([os.path.join(llama_dir, "llama-server"), "-m", model, "--port", str(port), "-c", "512", "-t", "4"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    try:
        url = f"http://127.0.0.1:{port}"
        for _ in range(600):
            try:
                with urllib.request.urlopen(url + "/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.5)
        body = {"prompt": prompt, "n_predict": int(n), "temperature": 0, "top_k": 1, "return_tokens": True, "cache_prompt": False}
        req = urllib.request.Request(url + "/completion", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            toks = json.loads(r.read()).get("tokens") or None
        return toks
    except Exception as e:
        print("  llama-server:", e)
        return None
    finally:
        srv.terminate()
        srv.wait()


def ids(out):
    lines = [l for l in out.splitlines() if l.strip().startswith("[")]
    return lines[-1].strip() if lines else "(none)"


failed = False
for spec in sys.argv[3:]:
    model, prompt = spec.split(":", 1)
    print(f"\n=== {os.path.basename(model)}")
    bad = 0
    for text in TEXTS:
        _, a, ea = sh([os.path.join(llama_dir, "llama-tokenize"), "-m", model, "-p", text, "--ids", "--log-disable"])
        _, b, eb = sh([tessera, "tokenize", model, text])
        if ids(a) != ids(b):
            bad += 1
            print(f"  TOKENS DIFFER for {text!r}\n    llama.cpp: {ids(a)}\n    tessera:   {ids(b)}")
            if ids(a) == "(none)":
                print("    llama.cpp stderr:", ea[-500:])
    print(f"  tokenizer: {len(TEXTS) - bad}/{len(TEXTS)} texts identical")
    failed |= bad > 0

    n = "48"
    # only the generated text on both sides, greedy
    _, a, ea = sh([os.path.join(llama_dir, "llama-completion"), "-m", model, "-n", n, "--temp", "0", "--no-display-prompt",
                   "-no-cnv", "-c", "512", "-p", prompt])
    code, b, eb = sh([tessera, "run", model, "-n", n, "--threads", "4", "--no-display-prompt", prompt])
    a = a.replace("[end of text]", "").strip()
    b = b.strip()
    if not a:
        print("  llama-completion printed nothing:", ea[-800:])
    common = 0
    while common < min(len(a), len(b)) and a[common] == b[common]:
        common += 1
    print(f"  llama.cpp: {a!r}\n  tessera:   {b!r}")
    print("  " + eb.strip().splitlines()[-1] if eb.strip() else "  (no stats)")
    if code != 0:
        print("  tessera failed:", eb[-800:])
        failed = True
    elif a == b:
        print("  generation: identical")
    else:
        # Greedy text can flip at a near-tie (llama.cpp itself picks different kernels on different CPUs), so check
        # how Tessera ranks every token llama.cpp generated (its exact ids, from llama-server): each must be Tessera's
        # 1st choice or within a small logit gap of it.
        print(f"  generation: same for the first {common} characters, then differs")
        import re
        toks = llama_tokens(model, prompt, n)
        if toks:
            _, c, ec = sh([tessera, "check", model, prompt, "ids:" + ",".join(map(str, toks))])
        else:
            _, c, ec = sh([tessera, "check", model, prompt, a])
        line = (c.strip().splitlines() or ["(nothing)"])[-1]
        print("  " + line if line else "  check failed: " + ec[-500:])
        m = re.search(r"(\d+) tokens, (\d+) ranked first, worst rank (\d+) \(logit gap ([\d.]+)\), largest gap ([\d.]+)", line)
        if toks:
            # exact tokens: every one within a near-tie of Tessera's best
            ok = bool(m) and float(m.group(5)) <= 1.0
        else:
            # re-tokenising another engine's text doesn't always give back its exact tokens, so a few odd ranks are
            # normal; a real bug shows up as low agreement everywhere
            ok = bool(m) and int(m.group(2)) >= 0.9 * int(m.group(1))
        print("  near-tie only: OK" if ok else "  REAL DIFFERENCE")
        failed |= not ok

sys.exit(1 if failed else 0)
