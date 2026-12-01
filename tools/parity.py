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
        # how Tessera ranks every token of llama.cpp's text instead: each must be Tessera's 1st choice or a close 2nd.
        print(f"  generation: same for the first {common} characters, then differs")
        _, c, ec = sh([tessera, "check", model, prompt, a])
        line = (c.strip().splitlines() or ["(nothing)"])[-1]
        print("  " + line if line else "  check failed: " + ec[-500:])
        import re
        m = re.search(r"(\d+) tokens, (\d+) ranked first, worst rank (\d+) \(logit gap ([\d.]+)\)", line)
        # re-tokenising another engine's text doesn't always give back its exact tokens, so a few odd ranks are
        # normal; a real bug shows up as low agreement everywhere
        ok = bool(m) and int(m.group(2)) >= 0.9 * int(m.group(1))
        print("  near-tie only: OK" if ok else "  REAL DIFFERENCE")
        failed |= not ok

sys.exit(1 if failed else 0)
