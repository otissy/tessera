"""Write crates/tessera-tokenizer/src/pretok_fixture.txt: how llama.cpp's pre-tokenizer regexes split sample
texts, computed with the Python `regex` module (pip install regex). The Rust test `pretok_matches_regexes`
checks the hand-written splitter against it.

Usage: python tools/pretok_fixture.py crates/tessera-tokenizer/src/pretok_fixture.txt

Each line: <pre name> TAB <piece>,<piece>,... with every piece as hex UTF-8.
"""
import sys
import regex

GPT2 = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
CL = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
QWEN = CL.replace(r"\p{N}{1,3}", r"\p{N}")
CONTR = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
U = r"((?=[\p{L}\p{M}])([^a-z]))"
W = r"((?=[\p{L}\p{M}])([^A-Z]))"
GPT4O = (rf"[^\r\n\p{{L}}\p{{N}}]?{U}*{W}+{CONTR}?|[^\r\n\p{{L}}\p{{N}}]?{U}+{W}*{CONTR}?"
         r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")
TEKKEN = (rf"[^\r\n\p{{L}}\p{{N}}]?{U}*{W}+|[^\r\n\p{{L}}\p{{N}}]?{U}+{W}*"
          r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")
TEKKEN3 = TEKKEN.replace(r"|\p{N}|", r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}|")
CJK = "[一-龥぀-ゟ゠-ヿ]+"
DS3 = (r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+"
       r"| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
QWEN35 = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
          r"|\s*[\r\n]+|\s+(?!\S)|\s+")
SEED = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1}| ?[^\s\p{L}\p{N}\r\n]+|\s*[\r\n]+"
        r"|\s+(?!\S)|\s+")

FAMILIES = {
    "llama-bpe": [CL],
    "dbrx": [CL],
    "qwen2": [QWEN],
    "qwen35": [QWEN35],
    "seed-coder": [SEED],
    "laguna": [r"[^\n]+|[\n]+", QWEN],
    "minicpm5": [r"\p{N}{1,3}", CL.replace(r"\p{N}{1,3}", r"\p{N}+")],
    "gpt-2": [GPT2],
    "starcoder": [r"\p{N}", GPT2],
    "default": [r"[\p{P}\$\+<=>\^~\|]+", GPT2, r"\p{N}+", r"[0-9][0-9][0-9]"],
    "falcon": [r"[\p{P}\$\+<=>\^~\|`]+", GPT2, r"[0-9][0-9][0-9]"],
    "gpt-4o": [GPT4O],
    "tekken": [TEKKEN],
    "tekken-num3": [TEKKEN3],
    "deepseek-v3": [r"\p{N}{1,3}", CJK, DS3],
}

TEXTS = [
    "Hello world's 12345 !!\n\n  x",
    "I'LL go.\nOk  ",
    "a \n b",
    "élan,naïve",
    "HTTPServer isn't JSONParser's fault; XMLHttpRequest camelCaseWord",
    "don't WON'T It's they'Re we'VE",
    "123456789 1234 12 7",
    "path/to/file.txt\n/usr/bin//\n",
    "def f(x):\n    return x**2  # comment\n\n\n\tend",
    "你好世界，こんにちは カタカナ 漢字abc",
    "Привет, Мир! ΑΒΓ αβγ ΣΙΣΥΦΟΣ",
    "naïve café été ÁBC",
    "\U0001F600 emoji ❤️ test\t\ttab",
    "  leading and trailing  ",
    "मैं हिंदी बोलता हूँ",
    "مرحبا بالعالم 123",
    "x=1;y=22;z=333;w=4444",
    "\r\n\r\n end \r\n",
    "$100 + 5% = <tag> ~ | ^ `code` @user #tag",
    "Ǆungla ǅ ¹²³ ½ Ⅻ",
    "a‍b --flag=value --x -y",
    "  nbsp　ideo",
    "MixedUPPERlower ABCdef abcDEF",
]


def split(passes, text):
    pieces = [text]
    for rx in passes:
        r = regex.compile(rx)
        out = []
        for p in pieces:
            start = 0
            for m in r.finditer(p):
                if m.start() == m.end():
                    continue
                if m.start() > start:
                    out.append(p[start:m.start()])
                out.append(m.group())
                start = m.end()
            if start < len(p):
                out.append(p[start:])
        pieces = out
    return pieces


def main():
    lines = []
    for name, passes in FAMILIES.items():
        for t in TEXTS:
            ps = split(passes, t)
            assert "".join(ps) == t
            lines.append(name + "\t" + ",".join(p.encode("utf-8").hex() for p in ps))
    open(sys.argv[1], "w", encoding="ascii", newline="\n").write("\n".join(lines) + "\n")
    print(len(lines), "cases")


main()
