"""Reference values for Tessera's dequantisers, made with the `gguf` Python package (an independent implementation
of the same formats). Usage: python tools/quant_vectors.py <out_dir>
For each type: <out_dir>/<TYPE>.bin = random blocks (with sane f16 scales) followed by gguf-py's f32 output."""
import os
import sys

import numpy as np
from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType as T
from gguf.quants import dequantize

# where each type keeps its f16 scale(s) inside a block
F16_AT = {
    "Q4_0": [0], "Q4_1": [0, 2], "Q5_0": [0], "Q5_1": [0, 2], "Q8_0": [0],
    "Q2_K": [80, 82], "Q3_K": [108], "Q4_K": [0, 2], "Q5_K": [0, 2], "Q6_K": [208],
    "IQ4_NL": [0], "IQ4_XS": [0],
    "IQ2_XXS": [0], "IQ2_XS": [0], "IQ2_S": [0], "IQ3_XXS": [0], "IQ3_S": [0], "IQ1_S": [0], "IQ1_M": [],
    "TQ1_0": [52], "TQ2_0": [64], "Q1_0": [0], "Q2_0": [0], "MXFP4": [], "NVFP4": [],
}

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(20261201)
for name, offs in F16_AT.items():
    if name not in T.__members__:
        print(f"{name}: not in this gguf package")
        continue
    t = T[name]
    bs, ts = GGML_QUANT_SIZES[t]
    nb = 64
    raw = rng.integers(0, 256, size=(nb, ts), dtype=np.uint8)
    for o in offs:
        raw[:, o:o + 2] = rng.uniform(-2, 2, size=nb).astype(np.float16).view(np.uint8).reshape(nb, 2)
    if name == "MXFP4":
        raw[:, 0] = rng.integers(110, 140, size=nb)  # E8M0 scales near 1
    if name == "NVFP4":
        raw[:, 0:4] = rng.integers(0x20, 0x48, size=(nb, 4))  # UE4M3 scales near 1
    if name == "IQ1_M":
        raw[:, 48:56] &= 0x0f  # the packed f16 scale (top nibbles) small and finite ...
        raw[:, 55] |= 0x30     # ... with a sane exponent
    try:
        ref = np.asarray(dequantize(raw.reshape(-1), t), dtype=np.float32).reshape(-1)
    except NotImplementedError:
        print(f"{name}: gguf package can't dequantize it")
        continue
    assert ref.size == nb * bs, (name, ref.size)
    with open(os.path.join(out, f"{name}.bin"), "wb") as f:
        f.write(raw.tobytes())
        f.write(ref.astype("<f4").tobytes())
    print(f"{name}: {nb} blocks")
