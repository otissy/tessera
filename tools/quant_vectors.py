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
}

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(20261201)
for name, offs in F16_AT.items():
    t = T[name]
    bs, ts = GGML_QUANT_SIZES[t]
    nb = 64
    raw = rng.integers(0, 256, size=(nb, ts), dtype=np.uint8)
    for o in offs:
        raw[:, o:o + 2] = rng.uniform(-2, 2, size=nb).astype(np.float16).view(np.uint8).reshape(nb, 2)
    ref = np.asarray(dequantize(raw.reshape(-1), t), dtype=np.float32).reshape(-1)
    assert ref.size == nb * bs, (name, ref.size)
    with open(os.path.join(out, f"{name}.bin"), "wb") as f:
        f.write(raw.tobytes())
        f.write(ref.astype("<f4").tobytes())
    print(f"{name}: {nb} blocks")
