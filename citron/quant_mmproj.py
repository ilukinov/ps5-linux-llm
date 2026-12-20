# Requantize a clip mmproj GGUF: 2D matmul weights of the vision blocks and projector -> Q8_0,
# everything else (conv patch embedding, position embedding, norms, biases) unchanged.
# usage: python quant_mmproj.py IN.gguf OUT.gguf  (PYTHONPATH = llama.cpp/gguf-py)
import re, sys
import numpy as np
import gguf
from gguf.constants import GGMLQuantizationType as Q

src, dst = sys.argv[1], sys.argv[2]
r = gguf.GGUFReader(src)
w = gguf.GGUFWriter(dst, arch=None)  # arch comes from the copied general.architecture field

for f in r.fields.values():
    if f.name.startswith("GGUF.") or f.name == "general.file_type":
        continue
    vt = f.types[0]
    if vt == gguf.GGUFValueType.ARRAY:
        w.add_key_value(f.name, f.contents(), vt, sub_type=f.types[-1])
    else:
        w.add_key_value(f.name, f.contents(), vt)
w.add_file_type(gguf.LlamaFileType.MOSTLY_Q8_0)

MATMUL = re.compile(r"^(v\.blk\.\d+\.(attn_qkv|attn_out|ffn_up|ffn_down)|mm\.\d+)\.weight$")
saved = 0
for t in r.tensors:
    shape = list(reversed([int(x) for x in t.shape]))  # numpy order
    if MATMUL.match(t.name) and t.tensor_type in (Q.F16, Q.BF16, Q.F32) and shape[-1] % 32 == 0:
        data = np.asarray(t.data)
        if t.tensor_type == Q.BF16:
            data = (data.astype(np.uint32) << 16).view(np.float32)
        q = gguf.quants.quantize(data.astype(np.float32).reshape(shape), Q.Q8_0)
        w.add_tensor(t.name, q, raw_dtype=Q.Q8_0)
        saved += t.n_bytes - q.nbytes
    else:
        w.add_tensor(t.name, np.asarray(t.data), raw_dtype=t.tensor_type)

w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print(f"saved {saved/2**20:.0f} MiB")
