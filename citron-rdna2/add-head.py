# usage: add-head.py DRAFT.gguf TARGET.gguf OUT.gguf -- copy DRAFT and add TARGET output.weight (raw, same quant type)
import sys, types
sys.path.insert(0, "/home/ps5/llama.cpp/gguf-py")
import gguf
from gguf.scripts.gguf_new_metadata import copy_with_new_metadata
draft, target = gguf.GGUFReader(sys.argv[1]), gguf.GGUFReader(sys.argv[2])
head = next(t for t in target.tensors if t.name == "output.weight")
shim = types.SimpleNamespace(fields=draft.fields, endianess=draft.endianess,
                             tensors=[t for t in draft.tensors if t.name != "output.weight"] + [head])
w = gguf.GGUFWriter(sys.argv[3], arch=draft.fields[gguf.Keys.General.ARCHITECTURE].contents(), endianess=draft.endianess)
copy_with_new_metadata(shim, w, {}, [])
print("wrote", len(shim.tensors), "tensors; head", head.tensor_type.name)
