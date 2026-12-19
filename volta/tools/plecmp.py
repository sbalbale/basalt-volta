import sys, random
sys.path.insert(0, "/opt/basalt-volta/tools")
import numpy as np
from model_file import ModelFile
import gguf_reader as G
def tensor(path, off):
    g = G.GGUFFile.__new__(G.GGUFFile)
    g.path = path; g.metadata = {}; g.meta_types = {}; g.tensors = []; g.version = 0; g.alignment = 32
    fh = open(path, "rb"); fh.seek(off); g._parse(fh)
    t = [t for t in g.tensors if t.name == "per_layer_token_embd.weight"][0]
    return fh, g._data_start + t.offset, t
import json
mf = ModelFile("/opt/basalt-volta/models/Qwen4-35B-A3B-NVFP4.basalt")
p, off, size = mf.at("gguf")
tm = json.loads(mf.read("meta"))["tensors"]["per_layer_token_embd.weight"]
print(tm)
fa = open(p, "rb"); da = off + tm["offset"]
class T: pass
ta = T(); ta.shape = tm["shape"]
fb, db, tb = tensor("/opt/llama-qwen4/models/engram-BF16.gguf", 0)
print(tb)
K = np.array([-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113], np.float32)
random.seed(1); cs = []
for r in random.sample(range(ta.shape[1]), 2000):
    fa.seek(da + r * 72); a = np.frombuffer(fa.read(72), np.uint8).reshape(4, 18)
    d = a[:, :2].copy().view(np.float16).astype(np.float32)
    q = a[:, 2:]; v = np.concatenate([K[q & 15], K[q >> 4]], axis=1) * d
    fb.seek(db + r * 256); b = (np.frombuffer(fb.read(256), np.uint16).astype(np.uint32) << 16).view(np.float32)
    cs.append(np.corrcoef(v.ravel(), b)[0, 1])
cs = np.array(cs); print("corr median", np.median(cs), "min", cs.min(), "p1", np.percentile(cs, 1))
