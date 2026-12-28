"""Does our reader unpack every tensor to the same bits as the official gguf package?"""
import pathlib, subprocess, sys
import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

path = sys.argv[1]
ours = {}
for line in subprocess.run([str(pathlib.Path("target/release/engine-room.exe").resolve()), "tensors", path], capture_output=True, text=True, check=True).stdout.splitlines():
    name, rest = line.split(" ", 1)
    shape, total = rest.rsplit(" ", 1)
    ours[name] = (eval(shape), int(total))
bad = 0
reader = GGUFReader(path)
for t in reader.tensors:
    total, at = 0, 0
    for part in np.array_split(t.data, max(1, t.n_elements >> 24)):
        v = np.ascontiguousarray(dequantize(part, t.tensor_type)).astype(np.float32).reshape(-1).view(np.uint32).astype(np.uint64)
        total += int(np.sum(v * (np.arange(at, at + v.size, dtype=np.uint64) * np.uint64(2) + np.uint64(1))))
        at += v.size
    total %= 2**64
    if ours.get(t.name) != ([int(s) for s in t.shape], total):
        bad += 1
        print("differs:", t.name, ours.get(t.name), t.shape, total)
print(f"{len(reader.tensors)} tensors, {bad} different, {len(ours)} read by us")
sys.exit(bad or len(ours) != len(reader.tensors))
