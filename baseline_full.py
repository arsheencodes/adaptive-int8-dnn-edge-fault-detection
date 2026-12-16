import time, json, numpy as np
from pathlib import Path
from ai_edge_litert.interpreter import Interpreter

M = Path("models")
def load(n):
    it = Interpreter(model_path=str(M / f"{n}.tflite"))
    it.allocate_tensors()
    return it, it.get_input_details()[0], it.get_output_details()[0]

def quant(x, d):
    if d["dtype"] == np.float32:
        return x.astype(np.float32)
    s, z = d["quantization"]
    info = np.iinfo(d["dtype"])
    return np.clip(np.round(x / s + z), info["min"], info["max"]).astype(d["dtype"])

def dequant(x, d):
    if d["dtype"] == np.float32:
        return x
    s, z = d["quantization"]
    return (x.astype(np.float32) - z) * s

def run(m, x):
    it, i, o = m
    it.set_tensor(i["index"], quant(x, i))
    it.invoke()
    return dequant(it.get_tensor(o["index"]), o)

s1, s2, s3 = load("stage1"), load("stage2"), load("stage3")
d = np.load("test_data.npz")
X, y = d["X_test"].astype(np.float32), d["y_test"]

def full(x):
    return run(s3, run(s2, run(s1, x[None])))

for k in range(20):
    full(X[0])

lat, correct = [], 0
for k in range(len(X)):
    t = time.perf_counter()
    out = full(X[k])
    lat.append((time.perf_counter() - t) * 1000)
    correct += int(np.argmax(out) == y[k])

lat = np.array(lat)
res = {"samples": len(X), "accuracy_pct": 100 * correct / len(X),
       "mean_ms": float(lat.mean()), "median_ms": float(np.median(lat)),
       "p95_ms": float(np.percentile(lat, 95)), "max_ms": float(lat.max())}
print(json.dumps(res, indent=2))
json.dump(res, open("baseline_full.json", "w"), indent=2)
