"""XGBoost on the CPU (run.py impl xgb_cpu): fit one CART-like tree on a prepared
dataset with every CPU of the run, print one JSON line.

  python xgboost_fit.py train=STEM test=STEM n_train=N n_test=M n_features=F \
      n_classes=K threads=T eval=0|1 depth=D

Runs under the GPU libraries' venv (run.py GPU_PYTHON: XGBoost 3.4.1), on CPU
nodes too. The tree is the one cluster-gpu-vs-others grows on the GPU (gpubench.py
xgb_fit): reg:squarederror on the labels (more than 2 classes: one multi-output
tree on one-hot labels), eta 1, no regularisation, one round, so the split gain is
n/2 x the drop in Gini impurity; tree_method hist with 256 bins (XGBoost's
default method; its exact method grows one tree per class on multi-class data).
max_cached_hist_node (how many nodes' histograms XGBoost caches; speed only, the
tree is the same): 1024 with more than 2 classes, as the accuracy benchmark's CPU
fits (fit_lib.py); the default 65536 fills the node's 503 GB on MNIST8M depth 10
(10 targets x 784 features x 256 bins per node). Binary: the default.

One fresh process fits exactly one tree: no warm-up fit before it.
read_seconds: reading the training rows into NumPy arrays (row-major, the layout
XGBoost's CPU reads) and preparing the labels (not timed).
Timed: QuantileDMatrix (binning, T threads) and xgb.train (T threads), as the GPU
run times its binning and build. Prediction is not timed; with eval=1 the
training and test accuracy are measured after the timed fit. The peak resident
memory (VmHWM) is read right after the fit, before evaluation.
"""

import json
import os
import sys
import time

args = dict(arg.split("=", 1) for arg in sys.argv[1:])
F, K, T = int(args["n_features"]), int(args["n_classes"]), int(args["threads"])
# run.py gives every process OMP_NUM_THREADS=1; XGBoost's binning (QuantileDMatrix
# from a NumPy array) follows it whatever its nthread says (HIGGS, 16 threads:
# 35 s on one core), so the run's thread count goes here, before the import
os.environ["OMP_NUM_THREADS"] = str(T)

import numpy as np  # noqa: E402
import xgboost as xgb  # noqa: E402


def read(part, rows):
    # STEM.f32 and STEM.y.i32, the first rows only (prefix_of in datasets.toml)
    X = np.fromfile(f"{args[part]}.f32", dtype="<f4", count=rows * F).reshape(rows, F)
    y = np.fromfile(f"{args[part]}.y.i32", dtype="<i4", count=rows)
    return X, y


def predict(booster, X):
    p = booster.inplace_predict(X)
    return (p.argmax(axis=1) if p.ndim == 2 else p > 0.5).astype(np.int32)


start = time.perf_counter()
X, y = read("train", int(args["n_train"]))
labels = y.astype(np.float32) if K == 2 else np.eye(K, dtype=np.float32)[y]
read_seconds = time.perf_counter() - start

params = {"device": "cpu", "tree_method": "hist", "objective": "reg:squarederror",
          **({"multi_strategy": "multi_output_tree", "max_cached_hist_node": 1024} if K > 2 else {"base_score": float(y.mean())}),
          "eta": 1.0, "lambda": 0.0, "alpha": 0.0, "gamma": 0.0, "min_child_weight": 1.0,
          "max_bin": 256, "subsample": 1.0, "colsample_bytree": 1.0,
          "max_depth": int(args["depth"]), "grow_policy": "depthwise", "nthread": T}
start = time.perf_counter()
dtrain = xgb.QuantileDMatrix(X, label=labels, max_bin=256, nthread=T)
binned = time.perf_counter()
booster = xgb.train(params, dtrain, num_boost_round=1)
end = time.perf_counter()
peak_kib = next(int(line.split()[1]) for line in open("/proc/self/status")
                if line.startswith("VmHWM:"))

tree = json.loads(booster.save_raw("json"))["learner"]["gradient_booster"]["model"]["trees"][0]
left, right = tree["left_children"], tree["right_children"]
# the root is node 0; a leaf has left -1 (a multi-output leaf keeps its value's
# index in right, so only left tells a leaf)
depth, level = 0, [0]
while level:
    level = [c for n in level if left[n] != -1 for c in (left[n], right[n])]
    depth += bool(level)
result = {"train_seconds": end - start, "read_seconds": read_seconds,
          "prepare_seconds": binned - start, "build_seconds": end - binned,
          "nodes": len(left), "leaves": sum(1 for c in left if c == -1), "depth": depth,
          "n_train_loaded": int(X.shape[0]), "n_features_loaded": int(X.shape[1]),
          "peak_rss_train_bytes": peak_kib * 1024, "version": xgb.__version__,
          "bins": 256}
if args["eval"] == "1":
    del dtrain
    result["train_accuracy"] = float(np.mean(predict(booster, X) == y))
    if int(args["n_test"]):  # 0: no test set
        X_test, y_test = read("test", int(args["n_test"]))
        result["test_accuracy"] = float(np.mean(predict(booster, X_test) == y_test))
print(json.dumps(result))
