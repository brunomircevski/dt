"""Shared paths, dataset files and protocol definitions for the CPU benchmark.

Data layout (bench/tools/data/<dataset>/, made by prepare.py; on mordor3 bench/tools/data
and the repository's datasets/ are both links to ~/datasets): one folder per
dataset, with its prepared files below and its originals (the CSVs
datasets.toml reads, the downloads they are made from) side by side:

  meta.json                  features, classes, row counts, how the split was made
  train.f32, test.f32        features, row-major little-endian float32 (n x F)
  train.y.i32, test.y.i32    class index per row, little-endian int32
  train.csv                  header f0..f{F-1},class; labels c0..c{K-1}, or
                             a link to a source CSV with names of its own (ECBDL):
                             meta.json's csv_features / csv_classes (for users;
                             the benchmarks give ./tree train.f32, the same values)
  yadt.names, train.yadt.csv, test.yadt.csv   headerless CSV + metadata  (YaDT)
  <name>.meta.json           the meta.json of a prefix_of set <name> of this
                             dataset (ecbdl_15m in ecbdl/, sorel_4m in sorel/):
                             no folder of its own

Several datasets may share one folder (datasets.toml folder = "chess": chess_2b,
chess_1b and chess_2b's prefixes): each is then named by its own stem,
<name>.meta.json, <name>.f32, <name>.y.i32, <name>.csv (training rows only:
no test set, no YaDT files). stem() gives a dataset's files for either layout.

A dataset without a test set (split = "none": the synthetic chess sets) has
n_test 0 and no test files. A dataset that is another one's first rows
(prefix_of in datasets.toml: sorel_4m, ecbdl_15m, chess_100m) has only its
<name>.meta.json, in its parent's folder (meta_path()): every tool reads its
parent's files (folder()), ./tree its train.f32 with --rows (tree_input()), the
others the binary files' first n_train rows.

Every tool sees the same float32 values: the CSVs print them exactly (9
significant digits), the binary files hold them as they are.
"""

import functools
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parents[1]
DATA = BENCH / "data"
TOOLS = BENCH / ".tools"
RESULTS = BENCH.parent  # bench/: one directory per benchmark
TREE = Path(os.environ.get("TREE_BIN", ROOT / "tree_cpu"))
TREE_CUDA = Path(os.environ.get("TREE_CUDA_BIN", ROOT / "tree"))  # `make`: CPU + CUDA
YADT = TOOLS / "yadt" / "dTcmd"
RUSAGE = TOOLS / "rusage"  # adapters/rusage.c: runs every measured process
JAVA_CLASSPATH = f"{TOOLS / 'weka.jar'}:{TOOLS / 'bounce.jar'}:{TOOLS / 'classes'}"
BASELINE = "_baseline"  # tiny synthetic dataset: each tool's runtime footprint
# The files prepare.py writes in a dataset's folder (the rest are originals).
PREPARED_FILES = ("meta.json", "train.f32", "train.y.i32", "test.f32", "test.y.i32", "train.csv",
                  "yadt.names", "train.yadt.csv", "test.yadt.csv")

# CART trees are capped at depth 30 for every tool: rpart cannot grow deeper,
# and a tree that only one tool may grow deeper is not the same work.
CART_DEPTH = 30

# The fixed alpha of cart_alpha (run.py --alpha overrides it; ./tree gets it as --prune). Every CART tool
# gets this same number; nothing tunes it per tool or per dataset, and no
# tool's tree is forced to another tool's size: each reports the tree it builds.
# No cross-validation anywhere in the benchmark: every case grows one tree.
CART_ALPHA = 1e-5

# ------------------------------------------------------------------ protocols
#
# A protocol is one well-defined piece of work that every listed implementation
# performs with equivalent settings. "{alpha}" is filled in by run.py
# (CART_ALPHA or --alpha).
#
# ./tree and YaDT entries are command-line flags; the others are key=value
# arguments of the adapters in bench/tools/adapters/.

PROTOCOLS = {
    "cart_full": {
        "title": "CART, grown to pure leaves (depth <= 30), no pruning",
        "impls": {
            "tree": ["--cart", "-d", str(CART_DEPTH)],
            "sklearn": {"mode": "fit", "max_depth": CART_DEPTH},
            "rpart": {"mode": "fit", "maxdepth": CART_DEPTH},
        },
    },
    "cart_depth12": {
        "title": "CART, grown to depth 12, no pruning",
        "impls": {
            "tree": ["--cart", "-d", "12"],
            "sklearn": {"mode": "fit", "max_depth": 12},
            "rpart": {"mode": "fit", "maxdepth": 12},
        },
    },
    "cart_alpha": {
        "title": "CART, one tree pruned at a fixed alpha (cost-complexity)",
        "impls": {
            "tree": ["--cart", "-d", str(CART_DEPTH), "--prune", "{alpha}"],
            "sklearn": {"mode": "fit", "max_depth": CART_DEPTH, "ccp_alpha": "{alpha}"},
            "rpart": {"mode": "alpha", "maxdepth": CART_DEPTH, "alpha": "{alpha}"},
        },
    },
    # cart_alpha and cart_full without the depth cap, for ./tree-only
    # benchmarks (thread scaling, the mordor3 cluster): the cap exists only
    # because rpart cannot grow deeper than 30, and C4.5 has none.
    "cart_alpha_nodepth": {
        "title": "CART, one tree pruned at a fixed alpha (cost-complexity), no depth limit",
        "impls": {
            "tree": ["--cart", "--prune", "{alpha}"],
            "sklearn": {"mode": "fit", "ccp_alpha": "{alpha}"},
        },
    },
    "cart_full_nodepth": {
        "title": "CART, grown to pure leaves, no pruning, no depth limit",
        "impls": {
            "tree": ["--cart"],
        },
    },
    # Growing only, to depth 10 (the profiling benchmark, cluster-profiling; the
    # test-set benchmarks; cluster-cpu-vs-others with scikit-learn, rpart, J48
    # and YaDT).
    "cart_depth10": {
        "title": "CART, grown to depth 10, no pruning",
        "impls": {
            "tree": ["--cart", "-d", "10"],
            "sklearn": {"mode": "fit", "max_depth": 10},
            "rpart": {"mode": "fit", "maxdepth": 10},
            # the GPU libraries' one tree (cluster-gpu-vs-others' gpubench.py;
            # run.py runs them only when --impls names them)
            "cuml": {"depth": 10},
            "xgboost": {"depth": 10},
            # XGBoost's CPU hist, the same tree as "xgboost" (adapters/xgboost_fit.py;
            # only when --impls names it)
            "xgb_cpu": {"depth": 10},
        },
    },
    "c45_depth10_unpruned": {
        "title": "C4.5, grown to depth 10, unpruned (only C4.5's collapse of useless splits)",
        "impls": {
            "tree": ["--c45", "-d", "10"],
            # J48 has no depth limit: the adapter's own (J48Fit max_depth).
            "j48": {"options": "-U -M 2", "max_depth": 10},
            # YaDT's own depth limit (root at depth 0, as ./tree's -d); -np: only
            # C4.5's pre-pruning, no error-based pruning.
            "yadt": ["-np", "-m", "2", "-depth", "10"],
        },
    },
    # Pruned at the same fixed values, to depth 10 (the test-set benchmarks:
    # cluster-higgs, -susy, -ecbdl).
    "cart_depth10_alpha": {
        "title": "CART, grown to depth 10, pruned at a fixed alpha (cost-complexity)",
        "impls": {
            "tree": ["--cart", "-d", "10", "--prune", "{alpha}"],
        },
    },
    "c45_depth10": {
        "title": "C4.5, grown to depth 10, error-based pruning (CF 0.25, subtree raising)",
        "impls": {
            "tree": ["--c45", "-d", "10", "--prune", "0.25"],
        },
    },
    "c45": {
        "title": "C4.5, error-based pruning (CF 0.25, subtree raising), min 2 rows",
        "impls": {
            "tree": ["--c45", "--prune", "0.25"],
            "j48": {"options": "-C 0.25 -M 2"},
            "yadt": ["-ebpg", "-c", "0.25", "-m", "2"],
        },
    },
    "c45_unpruned": {
        "title": "C4.5, unpruned (only C4.5's collapse of useless splits), min 2 rows",
        "impls": {
            "tree": ["--c45"],
            "j48": {"options": "-U -M 2"},
            "yadt": ["-np", "-m", "2"],
        },
    },
}

# Growing only, to other depths (hybrid-vs-gpu-only: 5 to 30, with depth 10
# above and cart_full_nodepth / c45_unpruned for no limit; the GPU libraries'
# one tree at depth 30 in cluster-gpu-vs-others).
for _depth in (5, 15, 20, 25, 30):
    PROTOCOLS[f"cart_depth{_depth}"] = {
        "title": f"CART, grown to depth {_depth}, no pruning",
        "impls": {"tree": ["--cart", "-d", str(_depth)],
                  "cuml": {"depth": _depth}, "xgboost": {"depth": _depth}},
    }
    PROTOCOLS[f"c45_depth{_depth}_unpruned"] = {
        "title": f"C4.5, grown to depth {_depth}, unpruned (only C4.5's collapse of useless splits)",
        "impls": {"tree": ["--c45", "-d", str(_depth)]},
    }

# The GPU libraries' best case (cluster-gpu-vs-others/identical-forest): 10
# identical trees in one fit (no bootstrap, all rows and features), so their
# set-up is shared and cuML grows trees concurrently; run next to cart_depth<d>.
for _depth in (10, 30):
    PROTOCOLS[f"cart_depth{_depth}_trees10"] = {
        "title": f"CART, 10 identical trees in one fit, grown to depth {_depth}, no pruning",
        "impls": {"cuml": {"depth": _depth, "trees": 10}, "xgboost": {"depth": _depth, "trees": 10}},
    }

# ./tree on the GPU (tree_cuda: --hybrid, tree_gpu_only: --gpu) and ./tree --baseline run
# every protocol ./tree runs, with the same flags.
for _protocol in PROTOCOLS.values():
    if "tree" in _protocol["impls"]:
        _protocol["impls"]["tree_cuda"] = _protocol["impls"]["tree"]
        _protocol["impls"]["tree_gpu_only"] = _protocol["impls"]["tree"]
        _protocol["impls"]["tree_simple"] = _protocol["impls"]["tree"]

# threads: "multi" = runs with every thread count asked for, "single" = only 1,
#   "all" = only the largest thread count asked for (./tree --hybrid: the CPU pool
#   that grows the small subtrees gets every CPU). ./tree --gpu-only grows
#   every node on the GPU, and its CPU threads feed the GPU and prune: "all" too.
# Every tool runs as one fresh process that fits exactly one tree, with no
#   warm-up fit before it (bench/tools/README.md, "How time is measured").
IMPLS = {
    "tree": {"label": "./tree", "threads": "multi"},
    "tree_cuda": {"label": "./tree Hybrid", "threads": "all"},
    "tree_gpu_only": {"label": "./tree GPU", "threads": "all"},
    "tree_simple": {"label": "./tree simple", "threads": "single"},
    "sklearn": {"label": "scikit-learn", "threads": "single"},
    "rpart": {"label": "rpart", "threads": "single"},
    "j48": {"label": "Weka J48", "threads": "single"},
    "yadt": {"label": "YaDT", "threads": "multi"},
    "cuml": {"label": "cuML", "threads": "all"},
    "xgboost": {"label": "XGBoost", "threads": "all"},
    "xgb_cpu": {"label": "XGBoost CPU", "threads": "all"},
}



# ------------------------------------------------------------------ datasets

def meta_path(dataset):
    """A dataset's meta.json: its own folder's, else <folder>/<dataset>.meta.json
    (a prefix_of set, or a set in a shared folder); None if it is not prepared."""
    own = DATA / dataset / "meta.json"
    if own.exists():
        return own
    return next(iter(sorted(DATA.glob(f"*/{dataset}.meta.json"))), None)


def prepared():
    """The names of every prepared dataset (prefix_of sets included)."""
    names = {d.name for d in DATA.iterdir() if (d / "meta.json").exists()}
    names |= {f.name.removesuffix(".meta.json") for f in DATA.glob("*/*.meta.json")}
    return sorted(names)


def meta(dataset):
    path = meta_path(dataset)
    if path is None:
        raise FileNotFoundError(f"{dataset}: not prepared (bench/tools/prepare.py {dataset})")
    return json.load(open(path))


def csv_names(m):
    """The feature and class names train.csv uses: f<i> and c<k>, or a linked
    source's own (meta.json csv_features / csv_classes)."""
    return (m.get("csv_features", m["features"]), m.get("csv_classes", m["classes"]))


def stem(dataset, part):
    """The path of a dataset's `part` rows without the extension (.f32, .y.i32,
    .csv, .yadt.csv): <folder>/train or test in its own folder, <folder>/<name>
    (training rows only) in a shared one; a prefix_of set's parent's."""
    m = meta(dataset)
    if "prefix_of" in m:
        return stem(m["prefix_of"], part)
    path = meta_path(dataset)
    if path.name == "meta.json":
        return path.parent / part
    if part != "train":
        raise ValueError(f"{dataset}: a set in a shared folder has training rows only")
    return path.parent / dataset


def folder(dataset):
    """The folder of the dataset's files: its parent's for a prefix_of set."""
    return stem(dataset, "train").parent


def yadt_folder(dataset):
    """The folder of a dataset's YaDT files (yadt.names, train.yadt.csv,
    test.yadt.csv): its own; a prefix_of set's is <name>.yadt/ in its parent's
    folder, with its own rows written out (YaDT reads whole files)."""
    if "prefix_of" in meta(dataset):
        return folder(dataset) / f"{dataset}.yadt"
    return folder(dataset)


def binary_meta(path):
    """The meta.json ./tree reads for <stem>.f32: <stem>.meta.json if there is
    one, else the folder's meta.json (src/core/dataset.cpp, loadBinary)."""
    path = Path(path)
    own = path.with_suffix(".meta.json")
    return own if own.exists() else path.parent / "meta.json"


def tree_input(dataset):
    """./tree's arguments for the training rows: the binary dump (<stem>.f32,
    with <stem>.y.i32 and the meta.json beside it; the same values as the CSV,
    loaded without parsing text), after --rows N for a prefix_of set (the
    first N rows of its parent's)."""
    m = meta(dataset)
    rows = ["--rows", str(m["n_train"])] if "prefix_of" in m else []
    return rows + [f"{stem(dataset, 'train')}.f32"]


def load(dataset, part):
    m = meta(dataset)
    rows, F = m[f"n_{part}"], len(m["features"])
    if rows == 0:  # no test set
        return np.empty((0, F), "<f4"), np.empty(0, "<i4")
    # count: a prefix_of set is the first rows of its parent's files
    X = np.fromfile(f"{stem(dataset, part)}.f32", dtype="<f4", count=rows * F)
    y = np.fromfile(f"{stem(dataset, part)}.y.i32", dtype="<i4", count=rows)
    if len(y) != rows or X.size != rows * F:
        raise AssertionError(f"{dataset} {part}: the files have fewer than {rows} rows")
    return X.reshape(rows, F), y


def check_csv(path, X, y, header, classes=None, prefix=False):
    """Every row of a prepared CSV (prefix: its first len(y) rows, for a
    prefix_of set) must read back as exactly the binary files' float32 values
    and class indices (labels `classes`, by default c0..c{K-1}). Raises
    otherwise. Read in batches: a whole SOREL CSV held about 135 GiB."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.csv as pacsv
    F = X.shape[1]
    names = [f"f{j}" for j in range(F)] + ["class"]
    # 64-bit offsets: 2G rows of "c0" are more than 2^31 bytes (chess_2b).
    classes = pa.array(classes or [f"c{k}" for k in range(int(y.max()) + 1)], pa.large_string())
    reader = pacsv.open_csv(
        path, read_options=pacsv.ReadOptions(column_names=names, skip_rows=int(header),
                                             block_size=64 << 20),
        convert_options=pacsv.ConvertOptions(
            column_types={**{f"f{j}": pa.float32() for j in range(F)}, "class": pa.string()}))
    done = extra = 0  # rows checked; rows past len(y)
    for whole in reader:
        if done == len(y) and prefix:
            break
        batch = whole.slice(0, len(y) - done)
        extra += whole.num_rows - batch.num_rows
        rows = slice(done, done + batch.num_rows)
        for j in range(F):
            if not np.array_equal(batch.column(j).to_numpy(), X[rows, j]):
                raise AssertionError(f"{path}: column f{j} differs from the binary file")
        if not pc.all(pc.equal(batch.column(F), pc.take(classes, pa.array(y[rows])))).as_py():
            raise AssertionError(f"{path}: class labels differ from the binary file")
        done += batch.num_rows
    if done != len(y) or (extra and not prefix):
        raise AssertionError(f"{path}: {done + extra} rows, expected {len(y)}")
    del reader
    pa.default_memory_pool().release_unused()


def csv_prefix_bytes(path, rows):
    """The bytes of a CSV's header and first `rows` lines (what ./tree --rows reads)."""
    size, lines = 0, rows + 1
    with open(path, "rb") as handle:
        while block := handle.read(1 << 24):
            count = block.count(b"\n")
            if count < lines:
                size, lines = size + len(block), lines - count
                continue
            end = -1
            for _ in range(lines):
                end = block.index(b"\n", end + 1)
            return size + end + 1
    raise AssertionError(f"{path}: fewer than {rows} rows")


def verify_dataset(dataset):
    """Prove that every tool reads the same data: SHA-256 of every file of the
    prepared dataset (of a prefix_of set: the bytes of its parent's files that
    the tools read), and every CSV row checked against the binary files.
    Returns {file name: sha256}. A full check is remembered next to the data
    (.verified-<dataset>.json) with each file's size, mtime and inode: while none
    of them changed, the next run.py takes its hashes instead of checking again
    (full SOREL: 27 min a check; a benchmark split into parts runs it once)."""
    m = meta(dataset)
    files = _dataset_files(dataset, m)
    signature = [[str(p.resolve()), *(lambda s: (s.st_size, s.st_mtime_ns, s.st_ino))(p.stat())]
                 for p in [meta_path(dataset), *files] if p.exists()]
    memo = folder(dataset) / f".verified-{dataset}.json"
    try:
        known = json.loads(memo.read_text())
        known_sig = [[str(Path(row[0]).resolve()), *row[1:]] for row in known["signature"]]
        if known_sig == signature:
            return known["hashes"]
    except (OSError, ValueError, KeyError):
        pass
    hashes = _verify_dataset(dataset, m)
    tmp = memo.with_name(f"{memo.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps({"signature": signature, "hashes": hashes, "host": platform.node(),
                                   "verified": time.strftime("%Y-%m-%dT%H:%M:%S%z")}))
        os.replace(tmp, memo)
    except OSError:
        pass
    return hashes


def _dataset_files(dataset, m):
    files = [meta_path(dataset), folder(dataset) / "yadt.names"]
    for part in ("train", "test") if m["n_test"] else ("train",):
        files += [Path(f"{stem(dataset, part)}{ext}") for ext in (".f32", ".y.i32", ".csv", ".yadt.csv")]
    return files


def _verify_dataset(dataset, m):
    import hashlib
    F = len(m["features"])
    train = stem(dataset, "train")
    limits = {}  # file -> bytes read; the whole file if absent
    if "prefix_of" in m:
        limits = {Path(f"{train}.csv"): csv_prefix_bytes(f"{train}.csv", m["n_train"]),
                  Path(f"{train}.f32"): 4 * F * m["n_train"], Path(f"{train}.y.i32"): 4 * m["n_train"]}
    files = _dataset_files(dataset, m)
    hashes = {}
    for path in files:
        if not path.exists():
            continue
        digest = hashlib.sha256()
        left = limits.get(path, float("inf"))
        with open(path, "rb") as handle:
            while left > 0 and (chunk := handle.read(int(min(1 << 24, left)))):
                digest.update(chunk)
                left -= len(chunk)
        hashes[path.name] = digest.hexdigest()
    for part in ("train", "test"):
        X, y = load(dataset, part)
        if not len(y):
            continue
        prefix = part == "train" and "prefix_of" in m
        yadt = Path(f"{stem(dataset, part)}.yadt.csv")
        if yadt.exists():  # not written for huge datasets
            check_csv(yadt, X, y, header=False, prefix=prefix)
        if part == "train":
            check_csv(f"{train}.csv", X, y, header=True, classes=csv_names(m)[1], prefix=prefix)
    return hashes


# ------------------------------------------------------------------ /dev/shm staging

_SHM_COPY_SCRIPT = r"""
import json, os, sys
from pathlib import Path

manifest = json.load(sys.stdin)
CHUNK = 16 << 20
FORGET = 64 << 20

for src, dst, nbytes in manifest["copies"]:
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    src_fd = os.open(src, os.O_RDONLY)
    try:
        try:
            os.posix_fadvise(src_fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
        except (AttributeError, OSError):
            pass
        dst_fd = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        try:
            done = 0
            forgotten = 0
            while done < nbytes:
                want = min(CHUNK, nbytes - done)
                buf = os.read(src_fd, want)
                if not buf:
                    raise RuntimeError(f"{src}: EOF after {done} bytes, expected {nbytes}")
                view = memoryview(buf)
                written = 0
                while written < len(view):
                    written += os.write(dst_fd, view[written:])
                done += len(buf)
                if done - forgotten >= FORGET:
                    try:
                        os.posix_fadvise(src_fd, forgotten, done - forgotten, os.POSIX_FADV_DONTNEED)
                    except (AttributeError, OSError):
                        pass
                    forgotten = done
            try:
                os.posix_fadvise(src_fd, 0, 0, os.POSIX_FADV_DONTNEED)
            except (AttributeError, OSError):
                pass
        finally:
            os.close(dst_fd)
    finally:
        os.close(src_fd)

for target, link in manifest["symlinks"]:
    Path(link).parent.mkdir(parents=True, exist_ok=True)
    os.symlink(target, link)
"""


def numa_mem_free_kb():
    """Free RAM (KiB) per NUMA node from sysfs; empty dict if unavailable."""
    free = {}
    for node in sorted(Path("/sys/devices/system/node").glob("node[0-9]*")):
        try:
            text = (node / "meminfo").read_text()
        except OSError:
            continue
        match = re.search(r"MemFree:\s+(\d+)", text)
        if match:
            free[node.name] = int(match.group(1))
    return free


def _parse_int_list(text):
    out = []
    for part in str(text).split(","):
        part = part.strip()
        if "-" in part:
            first, last = map(int, part.split("-", 1))
            out.extend(range(first, last + 1))
        elif part:
            out.append(int(part))
    return out


def staging_numa_policy(gpu_numa_node=None, membind=None, needed_bytes=0, numa_free=None):
    """Choose a numactl command and policy label for /dev/shm staging or tool
    prewarming: non-GPU NUMA node(s) on GPU nodes, non-bound nodes when membind
    is given (if they have enough free RAM), else --interleave=all on multi-node
    hosts. Returns (numa_cmd, numa_policy, error_reason_or_None)."""
    if numa_free is None:
        numa_free = numa_mem_free_kb()
    node_ids = sorted(int(k[4:]) for k in numa_free if k.startswith("node") and k[4:].isdigit())
    has_numactl = shutil.which("numactl") is not None
    if gpu_numa_node is not None and len(node_ids) > 1 and has_numactl:
        non_gpu = [n for n in node_ids if n != gpu_numa_node]
        if non_gpu:
            target_free = sum(numa_free.get(f"node{n}", 0) for n in non_gpu) * 1024
            if needed_bytes and needed_bytes > 0.25 * target_free:
                return ([], "default",
                        f"staged size {needed_bytes / 2**30:.2f} GiB exceeds 25% of "
                        f"non-GPU NUMA node(s) {non_gpu} free RAM ({target_free / 2**30:.1f} GiB)")
            if len(non_gpu) == 1:
                return ([f"numactl", f"--membind={non_gpu[0]}"], f"membind={non_gpu[0]}", None)
            spec = ",".join(map(str, non_gpu))
            return (["numactl", f"--interleave={spec}"], f"interleave={spec}", None)
    elif membind is not None and len(node_ids) > 1 and has_numactl:
        bound = set(_parse_int_list(membind))
        others = [n for n in node_ids if n not in bound]
        other_free = sum(numa_free.get(f"node{n}", 0) for n in others) * 1024
        if others and (not needed_bytes or needed_bytes <= 0.25 * other_free):
            if len(others) == 1:
                return (["numactl", f"--membind={others[0]}"], f"membind={others[0]}", None)
            spec = ",".join(map(str, others))
            return (["numactl", f"--interleave={spec}"], f"interleave={spec}", None)
        return (["numactl", "--interleave=all"], "interleave=all", None)
    elif len(node_ids) > 1 and has_numactl:
        return (["numactl", "--interleave=all"], "interleave=all", None)
    return ([], "default", None)


def stage_to_shm(datasets, impls_used, need_test_eval, gpu_numa_node=None, membind=None,
                 shm_root=Path("/dev/shm"), max_shm_fraction=0.20,
                 max_test_copy_bytes=2 << 30):
    """Stage only the active datasets' required files into /dev/shm/dt-<job>-<pid>-XXXXXX/.

    For prefix_of datasets (e.g. chess_10m, ecbdl_15m, sorel_4m), copies only the exact
    n_train prefix bytes of the parent's .f32 and .y.i32 files. Huge test sets (> 2 GiB)
    are symlinked to NFS since test evaluation is untimed and cached after rep 0.
    Uses numactl --interleave=all on CPU nodes and pins to the non-GPU NUMA node(s) on
    GPU nodes so the GPU's NUMA node keeps ~100% of its free RAM. Drops the NFS source
    from page cache as it copies.

    Returns a metadata dict with keys: staged (bool), reason (if not staged), dir (Path
    as str), bytes, files, symlinks, numa_policy, numa_cmd, stage_seconds,
    numa_mem_free_after_kb.
    """
    nfs_root = DATA
    if not shm_root.is_dir():
        return {"staged": False, "reason": f"{shm_root} is not available"}

    copies = {}    # rel_str -> (src_path, nbytes)
    symlinks = {}  # rel_str -> resolved_src_path

    def add_copy(path, nbytes=None):
        src = Path(path)
        if not src.exists():
            return
        size = src.stat().st_size
        want = size if nbytes is None else int(nbytes)
        if want > size:
            raise ValueError(f"{src}: requested {want} bytes, file has only {size}")
        rel = str(src.relative_to(nfs_root))
        symlinks.pop(rel, None)
        prev = copies.get(rel)
        if prev is None or want > prev[1]:
            copies[rel] = (src, want)

    def add_symlink(path):
        src = Path(path)
        if not src.exists():
            return
        rel = str(src.relative_to(nfs_root))
        if rel not in copies:
            symlinks[rel] = src.resolve()

    for ds in datasets:
        mp = meta_path(ds)
        if mp is None:
            raise FileNotFoundError(f"{ds}: not prepared")
        add_copy(mp)
        m = meta(ds)
        cur = m
        seen = {ds}
        while "prefix_of" in cur:
            parent = cur["prefix_of"]
            if parent in seen:
                break
            seen.add(parent)
            pmp = meta_path(parent)
            if pmp is not None:
                add_copy(pmp)
            cur = meta(parent)

        t_stem = stem(ds, "train")
        f32 = Path(f"{t_stem}.f32")
        yi32 = Path(f"{t_stem}.y.i32")
        if "prefix_of" in m:
            add_copy(f32, 4 * len(m["features"]) * m["n_train"])
            add_copy(yi32, 4 * m["n_train"])
        else:
            add_copy(f32)
            add_copy(yi32)

        if m["n_test"] > 0 and (need_test_eval or ds == BASELINE):
            ts_stem = stem(ds, "test")
            tf32 = Path(f"{ts_stem}.f32")
            ty = Path(f"{ts_stem}.y.i32")
            if tf32.exists() and ty.exists():
                if tf32.stat().st_size <= max_test_copy_bytes:
                    add_copy(tf32)
                    add_copy(ty)
                else:
                    add_symlink(tf32)
                    add_symlink(ty)

        if "yadt" in impls_used and "prefix_of" not in m:
            y_dir = folder(ds)
            for name in ("yadt.names", "train.yadt.csv"):
                add_copy(y_dir / name)
            if m["n_test"] > 0 and (need_test_eval or ds == BASELINE):
                tyadt = y_dir / "test.yadt.csv"
                if tyadt.exists():
                    if tyadt.stat().st_size <= max_test_copy_bytes:
                        add_copy(tyadt)
                    else:
                        add_symlink(tyadt)

    total_bytes = sum(n for _, n in copies.values())
    shm_free = shutil.disk_usage(shm_root).free
    numa_free = numa_mem_free_kb()
    if numa_free:
        total_ram_free = sum(numa_free.values()) * 1024
    else:
        meminfo = Path("/proc/meminfo").read_text() if Path("/proc/meminfo").exists() else ""
        match = re.search(r"MemAvailable:\s+(\d+)", meminfo) or re.search(r"MemFree:\s+(\d+)", meminfo)
        total_ram_free = int(match.group(1)) * 1024 if match else 0

    if total_bytes > max_shm_fraction * shm_free:
        return {
            "staged": False,
            "bytes": total_bytes,
            "reason": (f"staged size {total_bytes / 2**30:.2f} GiB exceeds "
                       f"{int(max_shm_fraction * 100)}% of free {shm_root} "
                       f"({shm_free / 2**30:.1f} GiB)"),
        }
    if total_ram_free > 0:
        if total_ram_free >= 64 << 30:
            min_headroom = max(32 << 30, int(3.5 * total_bytes))
            if total_ram_free - total_bytes < min_headroom or total_bytes > 0.15 * total_ram_free:
                return {
                    "staged": False,
                    "bytes": total_bytes,
                    "reason": (f"staged size {total_bytes / 2**30:.2f} GiB leaves insufficient "
                               f"RAM headroom (free RAM {total_ram_free / 2**30:.1f} GiB)"),
                }
        elif total_bytes > 0.20 * total_ram_free:
            return {
                "staged": False,
                "bytes": total_bytes,
                "reason": (f"staged size {total_bytes / 2**30:.2f} GiB exceeds 20% of free RAM "
                           f"({total_ram_free / 2**30:.1f} GiB)"),
            }

    numa_cmd, numa_policy, numa_err = staging_numa_policy(
        gpu_numa_node=gpu_numa_node, membind=membind,
        needed_bytes=total_bytes, numa_free=numa_free,
    )
    if numa_err:
        return {"staged": False, "bytes": total_bytes, "reason": numa_err}

    job_tag = os.environ.get("SLURM_JOB_ID") or "local"
    start = time.perf_counter()
    # Two attempts: systemd-logind (RemoveIPC=yes) deletes all of the user's
    # /dev/shm files when the user's last login session ends, and Slurm's PAM
    # session at job start ends ~10 s later (UserStopDelaySec), so a copy that
    # starts right away can lose its first files (hopper job 399).
    for attempt in (1, 2):
        shm_dir = Path(tempfile.mkdtemp(prefix=f"dt-{job_tag}-{os.getpid()}-", dir=str(shm_root)))
        manifest = {
            "copies": [[str(src), str(shm_dir / rel), nbytes]
                       for rel, (src, nbytes) in sorted(copies.items())],
            "symlinks": [[str(target), str(shm_dir / rel)]
                         for rel, target in sorted(symlinks.items())],
        }
        try:
            proc = subprocess.run(
                numa_cmd + [sys.executable, "-c", _SHM_COPY_SCRIPT],
                input=json.dumps(manifest), text=True, capture_output=True, check=False,
            )
            if proc.returncode != 0:
                shutil.rmtree(shm_dir, ignore_errors=True)
                err = (proc.stderr or proc.stdout).strip()[-500:]
                return {"staged": False, "bytes": total_bytes, "reason": f"copy failed: {err}"}
        except BaseException:
            shutil.rmtree(shm_dir, ignore_errors=True)
            raise
        missing = staged_files_missing({"dir": str(shm_dir), "manifest": manifest})
        if not missing:
            break
        shutil.rmtree(shm_dir, ignore_errors=True)
        if attempt == 2:
            return {"staged": False, "bytes": total_bytes,
                    "reason": f"staged files vanished twice (e.g. {missing[0]})"}
        time.sleep(15)

    return {
        "staged": True,
        "dir": str(shm_dir),
        "manifest": manifest,
        "attempts": attempt,
        "bytes": total_bytes,
        "files": len(copies),
        "symlinks": len(symlinks),
        "symlink_targets": sorted(str(t) for t in symlinks.values()),
        "numa_policy": numa_policy,
        "numa_cmd": numa_cmd,
        "stage_seconds": round(time.perf_counter() - start, 3),
        "numa_mem_free_after_kb": numa_mem_free_kb(),
    }


def staged_files_missing(shm_info):
    """The staged files (stage_to_shm's result) that are gone or short: empty if
    every copy and symlink is still in place."""
    manifest = shm_info.get("manifest") or {}
    missing = []
    for _, dst, nbytes in manifest.get("copies", []):
        try:
            if os.stat(dst).st_size != nbytes:
                missing.append(dst)
        except OSError:
            missing.append(dst)
    for _, link in manifest.get("symlinks", []):
        if not os.path.lexists(link):
            missing.append(link)
    return missing


# ------------------------------------------------------------------ ./tree dumps

def parse_tree_dump(path, features, classes):
    """./tree --dump -> flat preorder arrays (feature, threshold, value, left, right);
    leaves have feature -1. features, classes: the names train.csv uses (csv_names)."""
    import re
    node_re = re.compile(r"^\s*\w+ \[n=\d+\]: (.*)$")
    feature_index = {name: j for j, name in enumerate(features)}
    class_index = {name: k for k, name in enumerate(classes)}
    feature, threshold, value = [], [], []
    for line in open(path):
        match = node_re.match(line)
        if not match:
            continue
        body = match.group(1)
        if body.startswith("Leaf -> "):
            feature.append(-1)
            threshold.append(0.0)
            value.append(class_index[body[len("Leaf -> "):]])
        else:
            # The names as ./tree read them from the header: Arrow quotes f<i>.
            name, cut = re.match(r"if (\S+) <= (\S+)$", body).groups()
            feature.append(feature_index[name.strip('"')])
            threshold.append(float(cut))
            value.append(-1)
    feature = np.array(feature)
    count = len(feature)
    size = np.ones(count, dtype=np.int64)
    left = np.full(count, -1)
    right = np.full(count, -1)
    # Preorder: the left child follows its parent, the right child follows the
    # left subtree; one backwards pass gives subtree sizes.
    for node in range(count - 1, -1, -1):
        if feature[node] >= 0:
            left[node] = node + 1
            right[node] = node + 1 + size[node + 1]
            size[node] = 1 + size[left[node]] + size[right[node]]
    return feature, np.array(threshold), np.array(value), left, right


def predict_tree(tree, X):
    feature, threshold, value, left, right = tree
    node = np.zeros(len(X), dtype=np.int64)
    active = np.arange(len(X))
    while len(active):
        f = feature[node[active]]
        inner = f >= 0
        active = active[inner]
        if not len(active):
            break
        current = node[active]
        goes_left = X[active, f[inner]].astype(np.float64) <= threshold[current]
        node[active] = np.where(goes_left, left[current], right[current])
    return value[node]


# ------------------------------------------------------------------ hardware

def _cpu_list_count(text):
    count = 0
    for part in (text or "").split(","):
        if "-" in part:
            first, last = map(int, part.split("-"))
            count += last - first + 1
        elif part:
            count += 1
    return count


def hardware(machine):
    """machine.json of a run -> short descriptions: {"cpu", "ram", "gpu"} (gpu
    None when the run recorded none), e.g. "Intel Core i7-14700KF, 8P + 12E
    cores, 28 threads" and "32 GiB DDR4-3200 (2 × 16 GiB)"."""
    import re
    model = re.search(r"Model name:\s+(.*)", machine.get("lscpu", ""))
    model = re.sub(r"\(R\)|\(TM\)|\d+th Gen |\s+CPU.*|\s+\d+-Core Processor", "",
                   model.group(1)).strip() \
        if model else "unknown CPU"
    if model.startswith("INTEL "):  # "INTEL XEON GOLD 6542Y" -> "Intel Xeon Gold 6542Y"
        model = " ".join(w.capitalize() if w.isalpha() else w for w in model.split())
    p_logical = _cpu_list_count(machine.get("p_cores"))
    e_cores = _cpu_list_count(machine.get("e_cores"))
    sockets = re.search(r"Socket\(s\):\s+(\d+)", machine.get("lscpu", ""))
    per_socket = re.search(r"Core\(s\) per socket:\s+(\d+)", machine.get("lscpu", ""))
    if p_logical:
        p_cores = p_logical // 2 if machine.get("smt_active") == "1" else p_logical
        cores = f"{p_cores}P + {e_cores}E cores, "
    elif sockets and per_socket and int(sockets.group(1)) > 1:
        model = f"{sockets.group(1)}× {model}"
        cores = f"{sockets.group(1)} × {per_socket.group(1)} cores, "
    else:
        cores = ""
    cpu = f"{model}, {cores}{machine.get('logical_cpus')} threads"
    total = f"{machine['mem_total_kb'] / 2**20:.0f} GiB" if machine.get("mem_total_kb") else "?"
    modules = machine.get("ram_modules") or []
    if modules:
        kinds = sorted({(m["type"], m["mts"]) for m in modules})
        sizes = sorted({m["bytes"] for m in modules})
        kind = ", ".join(f"{t}-{mts}" for t, mts in kinds)
        layout = (f" ({len(modules)} × {sizes[0] / 2**30:.0f} GiB)" if len(sizes) == 1 else "")
        ram = f"{sum(m['bytes'] for m in modules) / 2**30:.0f} GiB {kind}{layout}"
        if sum(m["bytes"] for m in modules) < machine.get("mem_total_kb", 0) * 1024:
            # Fewer modules than the memory the kernel has: udev's DMI list is cut
            # short on boards with many slots (e.g. 24), so give the kernel's total.
            ram = f"{total} {kind}"
    else:
        ram = f"{total} RAM"
    gpu = (machine.get("versions") or {}).get("gpu") or ""
    if gpu and not gpu.startswith("unavailable"):
        fields = [f.strip() for f in gpu.splitlines()[0].split(",")]
        mib = re.match(r"(\d+)", fields[1]) if len(fields) > 1 else None
        vram = f", {round(int(mib.group(1)) / 1024)} GB VRAM" if mib else ""
        gpu = fields[0].replace("NVIDIA GeForce ", "NVIDIA ") + vram
    else:
        gpu = None
    return {"cpu": cpu, "ram": ram, "gpu": gpu}


def gpu_peak(row):
    """A run's peak GPU memory in bytes above idle: inside its training window
    (gpu_peak_train_bytes, run.py since the continuous timer) if recorded, else
    over the whole process (gpu_peak_bytes: evaluation and exit included)."""
    train = row.get("gpu_peak_train_bytes")
    return train if train is not None else row.get("gpu_peak_bytes")


def failure(row):
    """A failed run's reason, short enough for a chart label."""
    error = row.get("error") or ""
    if row["status"] == "timeout":
        return "timeout"
    if "OutOfMemoryError" in error:
        return "out of memory (Java heap)"
    if row["status"] == "error" and not error and row.get("peak_rss_bytes"):
        # no output at all: killed by a signal, on these nodes the kernel's OOM killer
        return f"killed at {int(row['peak_rss_bytes']) / 2**30:,.0f} GiB RAM (out of memory)"
    return row["status"]


def hardware_line(machine, gpu_used):
    """One line for a chart: "CPU ... · RAM ... · GPU ..." (or "no GPU used")."""
    info = hardware(machine)
    gpu = f"GPU {info['gpu']}" if gpu_used and info["gpu"] else "no GPU used"
    return f"CPU {info['cpu']}  ·  RAM {info['ram']}  ·  {gpu}"


# ---------------------------------------------------------------- out of date
#
# The final protocol (BENCHMARK-CHANGES.MD) starts at these commits. A result
# from an older build is out of date: every chart draws it faded and labelled
# as a placeholder until the rerun replaces it, and the label goes away by
# itself once the chart is redrawn from the new results. GPU runs (hopper,
# ampere): one GPU timing rule, an 80 GB GPU, hand-off buffers only for
# --hybrid, and ./tree without --gpu-startup (only the CUDA context untimed,
# 17d8b2f3; cuML and XGBoost since 78835ff2: ./tree's staging in their uploader,
# 52-58 ms of set-up before, and XGBoost's default histogram cache on MNIST8M). ./tree but
# --baseline since 38f78b59 (faster split search and presort,
# docs/experiments/2026-12-presorted-joined.md): every timing changed, no tree did. Every
# other run (the CPU libraries; the CPU backends on the GPU nodes): the final harness
# (03c4e2d2; on the GPU nodes 17d8b2f3). A run on
# dell1 is out of date too: the paper's dell is a 512 GB node (dell2-4, 8 of 16
# memory channels); dell1 has 1 TB and every channel, 1.8x the bandwidth.
FINAL_SINCE = {"cpu": "38f78b59", "cpulibs": "03c4e2d2", "gpuhost": "17d8b2f3", "gpu": "38f78b59", "gpulibs": "78835ff2"}
# ./tree's GPU backends, as results (run.py) and power jobs (analyze.py) name them
GPU_TREE_IMPLS = ("tree_cuda", "tree_gpu_only", "cuda", "gpuonly")
GPU_LIBRARIES = ("cuml", "xgboost")
CPU_LIBRARIES = ("sklearn", "rpart", "j48", "yadt", "xgb_cpu")
FIXED_GPU = {"hopper": "2", "ampere": "0"}  # each GPU node's GPU (job.sh); another one is out of date
GPU_HOSTS = ("hopper", "ampere")
RETIRED_HOSTS = ("dell1",)
# --baseline's code (simple_grower.cpp) has not changed since 2026-11-02 (38f78b59's tie rule
# in split_rules.cpp is one comparison per feature and node):
# its runs from then on (some recorded without a commit) are current, except on dell1.
SIMPLE_SINCE = "2026-11-02"
OUT_OF_DATE_NOTE = (f"faded, ⚠ out of date: measured before the final protocol (./tree's --gpu/--hybrid runs before {FINAL_SINCE['gpu']}, other runs on the GPU nodes before {FINAL_SINCE['gpuhost']}, cuML/XGBoost before {FINAL_SINCE['gpulibs']}, "
                    f"./tree's CPU runs before {FINAL_SINCE['cpu']}, other CPU tools' before {FINAL_SINCE['cpulibs']}, --baseline's code unchanged since {SIMPLE_SINCE}) or on dell1 (1 TB; the final dell is a 512 GB node); "
                    "a placeholder until the rerun")


@functools.lru_cache(maxsize=None)
def _built_on(commit, base):
    return subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", base, commit],
                          capture_output=True).returncode == 0


def out_of_date(commit, host, impl=None, gpu_index=None):
    """True if a result of this build (a commit, `git describe` or not) on this host is from
    before the final protocol, from a retired host (dell1) or another GPU than the
    node's fixed one, built from uncommitted code (-dirty), or its build is unknown."""
    commit = (commit or "").strip()
    if commit.endswith("-dirty"):  # built from uncommitted code: not reproducible
        return True
    commit = commit.rsplit("-g", 1)[-1] if "-g" in commit else commit
    node = (host or "").split(".")[0]
    if node in RETIRED_HOSTS:
        return True
    if node in FIXED_GPU and gpu_index not in (None, "") and str(gpu_index) != FIXED_GPU[node]:
        return True
    if impl == "tree_simple":  # its code is unchanged since SIMPLE_SINCE: older runs stand
        return False
    kind = (("cpulibs" if impl in CPU_LIBRARIES else "cpu") if node not in GPU_HOSTS
            else "gpulibs" if impl in GPU_LIBRARIES
            else "gpu" if impl in GPU_TREE_IMPLS else "gpuhost")  # impl unknown: the older rule
    return not commit or not _built_on(commit, FINAL_SINCE[kind])


def rows_out_of_date(rows, machine=None):
    """True if any of a bar's rows is out of date: each row's commit and host, else its
    machine.json's (a run folder's: versions.tree_git and host; gpubench's: commit and host)."""
    machine = machine or {}
    commit = (machine.get("versions") or {}).get("tree_git") or machine.get("commit")
    host = machine.get("host")
    gpu = machine.get("gpu_index")
    rows = list(rows)
    if not rows:
        return out_of_date(commit, host, gpu_index=gpu)
    return any(out_of_date(r.get("commit") or commit, r.get("host") or host, r.get("impl"),
                           r.get("gpu_index", gpu)) for r in rows)


def summary_rows(folder):
    """The run rows behind a run folder's summary.csv, for rows_out_of_date: a folder where some
    cases were measured again (merge_runs.py --replace) holds several builds, and its
    machine.json names only the first."""
    f = Path(folder) / "results.jsonl"
    return [r for r in map(json.loads, open(f)) if r.get("kind") == "run"] if f.exists() else []


def power_job_out_of_date(folder):
    """Whether a power job's results in use are out of date (its machine.txt's commit and host);
    None if none is used: every backend is in the folder's superseded.txt."""
    folder = Path(folder)
    gone = folder / "superseded.txt"
    used = ({f.name.split("-")[1] for f in (folder / "out").glob("rep*-*-*.txt")}
            - set(gone.read_text().split() if gone.exists() else ()))
    if not used:
        return None
    machine = (folder / "machine.txt").read_text()
    commit = re.search(r"^commit (\S+)", machine, re.M)
    host = re.search(r"^job \S+ on ([^\s,]+)", machine, re.M)
    impls = {"simple": "tree_simple", "gpuonly": "gpuonly", "cuda": "cuda"}
    return any(out_of_date(commit and commit.group(1), host and host.group(1), impls.get(i)) for i in used)
