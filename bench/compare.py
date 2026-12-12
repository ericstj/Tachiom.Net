"""Deterministic shared inputs, exact MaxSim truth, and matched-run aggregation."""
import hashlib
import json
import os
import pathlib
import platform
import struct
import sys

import numpy as np


TIERS = [("small", 128, 16, 32, 3), ("medium", 512, 32, 64, 4), ("large", 2048, 64, 128, 6)]


def prepare(folder):
    folder.mkdir(parents=True, exist_ok=True)
    metadata = {"seed": 20261211, "queries": 64, "k": 10, "tiers": [], "numpy": np.__version__}
    for number, (name, docs, dim, clusters, q_tokens) in enumerate(TIERS):
        rng = np.random.default_rng(20261211 + number)
        lengths = (4 + np.arange(docs) % 9).astype("<i4")
        starts = np.concatenate(([0], np.cumsum(lengths)))
        n = int(starts[-1])
        coarse = rng.standard_normal((clusters, dim)).astype(np.float32)
        coarse /= np.linalg.norm(coarse, axis=1, keepdims=True)
        coarse = coarse.astype(np.float16).astype("<f4")
        pq = (rng.standard_normal((4, 256, dim // 4)) * 0.06).astype("<f4")
        assignments = np.empty(n, dtype="<i4")
        vectors = np.empty((n, dim), dtype="<f4")
        for doc in range(docs):
            for row in range(int(starts[doc]), int(starts[doc + 1])):
                c = doc % clusters if rng.random() < 0.7 else int(rng.integers(clusters))
                assignments[row] = c
                residual = np.concatenate([pq[m, rng.integers(256)] for m in range(4)])
                vectors[row] = coarse[c] + residual
        vectors = vectors.astype(np.float16).astype("<f4")
        queries = np.empty((64, q_tokens, dim), dtype="<f4")
        truth = []
        for q in range(64):
            doc = int(rng.integers(docs))
            rows = starts[doc] + np.arange(q_tokens) % lengths[doc]
            queries[q] = vectors[rows] + rng.normal(0, 0.003, (q_tokens, dim)).astype(np.float32)
            # optimize=False keeps this deterministic scalar reduction off threaded BLAS.
            dots = np.einsum("nd,qd->qn", vectors, queries[q], optimize=False)
            scores = np.array([dots[:, starts[d]:starts[d + 1]].max(axis=1).sum(dtype=np.float32)
                               for d in range(docs)])
            truth.append(np.lexsort((np.arange(docs), -scores))[:10].tolist())
        path = folder / f"{name}.bin"
        with path.open("wb") as stream:
            stream.write(struct.pack("<6I", 0x31425454, dim, docs, clusters, 64, q_tokens))
            for array in [lengths, vectors, coarse, assignments, pq, queries]:
                stream.write(array.tobytes())
        (folder / f"{name}.truth.json").write_text(json.dumps(truth), encoding="utf-8")
        metadata["tiers"].append(dict(name=name, documents=docs, dimension=dim, coarse_centroids=clusters,
                                      tokens=n, query_tokens=q_tokens, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (folder / "inputs.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def summarize(folder, output):
    inputs = json.loads((folder / "inputs.json").read_text())
    rows = []
    quality = []
    for tier in inputs["tiers"]:
        name = tier["name"]
        truth = json.loads((folder / f"{name}.truth.json").read_text())
        managed = json.loads((output / f"{name}-managed.json").read_text())
        native = json.loads((output / f"{name}-native.json").read_text())
        baseline_path = output / f"{name}-baseline.json"
        baseline = json.loads(baseline_path.read_text()) if baseline_path.exists() else None
        original_path = output / f"{name}-original.json"
        original = json.loads(original_path.read_text()) if original_path.exists() else None
        assert managed["processor_count"] == managed["training_workers"] == native["training_workers"] == 1
        for left, right in zip(managed["modes"], native["modes"]):
            assert left["mode"] == right["mode"]
            overlap = sum(len(set(a) & set(b)) for a, b in zip(left["ids"], right["ids"])) / (64 * 10)
            implementations = [("managed", left), ("native", right)]
            if baseline:
                before = next(mode for mode in baseline["modes"] if mode["mode"] == left["mode"])
                same_ids = before["ids"] == left["ids"]
                same_scores = before["scores"] == left["scores"]
                quality.append(dict(tier=name, mode=left["mode"], same_ranked_ids=same_ids,
                                    same_scores=same_scores))
                assert same_ids and same_scores, f"Before/after quality changed: {name}/{left['mode']}"
                implementations.append(("baseline", before))
            if original:
                before = next(mode for mode in original["modes"] if mode["mode"] == left["mode"])
                same_ids = before["ids"] == left["ids"]
                same_scores = before["scores"] == left["scores"]
                quality.append(dict(tier=name, mode=left["mode"], baseline="original",
                                    same_ranked_ids=same_ids, same_scores=same_scores))
                assert same_ids and same_scores, f"Original/after quality changed: {name}/{left['mode']}"
                implementations.append(("original", before))
            for implementation, data in implementations:
                times = np.asarray(data["query_us"])
                assert len(times) == 320 and len(data["build_ms"]) == len(data["load_ms"]) == 3
                recall = sum(len(set(a) & set(b)) for a, b in zip(data["ids"], truth)) / (64 * 10)
                row = dict(tier=name, mode=data["mode"], implementation=implementation,
                           build_median_ms=float(np.median(data["build_ms"])),
                           load_median_ms=float(np.median(data["load_ms"])),
                           query_median_us=float(np.median(times)), query_p95_us=float(np.percentile(times, 95)),
                           timed_calls_per_second=float(1e6 / times.mean()), recall_at_10=recall,
                           cross_implementation_overlap_at_10=overlap, index_bytes=data["index_bytes"])
                if "allocated_bytes" in data:
                    row["managed_allocated_bytes_per_query"] = data["allocated_bytes"] / len(times)
                rows.append(row)
    hardware = json.loads((output / "hardware.json").read_text(encoding="utf-8-sig"))
    report = dict(hardware=hardware, platform=platform.platform(),
                  tachiom_commit="61e52e13a4545b003eed02886b38bf58bdfd422b",
                  kannolo_commit="8757ca3a0b9f739c993629f1c3849d15388144fa", inputs=inputs,
                  threads=1, repetitions=dict(build=3, load=3, query_sweeps=5, queries_per_sweep=64),
                  managed_isa={k: managed.get(k) for k in ["vector_float_width", "avx2", "avx512f"]},
                  before_after_quality=quality,
                  environment={k: os.environ.get(k) for k in ["RAYON_NUM_THREADS", "DOTNET_PROCESSOR_COUNT", "DOTNET_TieredCompilation", "RUSTFLAGS"]}, results=rows)
    (output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for row in rows:
        print(f"{row['tier']:6} {row['mode']:12} {row['implementation']:7} build={row['build_median_ms']:.3f}ms "
              f"query={row['query_median_us']:.3f}/{row['query_p95_us']:.3f}us median/p95 "
              f"recall@10={row['recall_at_10']:.4f} bytes={row['index_bytes']}")


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(pathlib.Path(sys.argv[2]))
    else:
        summarize(pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]))
