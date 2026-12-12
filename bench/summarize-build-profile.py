"""Summarize nested call-site measurements without summing overlapping scopes."""
import json
import pathlib
import statistics
import sys

folder = pathlib.Path(sys.argv[1])
rows = []
for label in ["before", "after"]:
    report = json.loads((folder / f"{label}.json").read_text())
    for result in report["results"]:
        samples = [sample["measurement"]["operations"] for sample in result["samples"]]
        median = statistics.median
        def metric(name, field):
            return median(sample.get(name, {}).get(field, 0) for sample in samples)
        graph_names = [name for name in samples[0] if name.endswith(".graph.build")]
        graph_ms = [sum(sample[name]["elapsed_ms"] for name in graph_names) for sample in samples]
        graph_bytes = [sum(sample[name]["allocated_bytes"] for name in graph_names) for sample in samples]
        search_ms = [sample.get("assignment.search", {}).get("elapsed_ms", 0) for sample in samples]
        search_bytes = [sample.get("assignment.search", {}).get("allocated_bytes", 0) for sample in samples]
        total_ms = [sample["build.total"]["elapsed_ms"] for sample in samples]
        total_bytes = [sample["build.total"]["allocated_bytes"] for sample in samples]
        rows.append(dict(label=label, tier=result["tier"], mode=result["mode"],
                         graphs=result["samples"][0]["measurement"]["graphs"],
                         total_ms=median(total_ms), total_allocated_bytes=median(total_bytes),
                         graph_build_ms=median(graph_ms), graph_allocated_bytes=median(graph_bytes),
                         graph_time_percent=median(100*g/t for g, t in zip(graph_ms, total_ms)),
                         graph_allocation_percent=median(100*g/t for g, t in zip(graph_bytes, total_bytes)),
                         assignment_add_calls=metric("assignment.graph.add", "calls"),
                         routing_add_calls=metric("routing.graph.add", "calls"),
                         assignment_add_ms=metric("assignment.graph.add", "elapsed_ms"),
                         routing_add_ms=metric("routing.graph.add", "elapsed_ms"),
                         assignment_add_allocated_bytes=metric("assignment.graph.add", "allocated_bytes"),
                         routing_add_allocated_bytes=metric("routing.graph.add", "allocated_bytes"),
                         assignment_search_calls=metric("assignment.search", "calls"),
                         assignment_search_ms=median(search_ms),
                         assignment_search_allocated_bytes=median(search_bytes),
                         assignment_search_time_percent=median(100*s/t for s, t in zip(search_ms, total_ms)),
                         assignment_search_allocation_percent=median(100*s/t for s, t in zip(search_bytes, total_bytes)),
                         max_add_allocated_bytes=max(sample[name]["max_call_allocated_bytes"]
                                                     for sample in samples for name in sample if name.endswith(".graph.add"))))
        expected = (0, 32, 0) if result["mode"] == "pretrained" else (512, 128, 40950)
        for sample in samples:
            actual = tuple(sample.get(name, {}).get("calls", 0) for name in
                           ["assignment.graph.add", "routing.graph.add", "assignment.search"])
            assert actual == expected, (label, actual, expected)
text = json.dumps(dict(instrumentation="call-site elapsed/current-thread allocations; nested graph scopes inclusive",
                       results=rows), indent=2)
(folder / "summary.json").write_text(text, encoding="utf-8")
print(text)
