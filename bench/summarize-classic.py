"""Fixed-order classic-search consumer probe; all process/build samples retained."""
import json
import pathlib
import statistics
import sys

folder = pathlib.Path(sys.argv[1])
order = json.loads((folder / "order.json").read_text())["order"]
observations = []
reference = {}
for i, implementation in enumerate(order):
    report = json.loads((folder / f"{i}-{implementation}.json").read_text())
    for result in report["results"]:
        case = result["tier"] + "/" + result["mode"]
        checks = result["graphChecks"]["graph_checks"]
        assert checks, f"No graph checks: {i}/{case}"
        if case in reference:
            assert checks == reference[case], f"Serialized graph changed: {i}/{case}"
        else:
            reference[case] = checks
        samples = [sample["measurement"]["operations"] for sample in result["samples"]]
        for sample in samples:
            total = sample["build.total"]
            search = sample.get("assignment.search", {})
            if result["mode"] == "trained-ann":
                assert search["calls"] == 40950
            observations.append(dict(process=i, implementation=implementation, case=case,
                                     build_ms=total["elapsed_ms"], build_bytes=total["allocated_bytes"],
                                     search_ms=search.get("elapsed_ms", 0),
                                     search_bytes=search.get("allocated_bytes", 0)))
summary = []
for case in reference:
    for implementation in ["growth", "classic"]:
        selected = [r for r in observations if r["case"] == case and r["implementation"] == implementation]
        process_medians = [
            statistics.median(r["search_ms"] for r in selected if r["process"] == p)
            for p in sorted(set(r["process"] for r in selected))]
        summary.append(dict(case=case, implementation=implementation, samples=len(selected),
                            build_median_ms=statistics.median(r["build_ms"] for r in selected),
                            build_median_bytes=statistics.median(r["build_bytes"] for r in selected),
                            search_median_ms=statistics.median(r["search_ms"] for r in selected),
                            search_median_bytes=statistics.median(r["search_bytes"] for r in selected),
                            search_allocated_bytes_per_call=statistics.median(r["search_bytes"] for r in selected) / 40950 if case.endswith("trained-ann") else 0,
                            search_process_medians_ms=process_medians))
text = json.dumps(dict(order=order, graph_checks=reference, graph_checks_equal=True,
                       results=summary, observations=observations), indent=2)
(folder / "summary.json").write_text(text, encoding="utf-8")
print(json.dumps(summary, indent=2))
