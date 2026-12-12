"""Summarize EventPipe Speedscope samples; timings are profiling, not benchmarks."""
import collections
import json
import pathlib
import sys


def summarize(path):
    trace = json.loads(path.read_text(encoding="utf-8-sig"))
    frames = [frame["name"] for frame in trace["shared"]["frames"]]
    inclusive = collections.Counter()
    leaf = collections.Counter()
    total = 0.0
    for profile in trace["profiles"]:
        factor = {"seconds": 1000, "milliseconds": 1, "microseconds": .001,
                  "nanoseconds": .000001}[profile["unit"]]

        def add(stack, weight):
            nonlocal total
            milliseconds = weight * factor
            if stack:
                total += milliseconds
                real = [frame for frame in stack if frames[frame] not in ("CPU_TIME", "UNMANAGED_CODE_TIME")]
                if real:
                    leaf[frames[real[-1]]] += milliseconds
                for frame in set(stack):
                    inclusive[frames[frame]] += milliseconds

        if profile["type"] == "sampled":
            for stack, weight in zip(profile["samples"], profile["weights"]):
                add(stack, weight)
        else:
            stack = []
            previous = profile["startValue"]
            for event in profile["events"]:
                add(stack, event["at"] - previous)
                previous = event["at"]
                if event["type"] == "O":
                    stack.append(event["frame"])
                else:
                    assert stack.pop() == event["frame"]
            add(stack, profile["endValue"] - previous)
    relevant = [(name, value) for name, value in inclusive.most_common()
                if "TachiomNet." in name or "HnswNet." in name]
    return dict(sampled_thread_ms=total,
                inclusive_ms=dict(relevant[:45]), self_ms=dict(leaf.most_common(30)))


result = summarize(pathlib.Path(sys.argv[1]))
text = json.dumps(result, indent=2)
if len(sys.argv) > 2:
    pathlib.Path(sys.argv[2]).write_text(text, encoding="utf-8")
print(text)
