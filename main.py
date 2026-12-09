#!/usr/bin/env python3
"""Shortest Path Blitz solver.

Reads one case from /input/<id>.in and writes answers to
/output/<id>.out. Queries are grouped by source, so each distinct
source costs one Dijkstra run, stopped as soon as every target asked
from that source has been settled. Distances live in one reused array
guarded by a per-run stamp, so hundreds of sources on small graphs do
not each allocate a fresh distance list. All arithmetic is exact
Python integer arithmetic, so answers past 2**53 stay exact.
Standard library only, deterministic, no network.
"""

import os
import sys
from heapq import heappop, heappush

INF = 1 << 62


def solve(data):
    """Return the answer lines for one case given as raw bytes."""
    numbers = list(map(int, data.split()))
    if not numbers:
        return []
    node_count, edge_count, query_count = numbers[0], numbers[1], numbers[2]
    pos = 3
    adjacency = [[] for _ in range(node_count)]
    for _ in range(edge_count):
        u = numbers[pos]
        v = numbers[pos + 1]
        w = numbers[pos + 2]
        pos += 3
        if u != v:  # a self-loop can never shorten a path
            adjacency[u].append((v, w))
    # Group query indexes by source; remember each source's targets.
    by_source = {}
    for index in range(query_count):
        s = numbers[pos]
        t = numbers[pos + 1]
        pos += 2
        entry = by_source.get(s)
        if entry is None:
            by_source[s] = entry = ([], set())
        entry[0].append((t, index))
        entry[1].add(t)
    answers = [-1] * query_count
    dist = [INF] * node_count
    stamp = [0] * node_count
    run = 0
    push = heappush
    pop = heappop
    for source, (queries, targets) in by_source.items():
        run += 1
        remaining = len(targets)
        dist[source] = 0
        stamp[source] = run
        heap = [(0, source)]
        while heap:
            d, u = pop(heap)
            if d != dist[u] or stamp[u] != run:
                continue
            if u in targets:
                remaining -= 1
                if remaining == 0:
                    break
            for v, w in adjacency[u]:
                nd = d + w
                if stamp[v] != run or nd < dist[v]:
                    stamp[v] = run
                    dist[v] = nd
                    push(heap, (nd, v))
        for t, index in queries:
            if stamp[t] == run and dist[t] != INF:
                answers[index] = dist[t]
    return answers


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = []
    if os.path.isdir(in_dir):
        names = sorted(name for name in os.listdir(in_dir) if name.endswith(".in"))
    if not names:
        # Local sample mode only; in grading /input always holds the case.
        answers = solve(sys.stdin.buffer.read())
        sys.stdout.write("".join(f"{value}\n" for value in answers))
        return
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        with open(os.path.join(in_dir, name), "rb") as handle:
            answers = solve(handle.read())
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="ascii") as handle:
            handle.write("".join(f"{value}\n" for value in answers))


if __name__ == "__main__":
    main()
