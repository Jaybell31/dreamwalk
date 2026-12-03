#!/usr/bin/env python3
"""Exact k=10 destroy/recreate search for Dudeney's n=75 no-three-in-line problem.

The source object is configuration 1 of the public n=76 rotational archive.
We crop x=75 and y=75 to obtain a checked 148-point 75x75 incumbent.
The model asks whether a 150-point solution exists at exact exchange radius
10 removals / 12 additions from that incumbent.

Base constraints are exact cardinality, exactly two selected points per row
and column, and all old-pair blocker implications. Full no-three-in-line
constraints are added lazily as exact at-most-two constraints on every bad
geometric line returned by the SAT solver. A reported SAT result is checked
by two independent integer verifiers before publication.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import time
from typing import Iterable

from pysat.card import CardEnc, EncType
from pysat.formula import CNF, IDPool
try:
    from pysat.solvers import Cadical195 as SolverClass
    SOLVER_NAME = "Cadical195"
except ImportError:
    from pysat.solvers import Glucose42 as SolverClass
    SOLVER_NAME = "Glucose42"

N = 75
K = 10
TARGET = 150
ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz#$%&@?!()[]<>{}=*+|-/~^_:;,."
ENCODING = "obgOoUWblJogsLxKkpzMZKjqzIVxy8BDk6DMeh$Q[&!5(w@BV8>14muQd3a7FA<q$I<05YfH@Rl]{03Sm9wYf){2vCN2&y!d]anJR[>1?i%9H6)7A4nCWZr#(T#%?FGivENUterEOTtGsLXPuSchjPpXc"
SOURCE_URL = "https://wwwhomes.uni-bielefeld.de/~achim/no3in/download/configurations/n76_rot4.few"
Point = tuple[int, int]
Line = tuple[int, int, int]


def normline(p: Point, q: Point) -> Line:
    x1, y1 = p
    x2, y2 = q
    dx, dy = x2 - x1, y2 - y1
    a, b, c = dy, -dx, dx * y1 - dy * x1
    g = math.gcd(math.gcd(abs(a), abs(b)), abs(c))
    if not g:
        raise ValueError("duplicate point")
    a //= g
    b //= g
    c //= g
    if a < 0 or (a == 0 and b < 0):
        a, b, c = -a, -b, -c
    return a, b, c


def on_line(line: Line, p: Point) -> bool:
    a, b, c = line
    return a * p[0] + b * p[1] + c == 0


def decode_source() -> list[Point]:
    payload = ENCODING[1:]
    if len(payload) != 152:
        raise AssertionError(len(payload))
    points: list[Point] = []
    for y in range(76):
        for ch in payload[2 * y:2 * y + 2]:
            x = ALPHABET.index(ch)
            if not 0 <= x < 76:
                raise AssertionError((x, ch))
            points.append((x, y))
    if len(points) != 152 or len(set(points)) != 152:
        raise AssertionError("bad decoded source")
    return sorted(points)


def no3_pair_verifier(points: list[Point]) -> tuple[bool, Line | None]:
    seen: set[Line] = set()
    for p, q in itertools.combinations(points, 2):
        line = normline(p, q)
        if line in seen:
            return False, line
        seen.add(line)
    return True, None


def no3_triple_verifier(points: list[Point]) -> tuple[bool, tuple[Point, Point, Point] | None]:
    for p, q, r in itertools.combinations(points, 3):
        if (q[0] - p[0]) * (r[1] - p[1]) == (q[1] - p[1]) * (r[0] - p[0]):
            return False, (p, q, r)
    return True, None


def sha_json(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")
    return hashlib.sha256(raw).hexdigest()


def selected_line_groups(points: list[Point]) -> dict[Line, set[Point]]:
    groups: dict[Line, set[Point]] = {}
    for p, q in itertools.combinations(points, 2):
        line = normline(p, q)
        bucket = groups.get(line)
        if bucket is None:
            groups[line] = {p, q}
        else:
            bucket.add(p)
            bucket.add(q)
    return {line: pts for line, pts in groups.items() if len(pts) >= 3}


def add_equals(cnf: CNF, pool: IDPool, lits: list[int], bound: int) -> None:
    enc = CardEnc.equals(lits=lits, bound=bound, vpool=pool, encoding=EncType.seqcounter)
    cnf.extend(enc.clauses)


def add_atmost_solver(solver, pool: IDPool, lits: list[int], bound: int) -> int:
    enc = CardEnc.atmost(lits=lits, bound=bound, vpool=pool, encoding=EncType.seqcounter)
    for clause in enc.clauses:
        solver.add_clause(clause)
    return len(enc.clauses)


def build_geometry():
    source = decode_source()
    ok, bad = no3_pair_verifier(source)
    if not ok:
        raise AssertionError(("source not no3", bad))
    core = sorted(p for p in source if p[0] < N and p[1] < N)
    if len(core) != 148:
        raise AssertionError(len(core))
    ok, bad = no3_pair_verifier(core)
    if not ok:
        raise AssertionError(("crop not no3", bad))
    core_set = set(core)
    core_index = {p: i for i, p in enumerate(core)}
    pair_for_line: dict[Line, tuple[int, int]] = {}
    for i, j in itertools.combinations(range(len(core)), 2):
        line = normline(core[i], core[j])
        if line in pair_for_line:
            raise AssertionError("crop contains a collinear triple")
        pair_for_line[line] = (i, j)
    candidates: list[Point] = []
    blockers: dict[Point, list[tuple[int, int]]] = {}
    blocker_hist: dict[int, int] = {}
    for x in range(N):
        for y in range(N):
            p = (x, y)
            if p in core_set:
                continue
            pairs = [pair for line, pair in pair_for_line.items() if on_line(line, p)]
            flat = [v for pair in pairs for v in pair]
            if len(flat) != len(set(flat)):
                raise AssertionError(("blockers not matching", p))
            blocker_hist[len(pairs)] = blocker_hist.get(len(pairs), 0) + 1
            if len(pairs) <= K:
                candidates.append(p)
                blockers[p] = pairs
    return source, core, core_set, core_index, candidates, blockers, blocker_hist


def build_base_model(core, candidates, blockers):
    pool = IDPool(start_from=1)
    rvar = [pool.id(("r", i)) for i in range(len(core))]
    zvar = {p: pool.id(("z", p[0], p[1])) for p in candidates}
    cnf = CNF()
    add_equals(cnf, pool, rvar, K)
    add_equals(cnf, pool, list(zvar.values()), K + 2)
    for x in range(N):
        selected = [-rvar[i] for i, p in enumerate(core) if p[0] == x]
        selected += [zvar[p] for p in candidates if p[0] == x]
        add_equals(cnf, pool, selected, 2)
    for y in range(N):
        selected = [-rvar[i] for i, p in enumerate(core) if p[1] == y]
        selected += [zvar[p] for p in candidates if p[1] == y]
        add_equals(cnf, pool, selected, 2)
    blocker_clauses = 0
    for p in candidates:
        z = zvar[p]
        for i, j in blockers[p]:
            cnf.append([-z, rvar[i], rvar[j]])
            blocker_clauses += 1
    return pool, rvar, zvar, cnf, blocker_clauses


def model_state(model: Iterable[int], core, candidates, rvar, zvar):
    positive = {lit for lit in model if lit > 0}
    removals = [core[i] for i, var in enumerate(rvar) if var in positive]
    additions = [p for p in candidates if zvar[p] in positive]
    final = sorted((set(core) - set(removals)) | set(additions))
    if len(removals) != K or len(additions) != K + 2 or len(final) != TARGET:
        raise AssertionError((len(removals), len(additions), len(final)))
    rows = [sum(p[1] == y for p in final) for y in range(N)]
    cols = [sum(p[0] == x for p in final) for x in range(N)]
    if rows != [2] * N or cols != [2] * N:
        raise AssertionError((rows, cols))
    return removals, additions, final


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=Path("n75-k10-output"))
    ap.add_argument("--max-models", type=int, default=200000)
    ap.add_argument("--max-seconds", type=float, default=2400.0)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    source, core, core_set, core_index, candidates, blockers, blocker_hist = build_geometry()
    pool, rvar, zvar, cnf, blocker_clauses = build_base_model(core, candidates, blockers)
    metadata = {
        "problem": "Dudeney no-three-in-line n=75, exact exchange shell k=10",
        "source_url": SOURCE_URL,
        "source_encoding_sha256": hashlib.sha256(ENCODING.encode("ascii")).hexdigest(),
        "source_points": len(source),
        "crop_points": len(core),
        "candidate_additions": len(candidates),
        "blocker_histogram": blocker_hist,
        "removals": K,
        "additions": K + 2,
        "target_points": TARGET,
        "base_variables": pool.top,
        "base_clauses": len(cnf.clauses),
        "blocker_clauses": blocker_clauses,
        "solver": SOLVER_NAME,
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print("METADATA", json.dumps(metadata, sort_keys=True), flush=True)
    incumbent_rem = {(4,25),(6,54),(9,53),(11,14),(15,62),(16,69),(19,4),(20,10),(30,65),(64,61)}
    incumbent_add = {(6,4),(11,10),(15,14),(16,25),(20,37),(38,42),(33,53),(19,54),(9,61),(30,62),(64,65),(4,69)}
    phases: list[int] = []
    for i, p in enumerate(core):
        phases.append(rvar[i] if p in incumbent_rem else -rvar[i])
    for p in candidates:
        phases.append(zvar[p] if p in incumbent_add else -zvar[p])
    cut_lines: set[Line] = set()
    cut_clause_count = 0
    status = "UNKNOWN"
    result: dict[str, object] = {}
    iteration = 0
    with SolverClass(bootstrap_with=cnf.clauses) as solver:
        try:
            solver.set_phases(phases)
        except Exception:
            pass
        for iteration in range(1, args.max_models + 1):
            if time.monotonic() - started >= args.max_seconds:
                status = "TIME_LIMIT"
                break
            sat = solver.solve()
            if not sat:
                status = "UNSAT_K10"
                result = {"status": status, "models_examined": iteration - 1, "line_cuts": len(cut_lines), "line_cut_clauses": cut_clause_count, "elapsed_seconds": time.monotonic() - started}
                break
            removals, additions, final = model_state(solver.get_model(), core, candidates, rvar, zvar)
            bad_groups = selected_line_groups(final)
            if not bad_groups:
                pair_ok, pair_bad = no3_pair_verifier(final)
                triple_ok, triple_bad = no3_triple_verifier(final)
                if not pair_ok or not triple_ok:
                    raise AssertionError((pair_bad, triple_bad))
                status = "SAT_WITNESS"
                witness = {"n": N, "points": [list(p) for p in final]}
                result = {"status": status, "models_examined": iteration, "line_cuts": len(cut_lines), "line_cut_clauses": cut_clause_count, "elapsed_seconds": time.monotonic() - started, "removals": [list(p) for p in removals], "additions": [list(p) for p in additions], "witness_sha256": sha_json(witness), "pair_verifier": pair_ok, "triple_verifier": triple_ok}
                (args.output / "witness.json").write_text(json.dumps(witness, indent=2, sort_keys=True) + "\n")
                break
            new_lines = 0
            new_clauses = 0
            for line in sorted(bad_groups):
                if line in cut_lines:
                    continue
                cut_lines.add(line)
                lits: list[int] = []
                for i, p in enumerate(core):
                    if on_line(line, p):
                        lits.append(-rvar[i])
                for p in candidates:
                    if on_line(line, p):
                        lits.append(zvar[p])
                if len(lits) < 3:
                    raise AssertionError((line, lits))
                new_clauses += add_atmost_solver(solver, pool, lits, 2)
                new_lines += 1
            cut_clause_count += new_clauses
            if new_lines == 0:
                raise AssertionError("bad model produced no new geometric cuts")
            if iteration <= 20 or iteration % 25 == 0:
                print("ITER", iteration, "bad_lines", len(bad_groups), "new_lines", new_lines, "total_lines", len(cut_lines), "new_clauses", new_clauses, "elapsed", round(time.monotonic() - started, 3), flush=True)
        else:
            status = "MODEL_LIMIT"
    if not result:
        result = {"status": status, "models_examined": iteration, "line_cuts": len(cut_lines), "line_cut_clauses": cut_clause_count, "elapsed_seconds": time.monotonic() - started}
    result["metadata_sha256"] = sha_json(metadata)
    result["result_sha256_without_self"] = sha_json(result)
    (args.output / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print("RESULT", json.dumps(result, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
