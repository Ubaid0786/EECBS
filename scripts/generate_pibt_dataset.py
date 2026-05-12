#!/usr/bin/env python3
"""
Dataset construction following the PIBT-style methodology adapted for EECBS.

For each scenario solved by EECBS, at every timestep, for every agent:
  - Record current position and all feasible candidate moves
  - Compute BFS-based dist_to_goal for each candidate
  - Compute closest_agent_dist within a (2R+1)x(2R+1) local window
  - Compute impact_score via one-step local evaluation: the change in
    total remaining travel steps for all agents if this candidate is chosen

Output: current_x, current_y, candidate_x, candidate_y, dist_to_goal,
        closest_agent_dist, impact_score
"""

import argparse
import csv
import os
import random
import subprocess
import sys
from collections import deque
from pathlib import Path


# ─── CLI ────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="PIBT-style dataset generator using EECBS solutions.")
    p.add_argument("--num-maps", type=int, default=30)
    p.add_argument("--scenarios-per-map", type=int, default=5)
    p.add_argument("--min-agents", type=int, default=3)
    p.add_argument("--max-agents", type=int, default=8)
    p.add_argument("--target-samples", type=int, default=1000)
    p.add_argument("--timeout", type=float, default=30.0)
    p.add_argument("--suboptimality", type=float, default=1.2)
    p.add_argument("--solver", type=Path, default=Path("./eecbs"))
    p.add_argument("--output-dir", type=Path, default=Path("dataset/pibt_style"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--window-radius", type=int, default=2, help="R for (2R+1)x(2R+1) window")
    return p.parse_args()


# ─── Map configs ────────────────────────────────────────────────────────────

MAP_CONFIGS = [
    (8, 8, "random", 0.10), (8, 8, "random", 0.20), (8, 8, "random", 0.25),
    (8, 12, "corridor", 0.0), (8, 12, "room", 0.0),
    (12, 12, "random", 0.15), (12, 12, "random", 0.25),
    (12, 16, "corridor", 0.0), (12, 16, "room", 0.0),
    (16, 16, "random", 0.10), (16, 16, "random", 0.20), (16, 16, "random", 0.30),
    (16, 16, "corridor", 0.0), (16, 16, "room", 0.0),
    (20, 20, "random", 0.15), (20, 20, "random", 0.25),
    (20, 20, "corridor", 0.0), (20, 20, "room", 0.0),
    (10, 20, "random", 0.15), (10, 20, "corridor", 0.0),
    (10, 20, "room", 0.0), (10, 20, "random", 0.30),
    (12, 12, "random", 0.10), (16, 16, "random", 0.15),
    (8, 16, "corridor", 0.0), (8, 16, "room", 0.0),
    (10, 10, "random", 0.20), (14, 14, "random", 0.20),
    (10, 16, "corridor", 0.0), (10, 16, "random", 0.15),
]


# ─── Map generation ────────────────────────────────────────────────────────

def _random_grid(rows, cols, density):
    return [["@" if random.random() < density else "." for _ in range(cols)] for _ in range(rows)]

def _corridor_grid(rows, cols, _):
    grid = [["." for _ in range(cols)] for _ in range(rows)]
    for wr in range(2, rows - 1, 3):
        for c in range(cols):
            grid[wr][c] = "@"
        for _ in range(random.randint(1, max(1, cols // 6))):
            grid[wr][random.randint(0, cols - 1)] = "."
    return grid

def _room_grid(rows, cols, _):
    grid = [["." for _ in range(cols)] for _ in range(rows)]
    for wc in range(3, cols - 1, 4):
        for r in range(rows): grid[r][wc] = "@"
        grid[random.randint(0, rows - 1)][wc] = "."
    for wr in range(3, rows - 1, 4):
        for c in range(cols): grid[wr][c] = "@"
        grid[wr][random.randint(0, cols - 1)] = "."
    return grid

STYLE_FN = {"random": _random_grid, "corridor": _corridor_grid, "room": _room_grid}

def generate_map(rows, cols, style, density):
    return ["".join(r) for r in STYLE_FN[style](rows, cols, density)]

def write_map(path, rows, cols, grid):
    with open(path, "w") as f:
        f.write(f"type octile\nheight {rows}\nwidth {cols}\nmap\n")
        for line in grid: f.write(line + "\n")

def free_cells(grid):
    return [(r, c) for r, line in enumerate(grid) for c, ch in enumerate(line) if ch == "."]

def bfs_reachable(grid, start):
    rows, cols = len(grid), len(grid[0])
    visited = {start}
    q = deque([start])
    while q:
        r, c = q.popleft()
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nr, nc = r+dr, c+dc
            if 0 <= nr < rows and 0 <= nc < cols and (nr,nc) not in visited and grid[nr][nc] == ".":
                visited.add((nr,nc)); q.append((nr,nc))
    return visited

def sample_connected_agents(grid, n):
    cells = free_cells(grid)
    if len(cells) < 2*n: return None
    seed = random.choice(cells)
    comp = list(bfs_reachable(grid, seed))
    if len(comp) < 2*n: return None
    sel = random.sample(comp, 2*n)
    return list(zip(sel[:n], sel[n:]))

def write_scenario(path, sg):
    with open(path, "w") as f:
        f.write(f"{len(sg)}\n")
        for (sr,sc),(gr,gc) in sg: f.write(f"{sr},{sc},{gr},{gc}\n")


# ─── BFS distance map ──────────────────────────────────────────────────────

def bfs_dist_map(grid, goal):
    """BFS from goal to all reachable cells. Returns dict {(r,c): dist}."""
    rows, cols = len(grid), len(grid[0])
    dist = {goal: 0}
    q = deque([goal])
    while q:
        r, c = q.popleft()
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nr, nc = r+dr, c+dc
            if 0 <= nr < rows and 0 <= nc < cols and (nr,nc) not in dist and grid[nr][nc] == ".":
                dist[(nr,nc)] = dist[(r,c)] + 1
                q.append((nr,nc))
    return dist


# ─── Solver ─────────────────────────────────────────────────────────────────

def run_solver(solver, map_path, scen_path, result_path, paths_path, timeout, subopt):
    cmd = str(solver)
    if not os.path.isabs(cmd) and os.sep not in cmd: cmd = "./" + cmd
    return subprocess.run(
        [cmd, "-m", str(map_path), "-a", str(scen_path), "-o", str(result_path),
         "--outputPaths", str(paths_path), "-t", str(timeout), "--suboptimality", str(subopt)],
        capture_output=True, text=True
    ).returncode

def parse_paths(path):
    paths = {}
    with open(path) as f:
        for line in f:
            if not line.startswith("Agent"): continue
            head, trail = line.split(":", 1)
            aid = int(head.replace("Agent","").strip())
            steps = []
            for tok in trail.strip().split("->"):
                tok = tok.strip().strip("()")
                if tok:
                    r, c = map(int, tok.split(","))
                    steps.append((r, c))
            paths[aid] = steps
    return paths


# ─── Feature extraction with one-step impact evaluation ────────────────────

def manhattan(a, b):
    return abs(a[0]-b[0]) + abs(a[1]-b[1])


def extract_samples(grid, agent_paths, goals, R):
    """
    For each agent at each timestep, enumerate candidate moves and compute:
      - dist_to_goal: BFS distance from candidate to goal
      - closest_agent_dist: Manhattan to nearest agent in (2R+1)x(2R+1) window
      - impact_score: one-step local evaluation of total travel change
    """
    rows, cols = len(grid), len(grid[0])
    num_agents = len(agent_paths)
    max_t = max(len(p) for p in agent_paths.values())

    # Precompute BFS distance maps from each agent's goal
    goal_dists = {}
    for aid in agent_paths:
        goal_dists[aid] = bfs_dist_map(grid, goals[aid])

    # Precompute remaining-path cost for each agent at each timestep
    # remaining[aid][t] = number of steps from time t to reach goal on the EECBS path
    remaining = {}
    for aid, path in agent_paths.items():
        remaining[aid] = {}
        for t in range(len(path)):
            remaining[aid][t] = len(path) - 1 - t  # steps left on optimal path

    samples = []

    for aid, path in agent_paths.items():
        goal = goals[aid]
        gdist = goal_dists[aid]

        for t in range(len(path) - 1):
            cur = path[t]
            optimal_next = path[t + 1]
            cur_r, cur_c = cur

            # Feasible candidates: stay + 4 neighbors (if free)
            candidates = set()
            for dr, dc in [(0,0),(-1,0),(1,0),(0,-1),(0,1)]:
                nr, nc = cur_r+dr, cur_c+dc
                if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == ".":
                    candidates.add((nr, nc))

            # Other agents' positions at t+1 and at t (for edge conflicts)
            others_t1 = {}  # other_aid -> pos at t+1
            others_t0 = {}  # other_aid -> pos at t
            for oid, opath in agent_paths.items():
                if oid == aid: continue
                others_t0[oid] = opath[min(t, len(opath)-1)]
                others_t1[oid] = opath[min(t+1, len(opath)-1)]

            # Baseline total remaining travel (EECBS optimal)
            baseline_remaining = 0
            for oid in agent_paths:
                if oid == aid: continue
                baseline_remaining += remaining[oid].get(min(t+1, len(agent_paths[oid])-1), 0)
            # Add self remaining for optimal next
            baseline_self = gdist.get(optimal_next, 999)

            for cand in candidates:
                cand_r, cand_c = cand

                # Feature: BFS dist_to_goal
                dtg = gdist.get(cand, 999)

                # Feature: closest_agent_dist in (2R+1)x(2R+1) window
                closest = 2 * R + 2  # sentinel: no agent in window
                for oid, opos in others_t1.items():
                    # Check if other agent is within the window
                    if abs(opos[0] - cur_r) <= R and abs(opos[1] - cur_c) <= R:
                        d = manhattan(cand, opos)
                        if d < closest:
                            closest = d

                # Impact score: one-step local evaluation
                # 1) Self-cost change
                self_cost_change = dtg - baseline_self

                # 2) Impact on others: vertex and edge conflicts
                conflict_cost = 0
                for oid in others_t1:
                    opos_t1 = others_t1[oid]
                    opos_t0 = others_t0[oid]

                    # Vertex conflict: agent moves to same cell as other at t+1
                    if cand == opos_t1:
                        conflict_cost += 2  # other agent must wait + reroute

                    # Edge conflict: agents swap positions
                    elif cand == opos_t0 and cur == opos_t1:
                        conflict_cost += 2  # edge swap conflict

                    # Near-miss: candidate is adjacent to other at t+1
                    elif manhattan(cand, opos_t1) == 1:
                        conflict_cost += 0.5  # potential future conflict risk

                impact = max(0.0, self_cost_change + conflict_cost)

                # Optimal move always gets impact 0 as baseline
                if cand == optimal_next:
                    impact = 0.0

                samples.append({
                    "current_x": cur_c,
                    "current_y": cur_r,
                    "candidate_x": cand_c,
                    "candidate_y": cand_r,
                    "dist_to_goal": dtg,
                    "closest_agent_dist": closest,
                    "impact_score": round(impact, 4),
                })

    return samples


# ─── Main ───────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    random.seed(args.seed)

    out = args.output_dir
    for d in ["maps", "scens", "results", "paths"]:
        (out / d).mkdir(parents=True, exist_ok=True)

    all_samples = []
    seen = set()
    scen_count = 0

    configs = MAP_CONFIGS[:args.num_maps]
    while len(configs) < args.num_maps:
        configs.append(random.choice(MAP_CONFIGS))

    print(f"▸ Generating {len(configs)} maps × {args.scenarios_per_map} scenarios")
    print(f"▸ Target: ≥ {args.target_samples} UNIQUE samples")
    print(f"▸ Window radius R={args.window_radius} → ({2*args.window_radius+1}×{2*args.window_radius+1})\n")

    for mi, (rows, cols, style, density) in enumerate(configs, 1):
        mname = f"map_{mi:03d}_{style}_{rows}x{cols}"
        mpath = out / "maps" / f"{mname}.map"
        grid = generate_map(rows, cols, style, density)
        write_map(mpath, rows, cols, grid)
        print(f"  Map {mi:>3}/{len(configs)}: {mname}")

        for si in range(1, args.scenarios_per_map + 1):
            na = random.randint(args.min_agents, args.max_agents)
            sg = sample_connected_agents(grid, na)
            if sg is None:
                print(f"    ⚠ s{si:02d}: skip (can't place {na} agents)")
                continue

            sname = f"{mname}_s{si:02d}"
            spath = out / "scens" / f"{sname}.scen"
            rpath = out / "results" / f"{sname}.csv"
            ppath = out / "paths" / f"{sname}_paths.txt"

            write_scenario(spath, sg)
            rc = run_solver(args.solver, mpath, spath, rpath, ppath, args.timeout, args.suboptimality)
            if rc != 0 or not ppath.exists() or ppath.stat().st_size == 0:
                print(f"    ✗ s{si:02d}: solver failed")
                continue

            apaths = parse_paths(ppath)
            if not apaths:
                print(f"    ✗ s{si:02d}: no paths")
                continue

            goals = {i: sg[i][1] for i in range(len(sg))}
            samples = extract_samples(grid, apaths, goals, args.window_radius)

            new = 0
            for s in samples:
                key = tuple(s.values())
                if key not in seen:
                    seen.add(key)
                    all_samples.append(s)
                    new += 1

            scen_count += 1
            print(f"    ✓ s{si:02d}: {na} agents, +{new} unique (total: {len(all_samples)})")

    # Shuffle and trim
    random.shuffle(all_samples)
    if len(all_samples) > args.target_samples:
        all_samples = all_samples[:args.target_samples]

    # Write CSV
    csv_path = out / "training_data.csv"
    fields = ["current_x","current_y","candidate_x","candidate_y",
              "dist_to_goal","closest_agent_dist","impact_score"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(all_samples)

    print(f"\n{'═'*60}")
    print(f"  ✅ {len(all_samples)} UNIQUE training samples")
    print(f"  📊 From {scen_count} scenarios across {len(configs)} maps")
    print(f"  📄 {csv_path}")
    print(f"{'═'*60}")


if __name__ == "__main__":
    main()
