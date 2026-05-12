#!/usr/bin/env python3
"""
Generate benchmark MAPF maps, scenarios, solve with EECBS, and extract
1000+ training samples with the following features per sample:

    current_x, current_y    – agent's position at timestep t
    candidate_x, candidate_y – a neighboring cell the agent could move to
    dist_to_goal             – Manhattan distance from candidate to agent's goal
    closest_agent_dist       – distance to nearest other agent within a local window
    impact_score             – regression target (lower = better candidate)

The impact_score is computed as:
    impact = dist_to_goal_normalized + congestion_penalty
where congestion_penalty increases when the candidate is close to other agents.
The optimal next step (the one actually taken in the EECBS solution) gets the
lowest score; alternatives get progressively worse scores.
"""

import argparse
import csv
import math
import os
import random
import subprocess
import sys
from collections import deque
from pathlib import Path


# ─── CLI ────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="End‑to‑end benchmark dataset generator for MAPF impact‑score learning."
    )
    p.add_argument("--num-maps", type=int, default=25,
                   help="Number of distinct maps to generate")
    p.add_argument("--scenarios-per-map", type=int, default=4,
                   help="Scenarios (random agent placements) per map")
    p.add_argument("--min-agents", type=int, default=3,
                   help="Minimum agents per scenario")
    p.add_argument("--max-agents", type=int, default=8,
                   help="Maximum agents per scenario")
    p.add_argument("--target-samples", type=int, default=1000,
                   help="Stop once we have at least this many training rows")
    p.add_argument("--timeout", type=float, default=30.0,
                   help="EECBS timeout per scenario (seconds)")
    p.add_argument("--suboptimality", type=float, default=1.2,
                   help="EECBS suboptimality bound")
    p.add_argument("--solver", type=Path, default=Path("./eecbs"),
                   help="Path to the eecbs executable")
    p.add_argument("--output-dir", type=Path, default=Path("dataset/benchmark"),
                   help="Output directory")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--local-window", type=int, default=5,
                   help="Radius of the local window for closest_agent_dist")
    return p.parse_args()


# ─── Map generation helpers ─────────────────────────────────────────────────────

MAP_CONFIGS = [
    # (rows, cols, obstacle_style, density)
    # --- small corridor maps ---
    (8,  8,  "random",    0.10),
    (8,  8,  "random",    0.20),
    (8,  8,  "random",    0.25),
    (8,  12, "corridor",  0.0),
    (8,  12, "room",      0.0),
    # --- medium maps ---
    (12, 12, "random",    0.15),
    (12, 12, "random",    0.25),
    (12, 16, "corridor",  0.0),
    (12, 16, "room",      0.0),
    (12, 12, "maze",      0.0),
    # --- larger maps ---
    (16, 16, "random",    0.10),
    (16, 16, "random",    0.20),
    (16, 16, "random",    0.30),
    (16, 16, "corridor",  0.0),
    (16, 16, "room",      0.0),
    (16, 16, "maze",      0.0),
    (20, 20, "random",    0.15),
    (20, 20, "random",    0.25),
    (20, 20, "corridor",  0.0),
    (20, 20, "room",      0.0),
    # --- wide maps ---
    (10, 20, "random",    0.15),
    (10, 20, "corridor",  0.0),
    (10, 20, "room",      0.0),
    (10, 20, "maze",      0.0),
    (10, 20, "random",    0.30),
]


def _make_random_grid(rows, cols, density):
    grid = []
    for _ in range(rows):
        row = []
        for _ in range(cols):
            row.append("@" if random.random() < density else ".")
        grid.append(row)
    return grid


def _make_corridor_grid(rows, cols, _density):
    """Horizontal corridors separated by walls with doorways."""
    grid = [["." for _ in range(cols)] for _ in range(rows)]
    wall_rows = list(range(2, rows - 1, 3))
    for wr in wall_rows:
        for c in range(cols):
            grid[wr][c] = "@"
        # Punch 1‑2 doors
        num_doors = random.randint(1, max(1, cols // 6))
        for _ in range(num_doors):
            dc = random.randint(0, cols - 1)
            grid[wr][dc] = "."
    return grid


def _make_room_grid(rows, cols, _density):
    """Rooms separated by walls with single‑cell doorways."""
    grid = [["." for _ in range(cols)] for _ in range(rows)]
    # Vertical walls
    for wc in range(3, cols - 1, 4):
        for r in range(rows):
            grid[r][wc] = "@"
        door_r = random.randint(0, rows - 1)
        grid[door_r][wc] = "."
    # Horizontal walls
    for wr in range(3, rows - 1, 4):
        for c in range(cols):
            grid[wr][c] = "@"
        door_c = random.randint(0, cols - 1)
        grid[wr][door_c] = "."
    return grid


def _make_maze_grid(rows, cols, _density):
    """Simple randomized DFS maze."""
    # Start with all walls
    grid = [["@" for _ in range(cols)] for _ in range(rows)]
    # Carve passages with DFS
    def in_bounds(r, c):
        return 0 <= r < rows and 0 <= c < cols

    start_r, start_c = 0, 0
    grid[start_r][start_c] = "."
    stack = [(start_r, start_c)]
    visited = {(start_r, start_c)}

    while stack:
        r, c = stack[-1]
        neighbors = []
        for dr, dc in [(-2, 0), (2, 0), (0, -2), (0, 2)]:
            nr, nc = r + dr, c + dc
            if in_bounds(nr, nc) and (nr, nc) not in visited:
                neighbors.append((nr, nc, r + dr // 2, c + dc // 2))
        if neighbors:
            nr, nc, wr, wc = random.choice(neighbors)
            grid[wr][wc] = "."
            grid[nr][nc] = "."
            visited.add((nr, nc))
            stack.append((nr, nc))
        else:
            stack.pop()

    return grid


STYLE_FN = {
    "random":   _make_random_grid,
    "corridor": _make_corridor_grid,
    "room":     _make_room_grid,
    "maze":     _make_maze_grid,
}


def generate_map(rows, cols, style, density):
    fn = STYLE_FN[style]
    grid = fn(rows, cols, density)
    return ["".join(row) for row in grid]


def write_map_octile(path, rows, cols, grid):
    with open(path, "w") as f:
        f.write("type octile\n")
        f.write(f"height {rows}\n")
        f.write(f"width {cols}\n")
        f.write("map\n")
        for line in grid:
            f.write(line + "\n")


def free_cells(grid):
    cells = []
    for r, line in enumerate(grid):
        for c, ch in enumerate(line):
            if ch == ".":
                cells.append((r, c))
    return cells


def bfs_reachable(grid, start):
    """Return all cells reachable from *start* via 4‑connected moves."""
    rows, cols = len(grid), len(grid[0])
    visited = {start}
    queue = deque([start])
    while queue:
        r, c = queue.popleft()
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in visited and grid[nr][nc] == ".":
                visited.add((nr, nc))
                queue.append((nr, nc))
    return visited


def sample_connected_agents(grid, num_agents):
    """Sample start/goal pairs that are all mutually reachable."""
    cells = free_cells(grid)
    if len(cells) < 2 * num_agents:
        return None

    # Pick a random free cell and find its connected component
    seed_cell = random.choice(cells)
    component = bfs_reachable(grid, seed_cell)
    component_cells = list(component)

    if len(component_cells) < 2 * num_agents:
        return None

    selected = random.sample(component_cells, 2 * num_agents)
    starts = selected[:num_agents]
    goals = selected[num_agents:]
    return list(zip(starts, goals))


def write_scenario(path, starts_goals):
    with open(path, "w") as f:
        f.write(f"{len(starts_goals)}\n")
        for (sr, sc), (gr, gc) in starts_goals:
            f.write(f"{sr},{sc},{gr},{gc}\n")


# ─── Solver ─────────────────────────────────────────────────────────────────────

def run_solver(solver, map_path, scen_path, result_path, paths_path, timeout, subopt):
    solver_cmd = str(solver)
    if not os.path.isabs(solver_cmd) and os.sep not in solver_cmd:
        solver_cmd = os.path.join(".", solver_cmd)
    cmd = [
        solver_cmd,
        "-m", str(map_path),
        "-a", str(scen_path),
        "-o", str(result_path),
        "--outputPaths", str(paths_path),
        "-t", str(timeout),
        "--suboptimality", str(subopt),
    ]
    completed = subprocess.run(cmd, capture_output=True, text=True)
    return completed.returncode


# ─── Path parsing ───────────────────────────────────────────────────────────────

def parse_paths_file(path):
    """Return {agent_id: [(r, c), …]}"""
    paths = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or not line.startswith("Agent"):
                continue
            head, trail = line.split(":", 1)
            agent_id = int(head.replace("Agent", "").strip())
            steps = []
            for tok in trail.strip().split("->"):
                tok = tok.strip().strip("()")
                if not tok:
                    continue
                r, c = map(int, tok.split(","))
                steps.append((r, c))
            paths[agent_id] = steps
    return paths


# ─── Feature extraction ────────────────────────────────────────────────────────

def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def extract_samples(grid, agent_paths, goals, local_window, map_id, scenario_id):
    """
    For every agent at every timestep, enumerate candidate next positions
    and compute features + impact score.  Each sample carries map_id and
    scenario_id so that rows from different contexts are always unique.
    """
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    max_t = max(len(p) for p in agent_paths.values())
    samples = []

    for aid, path in agent_paths.items():
        goal = goals[aid]
        for t in range(len(path) - 1):
            cur_r, cur_c = path[t]
            optimal_next = path[t + 1]

            # All candidate moves: stay, up, down, left, right
            candidates = []
            for dr, dc in [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = cur_r + dr, cur_c + dc
                if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == ".":
                    candidates.append((nr, nc))

            # Positions of other agents at time t+1 (or their last known pos)
            other_positions = []
            for other_id, other_path in agent_paths.items():
                if other_id == aid:
                    continue
                other_t = min(t + 1, len(other_path) - 1)
                other_positions.append(other_path[other_t])

            for cand in candidates:
                cand_r, cand_c = cand

                # Feature 1: dist_to_goal
                dtg = manhattan(cand, goal)

                # Feature 2: closest_agent_dist (within local window)
                closest = float("inf")
                for op in other_positions:
                    d = manhattan(cand, op)
                    if d <= local_window:
                        closest = min(closest, d)
                if closest == float("inf"):
                    closest = local_window + 1  # no agent nearby → max sentinel

                # Impact score (regression target)
                # The optimal move gets a low score; worse moves get higher
                optimal_dtg = manhattan(optimal_next, goal)
                is_optimal = (cand == optimal_next)

                # Base: how much further from goal vs optimal
                goal_penalty = max(0, dtg - optimal_dtg)

                # Congestion: penalize being close to other agents
                if closest <= 0:
                    congestion = 2.0
                elif closest <= 1:
                    congestion = 1.0
                elif closest <= 2:
                    congestion = 0.3
                else:
                    congestion = 0.0

                # Optimality bonus: the chosen move always has score 0
                if is_optimal:
                    impact = 0.0
                else:
                    impact = goal_penalty + congestion + 0.5  # +0.5 base penalty for non‑optimal

                samples.append({
                    "map_id": map_id,
                    "scenario_id": scenario_id,
                    "current_x": cur_c,
                    "current_y": cur_r,
                    "candidate_x": cand_c,
                    "candidate_y": cand_r,
                    "dist_to_goal": dtg,
                    "closest_agent_dist": closest,
                    "impact_score": round(impact, 4),
                })

    return samples


# ─── Main pipeline ──────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    random.seed(args.seed)

    out = args.output_dir
    for d in ["maps", "scens", "results", "paths"]:
        (out / d).mkdir(parents=True, exist_ok=True)

    all_samples = []
    seen_keys = set()          # tracks unique rows
    scenario_count = 0

    configs = MAP_CONFIGS[:args.num_maps]
    # If user asked for more maps than pre‑defined configs, cycle through
    while len(configs) < args.num_maps:
        extra = random.choice(MAP_CONFIGS)
        configs.append(extra)

    print(f"▸ Generating {len(configs)} maps × {args.scenarios_per_map} scenarios …")
    print(f"▸ Target: ≥ {args.target_samples} UNIQUE training samples\n")

    for map_idx, (rows, cols, style, density) in enumerate(configs, start=1):
        map_name = f"bench_{map_idx:03d}_{style}_{rows}x{cols}"
        map_path = out / "maps" / f"{map_name}.map"

        grid = generate_map(rows, cols, style, density)
        write_map_octile(map_path, rows, cols, grid)
        print(f"  Map {map_idx:>3}/{len(configs)}: {map_name}  ({style}, {rows}×{cols}, density={density})")

        for scen_idx in range(1, args.scenarios_per_map + 1):
            num_agents = random.randint(args.min_agents, args.max_agents)
            sg = sample_connected_agents(grid, num_agents)
            if sg is None:
                print(f"    ⚠ Scenario {scen_idx}: could not place {num_agents} agents – skipped")
                continue

            scen_name = f"{map_name}_s{scen_idx:02d}"
            scen_path = out / "scens" / f"{scen_name}.scen"
            result_path = out / "results" / f"{scen_name}.csv"
            paths_path = out / "paths" / f"{scen_name}_paths.txt"

            write_scenario(scen_path, sg)

            rc = run_solver(args.solver, map_path, scen_path, result_path, paths_path,
                            args.timeout, args.suboptimality)
            if rc != 0:
                print(f"    ✗ Scenario {scen_idx}: solver failed (rc={rc}) – skipped")
                continue

            if not paths_path.exists() or paths_path.stat().st_size == 0:
                print(f"    ✗ Scenario {scen_idx}: no paths output – skipped")
                continue

            agent_paths = parse_paths_file(paths_path)
            if not agent_paths:
                print(f"    ✗ Scenario {scen_idx}: empty paths – skipped")
                continue

            goals = {i: sg[i][1] for i in range(len(sg))}
            samples = extract_samples(grid, agent_paths, goals, args.local_window,
                                      map_id=map_idx, scenario_id=scen_idx)

            new_unique = 0
            for s in samples:
                key = tuple(s.values())
                if key not in seen_keys:
                    seen_keys.add(key)
                    all_samples.append(s)
                    new_unique += 1

            scenario_count += 1
            print(f"    ✓ Scenario {scen_idx}: {num_agents} agents, "
                  f"+{new_unique} unique samples  (total unique: {len(all_samples)})")

    # ── Shuffle and trim to exactly target_samples unique rows ────────────────
    random.shuffle(all_samples)
    if len(all_samples) > args.target_samples:
        all_samples = all_samples[:args.target_samples]

    # ── Write CSV ────────────────────────────────────────────────────────────
    csv_path = out / "training_data.csv"
    fieldnames = [
        "map_id", "scenario_id",
        "current_x", "current_y",
        "candidate_x", "candidate_y",
        "dist_to_goal", "closest_agent_dist",
        "impact_score",
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_samples)

    print(f"\n{'═' * 60}")
    print(f"  ✅ Done!  {len(all_samples)} UNIQUE training samples")
    print(f"  📊 From {scenario_count} scenarios across {min(map_idx, len(configs))} maps")
    print(f"  📄 Saved to: {csv_path}")
    print(f"{'═' * 60}")


if __name__ == "__main__":
    main()
