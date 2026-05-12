#!/usr/bin/env python3
import argparse
import os
import random
import subprocess
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate random MAPF maps/scenarios and run EECBS to collect trajectory datasets."
    )
    parser.add_argument("--num-maps", type=int, default=5, help="Number of random maps to generate")
    parser.add_argument("--rows", type=int, default=32, help="Number of map rows")
    parser.add_argument("--cols", type=int, default=32, help="Number of map cols")
    parser.add_argument("--density", type=float, default=0.2, help="Obstacle density between 0 and 1")
    parser.add_argument("--agents", type=int, default=20, help="Number of agents per scenario")
    parser.add_argument("--runs-per-map", type=int, default=1, help="Number of different scenarios to generate per map")
    parser.add_argument("--timeout", type=float, default=60.0, help="Time limit for each solver run in seconds")
    parser.add_argument("--suboptimality", type=float, default=1.0, help="Suboptimality bound for EECBS")
    parser.add_argument("--output-dir", type=Path, default=Path("dataset"), help="Base output directory")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--solver", type=Path, default=Path("./eecbs"), help="Path to the eecbs executable")
    
    # Custom map/scenario args
    parser.add_argument("--custom-map", type=Path, default=None, help="Path to a custom map file")
    parser.add_argument("--custom-scen", type=Path, default=None, help="Path to a custom scenario file")
    parser.add_argument("--runs", type=int, default=None, help="Number of runs (overrides --runs-per-map if set)")
    
    return parser.parse_args()


def make_dirs(output_dir: Path):
    for subdir in ["maps", "scens", "results", "paths"]:
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)


def generate_map(rows: int, cols: int, density: float) -> list[str]:
    grid = []
    for _ in range(rows):
        row = []
        for _ in range(cols):
            if random.random() < density:
                row.append("@")
            else:
                row.append(".")
        grid.append("".join(row))
    return grid


def write_map(path: Path, rows: int, cols: int, grid: list[str]) -> None:
    with path.open("w", encoding="utf-8") as f:
        f.write(f"{rows},{cols}\n")
        for line in grid:
            f.write(line + "\n")


def all_free_cells(grid: list[str]) -> list[tuple[int, int]]:
    cells = []
    for r, line in enumerate(grid):
        for c, ch in enumerate(line):
            if ch == ".":
                cells.append((r, c))
    return cells


def write_scenario(path: Path, agents: int, starts_goals: list[tuple[tuple[int, int], tuple[int, int]]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        f.write(f"{agents}\n")
        for start, goal in starts_goals:
            f.write(f"{start[0]},{start[1]},{goal[0]},{goal[1]}\n")


def sample_agents(free_cells: list[tuple[int, int]], agents: int) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    if len(free_cells) < 2 * agents:
        raise ValueError("Not enough free cells to place all start and goal locations.")

    selected = random.sample(free_cells, 2 * agents)
    starts = selected[:agents]
    goals = selected[agents:]
    return list(zip(starts, goals))


def run_solver(solver: Path, map_path: Path, scen_path: Path, result_path: Path, paths_path: Path, timeout: float, suboptimality: float) -> int:
    solver_cmd = str(solver)
    if not os.path.isabs(solver_cmd) and os.sep not in solver_cmd:
        solver_cmd = os.path.join(".", solver_cmd)
    cmd = [solver_cmd, "-m", str(map_path), "-a", str(scen_path), "-o", str(result_path), "--outputPaths", str(paths_path), "-t", str(timeout), "--suboptimality", str(suboptimality)]
    print("Running:", " ".join(cmd))
    completed = subprocess.run(cmd)
    return completed.returncode


def main():
    args = parse_args()
    random.seed(args.seed)
    make_dirs(args.output_dir)

    runs_per_map = args.runs if args.runs is not None else args.runs_per_map

    if args.custom_map:
        map_path = args.custom_map
        print(f"Using custom map: {map_path}")
        
        # Try to parse the grid for free cells if we need to generate scenarios
        grid = []
        if not args.custom_scen:
            with map_path.open("r", encoding="utf-8") as f:
                lines = [line.strip() for line in f.read().splitlines() if line.strip()]
            in_map = False
            for line in lines:
                if in_map:
                    grid.append(line)
                elif line == "map":
                    in_map = True
            if not grid:
                grid = lines[1:] # Fallback for simple rows,cols format
                
        for run_index in range(1, runs_per_map + 1):
            if args.custom_scen:
                scen_path = args.custom_scen
            else:
                scen_name = f"custom_run_{run_index:02d}.scen"
                scen_path = args.output_dir / "scens" / scen_name
                free_cells = all_free_cells(grid)
                if len(free_cells) < 2 * args.agents:
                    raise RuntimeError("Not enough free cells")
                starts_goals = sample_agents(free_cells, args.agents)
                write_scenario(scen_path, args.agents, starts_goals)

            result_path = args.output_dir / "results" / f"custom_run_{run_index:02d}.csv"
            paths_path = args.output_dir / "paths" / f"custom_run_{run_index:02d}_paths.txt"
            
            rc = run_solver(args.solver, map_path, scen_path, result_path, paths_path, args.timeout, args.suboptimality)
            if rc != 0:
                print(f"Warning: solver exited with code {rc} on custom scenario")
        
        print("Dataset generation complete.")
        return

    for map_index in range(1, args.num_maps + 1):
        map_name = f"map_{map_index:03d}.map"
        map_path = args.output_dir / "maps" / map_name
        grid = generate_map(args.rows, args.cols, args.density)
        write_map(map_path, args.rows, args.cols, grid)

        free_cells = all_free_cells(grid)
        if len(free_cells) < 2 * args.agents:
            raise RuntimeError(
                f"Map {map_name} has only {len(free_cells)} free cells; need at least {2 * args.agents}."
            )

        for run_index in range(1, runs_per_map + 1):
            scen_name = f"map_{map_index:03d}_run_{run_index:02d}.scen"
            scen_path = args.output_dir / "scens" / scen_name
            result_path = args.output_dir / "results" / f"map_{map_index:03d}_run_{run_index:02d}.csv"
            paths_path = args.output_dir / "paths" / f"map_{map_index:03d}_run_{run_index:02d}_paths.txt"

            starts_goals = sample_agents(free_cells, args.agents)
            write_scenario(scen_path, args.agents, starts_goals)

            rc = run_solver(args.solver, map_path, scen_path, result_path, paths_path, args.timeout, args.suboptimality)
            if rc != 0:
                print(f"Warning: solver exited with code {rc} on {map_name} / {scen_name}")

    print("Dataset generation complete.")


if __name__ == "__main__":
    main()

