#!/usr/bin/env python3
import argparse
import colorsys
import math
from pathlib import Path

def parse_args():
    parser = argparse.ArgumentParser(description="Simulate paths.txt on a map using an animated SVG.")
    parser.add_argument("--map", type=Path, required=True, help="Path to the map file")
    parser.add_argument("--paths", type=Path, required=True, help="Path to the paths.txt file")
    parser.add_argument("--output", type=Path, default=Path("simulation.svg"), help="Output SVG file")
    parser.add_argument("--cell-size", type=int, default=40, help="Pixel size of each grid cell")
    parser.add_argument("--step-duration", type=float, default=0.5, help="Duration of one timestep in seconds")
    return parser.parse_args()

def parse_map(map_path):
    with open(map_path, 'r') as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]
    
    grid = []
    in_map = False
    for line in lines:
        if in_map:
            grid.append(line)
        elif line == "map":
            in_map = True
            
    if not grid:
        # Fallback for "rows,cols" format
        if ',' in lines[0]:
            grid = lines[1:]
    
    return grid

def parse_paths(paths_path):
    paths = {}
    with open(paths_path, 'r') as f:
        for line in f:
            if not line.startswith("Agent "):
                continue
            parts = line.split(":", 1)
            agent_id = int(parts[0].replace("Agent ", ""))
            path_str = parts[1].strip()
            # path_str is like (0,0)->(1,0)->...
            steps = []
            for step in path_str.split("->"):
                step = step.strip()
                if not step:
                    continue
                step = step.strip("()")
                r, c = map(int, step.split(","))
                steps.append((r, c))
            paths[agent_id] = steps
    return paths

def generate_svg(grid, paths, out_path, cell_size, step_duration):
    rows = len(grid)
    cols = len(grid[0]) if rows > 0 else 0
    width = cols * cell_size
    height = rows * cell_size
    
    # Calculate max steps to know the total duration
    max_steps = max((len(p) for p in paths.values()), default=0)
    total_duration = max_steps * step_duration

    svg = [
        f'<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg">',
        '  <defs>',
        '    <style>',
        '      .grid { stroke: #ccc; stroke-width: 1; fill: none; }',
        '      .obs { fill: #444; }',
        '      .agent { stroke: #000; stroke-width: 2; }',
        '    </style>',
        '  </defs>',
        '  <!-- Grid and Obstacles -->'
    ]
    
    # Draw background
    svg.append(f'  <rect width="{width}" height="{height}" fill="#fff" />')

    # Draw obstacles
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] in ('@', 'T', '#'):
                x = c * cell_size
                y = r * cell_size
                svg.append(f'  <rect x="{x}" y="{y}" width="{cell_size}" height="{cell_size}" class="obs" />')

    # Draw grid lines
    for r in range(rows + 1):
        y = r * cell_size
        svg.append(f'  <line x1="0" y1="{y}" x2="{width}" y2="{y}" class="grid" />')
    for c in range(cols + 1):
        x = c * cell_size
        svg.append(f'  <line x1="{x}" y1="0" x2="{x}" y2="{height}" class="grid" />')

    svg.append('  <!-- Agents -->')
    
    # Generate colors
    num_agents = len(paths)
    def get_color(i):
        hue = i / max(1, num_agents)
        rgb = colorsys.hsv_to_rgb(hue, 0.8, 0.9)
        return f'rgb({int(rgb[0]*255)}, {int(rgb[1]*255)}, {int(rgb[2]*255)})'

    for i, (agent_id, path) in enumerate(paths.items()):
        if not path:
            continue
            
        color = get_color(i)
        start_r, start_c = path[0]
        start_x = start_c * cell_size + cell_size / 2
        start_y = start_r * cell_size + cell_size / 2
        
        goal_r, goal_c = path[-1]
        goal_x = goal_c * cell_size + cell_size / 2
        goal_y = goal_r * cell_size + cell_size / 2
        
        radius = cell_size / 3
        marker_size = cell_size / 4
        
        agent_svg = [
            f'  <!-- Goal for Agent {agent_id} -->',
            f'  <g opacity="0.6">',
            f'    <line x1="{goal_x - marker_size}" y1="{goal_y - marker_size}" x2="{goal_x + marker_size}" y2="{goal_y + marker_size}" stroke="{color}" stroke-width="3" />',
            f'    <line x1="{goal_x + marker_size}" y1="{goal_y - marker_size}" x2="{goal_x - marker_size}" y2="{goal_y + marker_size}" stroke="{color}" stroke-width="3" />',
            f'    <circle cx="{goal_x}" cy="{goal_y}" r="{marker_size + 2}" fill="none" stroke="{color}" stroke-width="2" />',
            f'  </g>',
            f'  <circle id="agent{agent_id}" cx="{start_x}" cy="{start_y}" r="{radius}" fill="{color}" class="agent">'
        ]
        
        if len(path) > 1:
            # We will use <animate> for cx and cy based on keyframes
            keyTimes = []
            cx_values = []
            cy_values = []
            
            for step_idx in range(max_steps):
                p_idx = min(step_idx, len(path) - 1)
                r, c = path[p_idx]
                x = c * cell_size + cell_size / 2
                y = r * cell_size + cell_size / 2
                
                # Using linear interpolation over total_duration
                t = step_idx / max(1, max_steps - 1)
                keyTimes.append(f"{t:.3f}")
                cx_values.append(str(x))
                cy_values.append(str(y))
                
            agent_svg.append(
                f'    <animate attributeName="cx" values="{";".join(cx_values)}" keyTimes="{";".join(keyTimes)}" dur="{total_duration}s" repeatCount="indefinite" />'
            )
            agent_svg.append(
                f'    <animate attributeName="cy" values="{";".join(cy_values)}" keyTimes="{";".join(keyTimes)}" dur="{total_duration}s" repeatCount="indefinite" />'
            )
            
        agent_svg.append('  </circle>')
        
        # Add a text label for agent ID
        agent_svg.append(f'  <text x="{start_x}" y="{start_y}" fill="#000" font-size="{radius}" font-family="sans-serif" text-anchor="middle" dominant-baseline="central" font-weight="bold">')
        if len(path) > 1:
            agent_svg.append(
                f'    <animate attributeName="x" values="{";".join(cx_values)}" keyTimes="{";".join(keyTimes)}" dur="{total_duration}s" repeatCount="indefinite" />'
            )
            agent_svg.append(
                f'    <animate attributeName="y" values="{";".join(cy_values)}" keyTimes="{";".join(keyTimes)}" dur="{total_duration}s" repeatCount="indefinite" />'
            )
        agent_svg.append(f'  {agent_id}</text>')

        svg.extend(agent_svg)

    svg.append('</svg>')
    
    with open(out_path, 'w') as f:
        f.write("\n".join(svg))
    print(f"Animated SVG saved to {out_path}")

def main():
    args = parse_args()
    grid = parse_map(args.map)
    paths = parse_paths(args.paths)
    generate_svg(grid, paths, args.output, args.cell_size, args.step_duration)

if __name__ == "__main__":
    main()
