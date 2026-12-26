"""Phase I: Triangle mesh cleaning and Taubin smoothing pipeline (Open3D).

Usage:
    python src/mesh_cleaning.py data/Square_70.stl
    python src/mesh_cleaning.py data/Square_70.stl --output results/cleaned.stl --no-vis
"""

import argparse
import copy
from pathlib import Path

import numpy as np
import open3d as o3d


def clean_mesh(
    mesh: o3d.geometry.TriangleMesh,
    taubin_iterations: int = 50,
) -> o3d.geometry.TriangleMesh:
    """Repair topology, keep the largest connected component, and smooth."""
    cleaned = copy.deepcopy(mesh)

    # Step 1: Geometry repair
    cleaned.remove_duplicated_vertices()
    cleaned.remove_non_manifold_edges()

    # Step 2: Noise isolation via connected-triangle clustering
    triangle_clusters, cluster_n_triangles, _ = cleaned.cluster_connected_triangles()
    cluster_n_triangles = np.asarray(cluster_n_triangles)
    if len(cluster_n_triangles) > 0:
        largest_cluster_idx = cluster_n_triangles.argmax()
        cleaned.remove_triangles_by_mask(triangle_clusters != largest_cluster_idx)
    cleaned.remove_unreferenced_vertices()

    # Step 3: Surface polish (Taubin smoothing preserves volume)
    cleaned = cleaned.filter_smooth_taubin(number_of_iterations=taubin_iterations)
    cleaned.compute_vertex_normals()
    return cleaned


def visualize_mesh(mesh: o3d.geometry.TriangleMesh, window_name: str, bg_color=(1, 1, 1)) -> None:
    """Display a triangle mesh in an Open3D visualizer window."""
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=window_name, width=800, height=600)
    vis.add_geometry(mesh)
    opt = vis.get_render_option()
    opt.background_color = list(bg_color)
    opt.mesh_show_back_face = True
    opt.light_on = True
    vis.reset_view_point(True)
    vis.run()
    vis.destroy_window()


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean and smooth a scanned STL mesh with Open3D.")
    parser.add_argument("input_mesh", type=Path, help="Path to input .stl/.ply/.obj mesh file.")
    parser.add_argument("--iterations", type=int, default=50, help="Taubin smoothing iterations (default: 50).")
    parser.add_argument("--output", type=Path, default=None, help="Optional path to save the cleaned mesh.")
    parser.add_argument("--no-vis", action="store_true", help="Skip Open3D visualization windows.")
    args = parser.parse_args()

    mesh_raw = o3d.io.read_triangle_mesh(str(args.input_mesh))
    if mesh_raw.is_empty():
        raise ValueError(f"Loaded mesh is empty or invalid: {args.input_mesh}")

    mesh_raw.compute_vertex_normals()
    mesh_raw.paint_uniform_color([0.6, 0.6, 0.6])

    mesh_clean = clean_mesh(mesh_raw, taubin_iterations=args.iterations)
    mesh_clean.paint_uniform_color([0.6, 0.6, 0.6])

    print(
        f"Vertices: {len(mesh_raw.vertices)} -> {len(mesh_clean.vertices)} | "
        f"Triangles: {len(mesh_raw.triangles)} -> {len(mesh_clean.triangles)}"
    )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        o3d.io.write_triangle_mesh(str(args.output), mesh_clean)
        print(f"Saved cleaned mesh to: {args.output}")

    if not args.no_vis:
        visualize_mesh(mesh_raw, "Raw Mesh", bg_color=(1, 1, 1))
        visualize_mesh(mesh_clean, "Cleaned Mesh", bg_color=(1, 1, 1))


if __name__ == "__main__":
    main()
