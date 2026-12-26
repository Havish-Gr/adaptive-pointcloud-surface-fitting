"""Phase I: Radius and Statistical Outlier Detection on point clouds (Open3D).

Default parameters match the project report:
- Radius Outlier Removal: nb_points=15, search_radius=2.0
- Statistical Outlier Removal: nb_neighbors=17, std_ratio=1.5

Usage:
    python src/outlier_detection.py data/Square_70.stl --method statistical
    python src/outlier_detection.py data/Square_70.stl --method radius --no-vis
"""

import argparse
from pathlib import Path

import open3d as o3d


def load_point_cloud(path: Path, sample_points: int = 50000) -> o3d.geometry.PointCloud:
    """Load a point cloud directly, or sample points uniformly from a mesh."""
    suffix = path.suffix.lower()
    if suffix in {".stl", ".obj", ".off"}:
        mesh = o3d.io.read_triangle_mesh(str(path))
        if mesh.is_empty():
            raise ValueError(f"Loaded mesh is empty or invalid: {path}")
        return mesh.sample_points_uniformly(number_of_points=sample_points)
    pcd = o3d.io.read_point_cloud(str(path))
    if pcd.is_empty():
        raise ValueError(f"Loaded point cloud is empty or invalid: {path}")
    return pcd


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect point-cloud outliers using Open3D.")
    parser.add_argument("input_path", type=Path, help="Path to point cloud (.ply/.pcd) or mesh (.stl/.obj).")
    parser.add_argument("--method", choices=["radius", "statistical"], default="statistical")
    parser.add_argument("--nb-points", type=int, default=15, help="Min neighbors for radius filter (default: 15).")
    parser.add_argument("--radius", type=float, default=2.0, help="Search radius for radius filter (default: 2.0).")
    parser.add_argument("--nb-neighbors", type=int, default=17, help="k neighbors for SOR (default: 17).")
    parser.add_argument("--std-ratio", type=float, default=1.5, help="Std ratio alpha for SOR (default: 1.5).")
    parser.add_argument("--sample-points", type=int, default=50000, help="Points to sample if input is a mesh.")
    parser.add_argument("--no-vis", action="store_true", help="Skip Open3D visualization window.")
    args = parser.parse_args()

    pcd = load_point_cloud(args.input_path, sample_points=args.sample_points)

    if args.method == "radius":
        _, inlier_idx = pcd.remove_radius_outlier(nb_points=args.nb_points, radius=args.radius)
    else:
        _, inlier_idx = pcd.remove_statistical_outlier(nb_neighbors=args.nb_neighbors, std_ratio=args.std_ratio)

    inlier_cloud = pcd.select_by_index(inlier_idx)
    outlier_cloud = pcd.select_by_index(inlier_idx, invert=True)

    print(f"Method: {args.method}")
    print(f"Total points   : {len(pcd.points)}")
    print(f"Inliers kept   : {len(inlier_cloud.points)}")
    print(f"Outliers found : {len(outlier_cloud.points)}")

    if not args.no_vis:
        inlier_cloud.paint_uniform_color([0.75, 0.75, 0.75])
        outlier_cloud.paint_uniform_color([1.0, 0.0, 0.0])
        o3d.visualization.draw_geometries([inlier_cloud, outlier_cloud], window_name=f"Outliers ({args.method})")


if __name__ == "__main__":
    main()
