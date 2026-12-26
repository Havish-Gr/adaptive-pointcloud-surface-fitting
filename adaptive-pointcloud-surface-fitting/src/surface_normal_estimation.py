"""Phase II: Gaussian noise simulation, SOR filtering, Hybrid PCA normals,
and angular error evaluation against analytical ground-truth normals.

Usage:
    python src/surface_normal_estimation.py data/hemisphere.stl --points 100000 --noise-std 0.01
"""

import argparse
from pathlib import Path

import numpy as np
import open3d as o3d


def load_point_cloud(path: Path, sample_points: int = 100000) -> o3d.geometry.PointCloud:
    """Load a point cloud directly, or sample points uniformly from a mesh."""
    if path.suffix.lower() in {".stl", ".obj", ".off"}:
        mesh = o3d.io.read_triangle_mesh(str(path))
        if mesh.is_empty():
            raise ValueError(f"Loaded mesh is empty or invalid: {path}")
        return mesh.sample_points_uniformly(number_of_points=sample_points)
    pcd = o3d.io.read_point_cloud(str(path))
    if pcd.is_empty():
        raise ValueError(f"Loaded point cloud is empty or invalid: {path}")
    return pcd


def add_gaussian_noise(pcd: o3d.geometry.PointCloud, sigma: float, seed: int = 42) -> o3d.geometry.PointCloud:
    """Return a copy of the point cloud perturbed by zero-mean Gaussian noise."""
    rng = np.random.default_rng(seed)
    noisy = o3d.geometry.PointCloud()
    pts = np.asarray(pcd.points)
    noisy.points = o3d.utility.Vector3dVector(pts + rng.normal(0.0, sigma, size=pts.shape))
    return noisy


def analytical_radial_normals(points: np.ndarray) -> np.ndarray:
    """Compute unit radial normals outward from the point-cloud centroid."""
    center = np.mean(points, axis=0)
    vectors = points - center
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return vectors / norms


def angular_error_deg(n_est: np.ndarray, n_gt: np.ndarray, unsigned: bool = False) -> np.ndarray:
    """Compute per-point angular error in degrees."""
    dots = np.sum(n_est * n_gt, axis=1)
    if unsigned:
        dots = np.abs(dots)
    dots = np.clip(dots, -1.0, 1.0)
    return np.degrees(np.arccos(dots))


def evaluate(pcd: o3d.geometry.PointCloud, radius: float, max_nn: int, unsigned: bool) -> dict:
    """Estimate Hybrid PCA normals and compare against analytical ground truth."""
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn)
    )
    n_est = np.asarray(pcd.normals)
    n_gt = analytical_radial_normals(np.asarray(pcd.points))
    errors = angular_error_deg(n_est, n_gt, unsigned=unsigned)
    return {
        "mean": float(np.mean(errors)),
        "std": float(np.std(errors)),
        "p95": float(np.percentile(errors, 95)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid PCA normal estimation and SOR error analysis.")
    parser.add_argument("input_path", type=Path, help="Path to point cloud (.ply/.pcd) or mesh (.stl/.obj).")
    parser.add_argument("--points", type=int, default=100000, help="Point count if sampling a mesh.")
    parser.add_argument("--noise-std", type=float, default=0.01, help="Gaussian noise sigma.")
    parser.add_argument("--nb-neighbors", type=int, default=17, help="SOR k neighbors (default: 17).")
    parser.add_argument("--std-ratio", type=float, default=1.5, help="SOR std ratio alpha (default: 1.5).")
    parser.add_argument("--radius", type=float, default=0.02, help="Hybrid PCA search radius (default: 0.02).")
    parser.add_argument("--max-nn", type=int, default=50, help="Hybrid PCA max neighbors (default: 50).")
    parser.add_argument("--unsigned", action="store_true", help="Use unsigned |n_est . n_gt| angular error.")
    args = parser.parse_args()

    base_pcd = load_point_cloud(args.input_path, sample_points=args.points)
    noisy_pcd = add_gaussian_noise(base_pcd, sigma=args.noise_std)
    filtered_pcd, _ = noisy_pcd.remove_statistical_outlier(
        nb_neighbors=args.nb_neighbors, std_ratio=args.std_ratio
    )

    before = evaluate(noisy_pcd, args.radius, args.max_nn, args.unsigned)
    after = evaluate(filtered_pcd, args.radius, args.max_nn, args.unsigned)

    print(f"Point Density : {len(base_pcd.points)}")
    print("Method Used   : Hybrid PCA")
    print(f"Radius / kmax : {args.radius} / {args.max_nn}")
    print("
BEFORE FILTERING")
    print(f"  Mean Error       : {before['mean']:.4f}°")
    print(f"  Std Deviation    : {before['std']:.4f}°")
    print(f"  95th Percentile  : {before['p95']:.4f}°")
    print("
AFTER FILTERING (SOR)")
    print(f"  Mean Error       : {after['mean']:.4f}°")
    print(f"  Std Deviation    : {after['std']:.4f}°")
    print(f"  95th Percentile  : {after['p95']:.4f}°")


if __name__ == "__main__":
    main()
