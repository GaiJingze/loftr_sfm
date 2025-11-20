"""
Reproject 3D point cloud onto images
For each image, projects all 3D points visible in that camera and visualizes them
"""

import numpy as np
import cv2
import json
from pathlib import Path
from typing import Dict, List, Tuple
import argparse


def load_reconstruction(output_dir: Path) -> Tuple[Dict, Dict, np.ndarray, List]:
    """
    Load reconstruction data from JSON file
    
    Args:
        output_dir: Output directory containing reconstruction.json
        
    Returns:
        cameras: Dict mapping camera_id to (R, t) tuple
        points_3d: Dict mapping point_id to 3D coordinates
        K: Camera intrinsic matrix
        observations: List of observation dicts
    """
    recon_path = output_dir / 'reconstruction.json'
    if not recon_path.exists():
        raise FileNotFoundError(f"Reconstruction file not found: {recon_path}")
    
    with open(recon_path, 'r') as f:
        data = json.load(f)
    
    # Load cameras
    cameras = {}
    for cam_id_str, cam_data in data['cameras'].items():
        cam_id = int(cam_id_str)
        R = np.array(cam_data['R'])
        t = np.array(cam_data['t']).reshape(3, 1)
        cameras[cam_id] = (R, t)
    
    # Load points
    points_3d = {}
    for pt_id_str, pt_data in data['points_3d'].items():
        pt_id = int(pt_id_str)
        points_3d[pt_id] = np.array(pt_data['coords'])
    
    # Load intrinsics
    K = np.array(data['intrinsics'])
    
    # Load observations
    observations = data.get('observations', [])
    
    print(f"[Reprojection] Loaded {len(cameras)} cameras, {len(points_3d)} points, {len(observations)} observations")
    
    return cameras, points_3d, K, observations


def project_point(pt_3d: np.ndarray, R: np.ndarray, t: np.ndarray, K: np.ndarray) -> Tuple[np.ndarray, bool]:
    """
    Project a 3D point to 2D image coordinates
    
    Args:
        pt_3d: 3D point (3,)
        R: Rotation matrix (3, 3)
        t: Translation vector (3, 1)
        K: Intrinsic matrix (3, 3)
        
    Returns:
        pt_2d: 2D projection (2,)
        visible: Whether point is in front of camera
    """
    # Transform to camera coordinates
    pt_cam = R @ pt_3d.reshape(3, 1) + t
    
    # Check if point is in front of camera
    if pt_cam[2, 0] <= 0:
        return None, False
    
    # Project to image plane
    pt_homogeneous = K @ pt_cam
    pt_2d = (pt_homogeneous[:2] / pt_homogeneous[2]).flatten()
    
    return pt_2d, True


def get_points_for_camera(cam_id: int, points_3d: Dict, observations: List) -> List[int]:
    """
    Get list of point IDs that are observed by a specific camera
    
    Args:
        cam_id: Camera ID
        points_3d: Dictionary of all 3D points
        observations: List of observation dicts
        
    Returns:
        List of point IDs visible in this camera
    """
    visible_points = set()
    for obs in observations:
        if obs['camera_id'] == cam_id:
            visible_points.add(obs['point_id'])
    return list(visible_points)


def reproject_image(image_path: Path, cam_id: int, cameras: Dict, 
                   points_3d: Dict, K: np.ndarray, observations: List,
                   point_size: int = 2, color: Tuple[int, int, int] = (0, 255, 0),
                   use_observations_only: bool = False) -> np.ndarray:
    """
    Reproject 3D points onto an image
    
    Args:
        image_path: Path to input image
        cam_id: Camera ID (should match image index)
        cameras: Dictionary of camera poses
        points_3d: Dictionary of 3D points
        K: Camera intrinsic matrix
        observations: List of observations
        point_size: Size of projected points
        color: Color of projected points (BGR)
        use_observations_only: If True, only project points in observations. 
                               If False, project all points (default: False)
        
    Returns:
        Image with projected points overlaid
    """
    if cam_id not in cameras:
        print(f"[Reprojection] Warning: Camera {cam_id} not found in reconstruction")
        return None
    
    # Load image
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"[Reprojection] Warning: Could not load image {image_path}")
        return None
    
    h, w = img.shape[:2]
    
    # Get camera pose
    R, t = cameras[cam_id]
    
    # Determine which points to project
    if use_observations_only:
        # Only project points that are in observations for this camera
        point_ids_to_project = get_points_for_camera(cam_id, points_3d, observations)
        print(f"[Reprojection] Camera {cam_id}: Using observations only ({len(point_ids_to_project)} points)")
    else:
        # Project ALL 3D points (as long as they're in front of camera and in image bounds)
        point_ids_to_project = list(points_3d.keys())
        print(f"[Reprojection] Camera {cam_id}: Projecting all {len(point_ids_to_project)} points")
    
    # Project all points
    projected_count = 0
    out_of_bounds_count = 0
    behind_camera_count = 0
    
    for pt_id in point_ids_to_project:
        if pt_id not in points_3d:
            continue
        
        pt_3d = points_3d[pt_id]
        pt_2d, visible = project_point(pt_3d, R, t, K)
        
        if not visible:
            behind_camera_count += 1
            continue
        
        if pt_2d is not None:
            x, y = int(pt_2d[0]), int(pt_2d[1])
            # Check if point is within image bounds
            if 0 <= x < w and 0 <= y < h:
                cv2.circle(img, (x, y), point_size, color, -1)
                projected_count += 1
            else:
                out_of_bounds_count += 1
    
    print(f"[Reprojection] Camera {cam_id}: Projected {projected_count}/{len(point_ids_to_project)} points "
          f"(behind camera: {behind_camera_count}, out of bounds: {out_of_bounds_count})")
    
    return img


def main():
    parser = argparse.ArgumentParser(description='Reproject 3D point cloud onto images')
    parser.add_argument('output_dir', type=str, help='Output directory containing reconstruction results')
    parser.add_argument('--point-size', type=int, default=3, help='Size of projected points (default: 3)')
    parser.add_argument('--color', type=str, default='red', 
                       choices=['green', 'red', 'blue', 'yellow', 'cyan', 'magenta'],
                       help='Color of projected points (default: red)')
    parser.add_argument('--max-images', type=int, default=None,
                       help='Maximum number of images to process (default: all)')
    parser.add_argument('--use-observations-only', action='store_true',
                       help='Only project points that are in observations (default: project all points)')
    
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    if not output_dir.exists():
        raise FileNotFoundError(f"Output directory not found: {output_dir}")
    
    # Load config to get image directory
    config_path = output_dir / 'config.json'
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    image_dir = Path(config['image_dir'])
    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    
    print(f"[Reprojection] Image directory: {image_dir}")
    
    # Load reconstruction
    cameras, points_3d, K, observations = load_reconstruction(output_dir)
    
    # Get all images
    image_extensions = ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']
    image_paths = []
    for ext in image_extensions:
        image_paths.extend(sorted(image_dir.glob(f'*{ext}')))
    
    if not image_paths:
        raise ValueError(f"No images found in {image_dir}")
    
    print(f"[Reprojection] Found {len(image_paths)} images")
    
    # Limit number of images if specified
    if args.max_images:
        image_paths = image_paths[:args.max_images]
        print(f"[Reprojection] Processing first {len(image_paths)} images")
    
    # Color mapping
    color_map = {
        'green': (0, 255, 0),
        'red': (0, 0, 255),
        'blue': (255, 0, 0),
        'yellow': (0, 255, 255),
        'cyan': (255, 255, 0),
        'magenta': (255, 0, 255)
    }
    color = color_map[args.color]
    
    # Create output directory
    reprojection_dir = output_dir / 'reprojection'
    reprojection_dir.mkdir(exist_ok=True)
    
    print(f"[Reprojection] Saving reprojected images to {reprojection_dir}")
    
    # Process each image
    processed = 0
    skipped = 0
    
    for idx, image_path in enumerate(image_paths):
        # Camera ID should match image index
        cam_id = idx
        
        # Skip if this camera is not in the reconstruction
        if cam_id not in cameras:
            skipped += 1
            continue
        
        # Reproject points onto image
        img_reprojected = reproject_image(
            image_path, cam_id, cameras, points_3d, K, observations,
            point_size=args.point_size, color=color,
            use_observations_only=args.use_observations_only
        )
        
        if img_reprojected is not None:
            # Save reprojected image
            output_path = reprojection_dir / f"{image_path.stem}_reprojected{image_path.suffix}"
            cv2.imwrite(str(output_path), img_reprojected)
            processed += 1
    
    if skipped > 0:
        print(f"[Reprojection] Skipped {skipped} images (no corresponding camera in reconstruction)")
    
    print(f"\n[Reprojection] Completed: Processed {processed}/{len(image_paths)} images")
    print(f"[Reprojection] Results saved to {reprojection_dir}")


if __name__ == '__main__':
    main()

