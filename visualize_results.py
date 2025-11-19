#!/usr/bin/env python3
"""
Visualize SfM reconstruction results
"""

import numpy as np
import matplotlib.pyplot as plt
import json
from pathlib import Path
import argparse


def compute_axis_limits(points: np.ndarray,
                        clip_percentile: float = 2.0,
                        margin: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Compute axis limits with optional percentile clipping and margin."""
    if points.size == 0:
        raise ValueError("No points available to compute axis limits.")

    pts = points

    if 0 < clip_percentile < 50:
        lower = np.percentile(pts, clip_percentile, axis=0)
        upper = np.percentile(pts, 100 - clip_percentile, axis=0)
    else:
        lower = pts.min(axis=0)
        upper = pts.max(axis=0)

    center = 0.5 * (lower + upper)
    half_range = 0.5 * (upper - lower)
    max_range = np.max(half_range)
    if max_range == 0:
        max_range = 1.0

    lower_limits = center - max_range * (1 + margin)
    upper_limits = center + max_range * (1 + margin)
    return lower_limits, upper_limits


def visualize_reconstruction(reconstruction_dir: Path,
                             clip_percentile: float = 2.0,
                             margin: float = 0.1):
    """Create visualizations of the SfM reconstruction"""
    
    # Load data
    with open(reconstruction_dir / 'reconstruction.json', 'r') as f:
        data = json.load(f)
    
    # Handle different JSON formats
    if 'points_3d' in data:
        # New format: {cameras: {id: {...}}, points_3d: {id: {...}}}
        cameras = [{'R': cam['R'], 't': cam['t']} for cam in data['cameras'].values()]
        points = [{'coordinates': pt.get('coordinates', pt.get('coords'))} 
                 for pt in data['points_3d'].values()]
    else:
        # Old format
        cameras = data['cameras']
        points = data['points']
    
    # Extract camera positions
    camera_positions = []
    for cam in cameras:
        R = np.array(cam['R'])
        t = np.array(cam['t']).reshape(3, 1)
        C = -R.T @ t  # Camera center
        camera_positions.append(C.ravel())
    
    camera_positions = np.array(camera_positions)
    
    # Extract 3D points
    points_3d = np.array([p['coordinates'] for p in points])
    
    # Combine points and camera centers for computing axis limits
    combined_points = np.vstack([points_3d, camera_positions]) if len(camera_positions) else points_3d
    lower_limits, upper_limits = compute_axis_limits(
        combined_points,
        clip_percentile=clip_percentile,
        margin=margin
    )

    # Create figure with subplots
    fig = plt.figure(figsize=(15, 10))
    
    # 3D view
    ax1 = fig.add_subplot(221, projection='3d')
    ax1.scatter(points_3d[:, 0], points_3d[:, 1], points_3d[:, 2], 
               c='blue', s=1, alpha=0.5, label='3D Points')
    ax1.scatter(camera_positions[:, 0], camera_positions[:, 1], camera_positions[:, 2],
               c='red', s=100, marker='^', label='Cameras')
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    ax1.set_title(f'3D Reconstruction\n{len(points)} points, {len(cameras)} cameras')
    ax1.legend()
    ax1.set_xlim(lower_limits[0], upper_limits[0])
    ax1.set_ylim(lower_limits[1], upper_limits[1])
    ax1.set_zlim(lower_limits[2], upper_limits[2])
    try:
        ax1.set_box_aspect(upper_limits - lower_limits)
    except AttributeError:
        # set_box_aspect is not available in older matplotlib versions
        pass
    
    # Top view (X-Y)
    ax2 = fig.add_subplot(222)
    ax2.scatter(points_3d[:, 0], points_3d[:, 1], c='blue', s=1, alpha=0.5)
    ax2.scatter(camera_positions[:, 0], camera_positions[:, 1], 
               c='red', s=100, marker='^')
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_title('Top View (X-Y plane)')
    ax2.grid(True)
    ax2.set_xlim(lower_limits[0], upper_limits[0])
    ax2.set_ylim(lower_limits[1], upper_limits[1])
    ax2.set_aspect('equal', adjustable='box')
    
    # Side view (X-Z)
    ax3 = fig.add_subplot(223)
    ax3.scatter(points_3d[:, 0], points_3d[:, 2], c='blue', s=1, alpha=0.5)
    ax3.scatter(camera_positions[:, 0], camera_positions[:, 2],
               c='red', s=100, marker='^')
    ax3.set_xlabel('X')
    ax3.set_ylabel('Z (depth)')
    ax3.set_title('Side View (X-Z plane)')
    ax3.grid(True)
    ax3.set_xlim(lower_limits[0], upper_limits[0])
    ax3.set_ylim(lower_limits[2], upper_limits[2])
    
    # Point depth distribution
    ax4 = fig.add_subplot(224)
    depth_values = points_3d[:, 2]
    if 0 < clip_percentile < 50:
        depth_lower = np.percentile(depth_values, clip_percentile)
        depth_upper = np.percentile(depth_values, 100 - clip_percentile)
        depth_values = depth_values[(depth_values >= depth_lower) & (depth_values <= depth_upper)]
    ax4.hist(depth_values, bins=50, color='blue', alpha=0.7, edgecolor='black')
    ax4.set_xlabel('Depth (Z)')
    ax4.set_ylabel('Number of Points')
    ax4.set_title('Point Depth Distribution')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save figure
    output_path = reconstruction_dir / 'reconstruction_visualization.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Visualization saved to: {output_path}")
    
    # Show plot
    plt.show()
    
    # Print statistics
    print("\n" + "="*60)
    print("RECONSTRUCTION SUMMARY")
    print("="*60)
    print(f"Cameras: {len(cameras)}")
    print(f"3D Points: {len(points):,}")
    print(f"\nPoint Cloud Extent:")
    print(f"  X: [{points_3d[:, 0].min():.2f}, {points_3d[:, 0].max():.2f}]")
    print(f"  Y: [{points_3d[:, 1].min():.2f}, {points_3d[:, 1].max():.2f}]")
    print(f"  Z: [{points_3d[:, 2].min():.2f}, {points_3d[:, 2].max():.2f}]")
    print(f"\nCamera Positions:")
    for i, pos in enumerate(camera_positions):
        print(f"  Camera {i}: [{pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}]")


def main():
    parser = argparse.ArgumentParser(
        description='Visualize SfM reconstruction'
    )
    parser.add_argument('reconstruction_dir', type=str,
                       help='Directory containing reconstruction.json')
    parser.add_argument('--clip-percentile', type=float, default=2.0,
                        help='Clip this percentile from min/max when computing axis limits '
                             '(range: 0-50, default: 2.0). Set to 0 to disable clipping.')
    parser.add_argument('--margin', type=float, default=0.1,
                        help='Extra margin (relative) added around axis limits (default: 0.1).')
    
    args = parser.parse_args()
    
    reconstruction_dir = Path(args.reconstruction_dir)
    
    if not (reconstruction_dir / 'reconstruction.json').exists():
        print(f"Error: reconstruction.json not found in {reconstruction_dir}")
        return
    
    visualize_reconstruction(
        reconstruction_dir,
        clip_percentile=max(0.0, min(args.clip_percentile, 50.0)),
        margin=max(0.0, args.margin)
    )


if __name__ == '__main__':
    main()

