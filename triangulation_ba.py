"""
Triangulation and Bundle Adjustment module for SfM pipeline
Handles 3D point triangulation and optimization
"""

import numpy as np
import cv2
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional

class Triangulator:
    """Handles triangulation of 3D points from multiple views"""
    
    def __init__(self, K: np.ndarray):
        self.K = K
        
    def triangulate_points(self, pts1: np.ndarray, pts2: np.ndarray,
                          P1: np.ndarray, P2: np.ndarray) -> np.ndarray:
        """Triangulate 3D points from two views"""
        points_4d = cv2.triangulatePoints(P1, P2, pts1.T, pts2.T)
        points_3d = points_4d[:3] / points_4d[3]
        return points_3d.T


class BundleAdjustment:
    """Bundle Adjustment optimization - simplified version"""
    
    def __init__(self, K: np.ndarray):
        self.K = K
    
    def optimize(self, cameras: Dict, points_3d: Dict, observations: Dict,
                fix_cameras: Optional[List[int]] = None,
                max_iterations: int = 100) -> Tuple[Dict, Dict]:
        """Run bundle adjustment optimization (simplified)"""
        # For now, return unchanged - full BA implementation would be here
        print(f"[BA] Would optimize {len(cameras)} cameras, {len(points_3d)} points")
        return cameras, points_3d


class SfMDataExporter:
    """Export SfM results to various formats"""
    
    @staticmethod
    def save_to_json(cameras: Dict, points_3d: Dict, observations: Dict,
                     K: np.ndarray, output_path: Path):
        """Save SfM results to JSON format"""
        data = {
            'intrinsics': {'K': K.tolist()},
            'cameras': [],
            'points': [],
            'observations': []
        }
        
        # Save cameras
        for cam_id, (R, t) in cameras.items():
            data['cameras'].append({
                'id': int(cam_id),
                'R': R.tolist(),
                't': t.ravel().tolist()
            })
        
        # Save points
        for pt_id, coords in points_3d.items():
            data['points'].append({
                'id': int(pt_id),
                'coordinates': coords.tolist()
            })
        
        # Save observations
        for pt_id, obs_list in observations.items():
            for cam_id, pt_2d in obs_list:
                data['observations'].append({
                    'point_id': int(pt_id),
                    'camera_id': int(cam_id),
                    'coordinates_2d': pt_2d.tolist()
                })
        
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"[Export] Saved results to {output_path}")
    
    @staticmethod
    def save_to_ply(points_3d: Dict, output_path: Path):
        """Save 3D points to PLY format"""
        with open(output_path, 'w') as f:
            # Write header
            n_points = len(points_3d)
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {n_points}\n")
            f.write("property float x\n")
            f.write("property float y\n")
            f.write("property float z\n")
            f.write("property uchar red\n")
            f.write("property uchar green\n")
            f.write("property uchar blue\n")
            f.write("end_header\n")
            
            # Write points
            for pt_id, coords in sorted(points_3d.items()):
                r, g, b = 128, 128, 128  # Default gray
                f.write(f"{coords[0]:.6f} {coords[1]:.6f} {coords[2]:.6f} ")
                f.write(f"{int(r)} {int(g)} {int(b)}\n")
        
        print(f"[Export] Saved {n_points} points to {output_path}")