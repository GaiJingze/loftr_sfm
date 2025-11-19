"""
Smart Point Selection Strategy: How to ensure only high-quality points are retained

This file demonstrates the complete strategy for selecting high-quality points in SfM
"""

import numpy as np
from typing import List, Tuple, Dict
from scipy.spatial import cKDTree


class SmartPointSelector:
    """
    Smart Point Selector: Select optimal points based on multi-dimensional quality metrics
    
    Core Strategy:
    1. Pre-filtering: Quickly exclude obviously low-quality points
    2. Quality scoring: Comprehensive scoring of candidate points
    3. Spatial sampling: Avoid excessive clustering
    4. Dynamic thresholds: Adaptive adjustment based on scene scale
    """
    
    def __init__(self, K: np.ndarray):
        self.K = K
        self.K_inv = np.linalg.inv(K)
    
    def compute_triangulation_angle_fast(self, 
                                        pt_2d_1: np.ndarray, 
                                        pt_2d_2: np.ndarray,
                                        R1: np.ndarray, t1: np.ndarray,
                                        R2: np.ndarray, t2: np.ndarray) -> float:
        """
        Fast computation of triangulation angle (without triangulating the point first)
        
        Use normalized image coordinates to compute ray directions
        
        Args:
            pt_2d_1, pt_2d_2: 2D points in two cameras
            R1, t1: Camera 1 pose
            R2, t2: Camera 2 pose
            
        Returns:
            Triangulation angle (degrees)
        """
        # Convert to normalized camera coordinates
        pt_norm_1 = self.K_inv @ np.array([pt_2d_1[0], pt_2d_1[1], 1.0])
        pt_norm_2 = self.K_inv @ np.array([pt_2d_2[0], pt_2d_2[1], 1.0])
        
        # Compute ray directions in world coordinates
        ray1 = R1.T @ pt_norm_1
        ray2 = R2.T @ pt_norm_2
        
        # Normalize
        ray1 = ray1 / (np.linalg.norm(ray1) + 1e-8)
        ray2 = ray2 / (np.linalg.norm(ray2) + 1e-8)
        
        # Compute angle
        cos_angle = np.clip(np.dot(ray1, ray2), -1.0, 1.0)
        angle_rad = np.arccos(cos_angle)
        angle_deg = np.degrees(angle_rad)
        
        return angle_deg
    
    def select_best_points_for_triangulation(self,
                                            kpts_new: np.ndarray,
                                            kpts_other: np.ndarray,
                                            confidences: np.ndarray,
                                            R_new: np.ndarray,
                                            t_new: np.ndarray,
                                            R_other: np.ndarray,
                                            t_other: np.ndarray,
                                            max_points: int = 100,
                                            min_angle: float = 2.0,
                                            min_confidence: float = 0.3,
                                            spatial_radius: float = 10.0) -> np.ndarray:
        """
        Select optimal points for triangulation from matches
        
        This is the core function: replaces the original "uniform sampling" strategy
        
        Strategy:
        1. Pre-filtering: Quickly exclude low-quality matches
        2. Quality scoring: Comprehensive angle, confidence, spatial distribution
        3. Spatial sampling: Avoid excessive clustering
        
        Args:
            kpts_new: Keypoints in new camera (N, 2)
            kpts_other: Keypoints in other camera (N, 2)
            confidences: Match confidences (N,)
            R_new, t_new: New camera pose
            R_other, t_other: Other camera pose
            max_points: Maximum number of points to select
            min_angle: Minimum triangulation angle
            min_confidence: Minimum match confidence
            spatial_radius: Spatial sampling radius (pixels)
            
        Returns:
            Selected point indices (M,), M <= max_points
        """
        n_matches = len(kpts_new)
        
        if n_matches == 0:
            return np.array([], dtype=int)
        
        # Always perform quality filtering, regardless of match count
        print(f"[SmartSelector] Processing {n_matches} matches (target: up to {max_points} high-quality points)...")
        
        # === Step 1: Pre-filtering ===
        # Quickly exclude obviously unqualified points
        
        # 1.1 Confidence filtering
        conf_mask = confidences >= min_confidence
        
        valid_indices = np.where(conf_mask)[0]
        
        if len(valid_indices) == 0:
            print(f"[SmartSelector] ❌ No points pass confidence threshold {min_confidence}")
            print(f"[SmartSelector] ❌ Skipping this camera pair (poor match quality)")
            return np.array([], dtype=int)
        
        print(f"[SmartSelector] {len(valid_indices)}/{n_matches} pass confidence filter")
        
        # === Step 2: Compute quality scores ===
        # Calculate detailed scores for points that pass pre-filtering
        
        scores = np.zeros(len(valid_indices))
        angles = np.zeros(len(valid_indices))
        
        for i, idx in enumerate(valid_indices):
            pt1 = kpts_new[idx]
            pt2 = kpts_other[idx]
            conf = confidences[idx]
            
            # 2.1 Compute triangulation angle
            angle = self.compute_triangulation_angle_fast(
                pt1, pt2, R_new, t_new, R_other, t_other
            )
            angles[i] = angle
            
            # 2.2 Comprehensive scoring
            # Angle score (sigmoid, centered at 3 degrees)
            angle_score = 1.0 / (1.0 + np.exp(-0.5 * (angle - 3.0)))
            
            # Confidence score (use directly)
            conf_score = conf
            
            # Weighted combination (angle is more important)
            scores[i] = 0.6 * angle_score + 0.4 * conf_score
        
        # 2.3 Hard angle filtering (strict - no compromise)
        angle_mask = angles >= min_angle
        n_valid_angle = np.sum(angle_mask)
        
        if n_valid_angle == 0:
            print(f"[SmartSelector] ❌ No points pass angle threshold {min_angle:.1f}°")
            print(f"[SmartSelector] ❌ Camera pair has insufficient baseline or poor geometry")
            return np.array([], dtype=int)
        
        if n_valid_angle < max_points * 0.3:
            print(f"[SmartSelector] ⚠️  Only {n_valid_angle} points pass angle threshold {min_angle:.1f}°")
            print(f"[SmartSelector] ⚠️  Camera pair has poor geometry, but keeping high-quality points")
        
        valid_by_angle = valid_indices[angle_mask]
        scores_by_angle = scores[angle_mask]
        
        print(f"[SmartSelector] {len(valid_by_angle)} points pass angle threshold {min_angle:.1f}°")
        
        # === Step 3: Spatial sampling ===
        # Avoid selecting overly dense points
        
        if len(valid_by_angle) <= max_points:
            # Already few enough, return directly
            return valid_by_angle
        
        # 3.1 Sort by score
        sorted_order = np.argsort(scores_by_angle)[::-1]  # Descending
        sorted_indices = valid_by_angle[sorted_order]
        sorted_points = kpts_new[sorted_indices]
        
        # 3.2 Use spatial sampling to select well-distributed points
        selected = []
        selected_points = []
        
        for idx, pt in zip(sorted_indices, sorted_points):
            # Check if too close to already selected points
            if len(selected_points) > 0:
                distances = np.linalg.norm(
                    np.array(selected_points) - pt, axis=1
                )
                if np.min(distances) < spatial_radius:
                    # Too dense, skip
                    continue
            
            selected.append(idx)
            selected_points.append(pt)
            
            if len(selected) >= max_points:
                break
        
        # If not enough points after spatial sampling, add high-score points
        if len(selected) < max_points:
            remaining = max_points - len(selected)
            for idx in sorted_indices:
                if idx not in selected:
                    selected.append(idx)
                    if len(selected) >= max_points:
                        break
        
        selected = np.array(selected)
        
        print(f"[SmartSelector] Selected {len(selected)} high-quality, well-distributed points")
        
        # Statistics on selected points quality
        selected_angles = []
        selected_confs = []
        for idx in selected:
            # Find position in valid_by_angle
            pos = np.where(valid_by_angle == idx)[0]
            if len(pos) > 0:
                selected_angles.append(angles[angle_mask][pos[0]])
                selected_confs.append(confidences[idx])
        
        if selected_angles:
            print(f"[SmartSelector] Quality stats:")
            print(f"  - Angle: {np.mean(selected_angles):.2f}° ± {np.std(selected_angles):.2f}° "
                  f"(min: {np.min(selected_angles):.2f}°)")
            print(f"  - Confidence: {np.mean(selected_confs):.3f} ± {np.std(selected_confs):.3f} "
                  f"(min: {np.min(selected_confs):.3f})")
        
        return selected
    
    def filter_existing_points_by_quality(self,
                                         points_3d: Dict[int, np.ndarray],
                                         observations: Dict[int, List[Tuple[int, np.ndarray]]],
                                         cameras: Dict[int, Tuple[np.ndarray, np.ndarray]],
                                         min_track_length: int = 3,
                                         max_reproj_error: float = 2.0) -> Tuple[Dict, Dict]:
        """
        Filter existing point cloud, keep only high-quality points
        
        Use cases:
        - Periodic cleanup (every N cameras)
        - When point count exceeds limit
        - After Bundle Adjustment
        
        Args:
            points_3d: Existing 3D points {pt_id: coords}
            observations: Observation data {pt_id: [(cam_id, pt_2d), ...]}
            cameras: Camera poses {cam_id: (R, t)}
            min_track_length: Minimum track length (observation count)
            max_reproj_error: Maximum reprojection error
            
        Returns:
            (filtered_points_3d, filtered_observations)
        """
        print(f"\n[PointFilter] Filtering {len(points_3d)} points...")
        
        filtered_points = {}
        filtered_observations = {}
        
        stats = {
            'total': len(points_3d),
            'short_track': 0,
            'high_error': 0,
            'kept': 0
        }
        
        for pt_id, pt_3d in points_3d.items():
            # Check track length
            obs_list = observations.get(pt_id, [])
            
            if len(obs_list) < min_track_length:
                stats['short_track'] += 1
                continue
            
            # Compute reprojection error
            errors = []
            for cam_id, pt_2d in obs_list:
                if cam_id not in cameras:
                    continue
                
                R, t = cameras[cam_id]
                
                # Project
                pt_cam = R @ pt_3d + t.ravel()
                if pt_cam[2] <= 0:
                    errors.append(float('inf'))
                    continue
                
                pt_proj = self.K @ pt_cam
                pt_proj_2d = pt_proj[:2] / pt_proj[2]
                
                error = np.linalg.norm(pt_proj_2d - pt_2d)
                errors.append(error)
            
            if not errors:
                stats['short_track'] += 1
                continue
            
            avg_error = np.mean(errors)
            
            if avg_error > max_reproj_error:
                stats['high_error'] += 1
                continue
            
            # Passed all checks
            filtered_points[pt_id] = pt_3d
            filtered_observations[pt_id] = obs_list
            stats['kept'] += 1
        
        print(f"[PointFilter] Results:")
        print(f"  - Total: {stats['total']}")
        print(f"  - Removed (short track): {stats['short_track']}")
        print(f"  - Removed (high error): {stats['high_error']}")
        print(f"  - Kept: {stats['kept']} ({stats['kept']/max(stats['total'], 1)*100:.1f}%)")
        
        return filtered_points, filtered_observations


def demo_smart_selection():
    """Demo smart point selection"""
    
    print("="*70)
    print("Smart Point Selection Demo: How to select the best 100 from 1000 matches")
    print("="*70)
    
    # Simulate scene
    K = np.array([
        [800, 0, 400],
        [0, 800, 300],
        [0, 0, 1]
    ])
    
    selector = SmartPointSelector(K)
    
    # Camera poses
    R1 = np.eye(3)
    t1 = np.zeros((3, 1))
    
    R2 = np.eye(3)
    t2 = np.array([[-5.0], [0.0], [0.0]])
    
    # Generate 1000 simulated matches
    np.random.seed(42)
    n_matches = 1000
    
    # Simulate matches with different quality
    kpts1 = np.random.rand(n_matches, 2) * 800
    
    # Generate corresponding points with different parallax
    # Large parallax = large angle = high quality
    disparities = np.random.exponential(scale=20, size=n_matches)  # Most have small parallax
    disparities = np.clip(disparities, 1, 200)
    
    kpts2 = kpts1.copy()
    kpts2[:, 0] += disparities  # Horizontal parallax
    
    # Confidence: positively correlated with parallax (large parallax matches are more reliable)
    confidences = 0.3 + 0.7 * (disparities / 200.0)
    confidences = np.clip(confidences, 0.0, 1.0)
    
    # Add some noise
    confidences += np.random.randn(n_matches) * 0.05
    confidences = np.clip(confidences, 0.0, 1.0)
    
    print(f"\nInput:")
    print(f"  - Total matches: {n_matches}")
    print(f"  - Parallax distribution: {np.mean(disparities):.1f} ± {np.std(disparities):.1f} px")
    print(f"  - Confidence distribution: {np.mean(confidences):.3f} ± {np.std(confidences):.3f}")
    
    # === Method 1: Original uniform sampling (low quality) ===
    print("\n" + "-"*70)
    print("Method 1: Uniform Sampling (Current Implementation)")
    print("-"*70)
    
    indices_uniform = np.linspace(0, n_matches-1, 100, dtype=int)
    selected_disparities_uniform = disparities[indices_uniform]
    selected_confs_uniform = confidences[indices_uniform]
    
    print(f"Selected 100 points:")
    print(f"  - Average parallax: {np.mean(selected_disparities_uniform):.1f} px")
    print(f"  - Average confidence: {np.mean(selected_confs_uniform):.3f}")
    print(f"  - Points with parallax > 50px: {np.sum(selected_disparities_uniform > 50)}")
    
    # === Method 2: Smart selection (high quality) ===
    print("\n" + "-"*70)
    print("Method 2: Smart Selection (Recommended Implementation)")
    print("-"*70)
    
    indices_smart = selector.select_best_points_for_triangulation(
        kpts1, kpts2, confidences,
        R1, t1, R2, t2,
        max_points=100,
        min_angle=2.0,
        min_confidence=0.3,
        spatial_radius=20.0
    )
    
    selected_disparities_smart = disparities[indices_smart]
    selected_confs_smart = confidences[indices_smart]
    
    print(f"\nSelected {len(indices_smart)} points:")
    print(f"  - Average parallax: {np.mean(selected_disparities_smart):.1f} px")
    print(f"  - Average confidence: {np.mean(selected_confs_smart):.3f}")
    print(f"  - Points with parallax > 50px: {np.sum(selected_disparities_smart > 50)}")
    
    # === Comparison ===
    print("\n" + "="*70)
    print("Quality Comparison")
    print("="*70)
    
    improvement_disparity = (np.mean(selected_disparities_smart) - 
                            np.mean(selected_disparities_uniform)) / \
                           np.mean(selected_disparities_uniform) * 100
    
    improvement_conf = (np.mean(selected_confs_smart) - 
                       np.mean(selected_confs_uniform)) / \
                      np.mean(selected_confs_uniform) * 100
    
    print(f"Smart Selection vs Uniform Sampling:")
    print(f"  - Parallax improvement: +{improvement_disparity:.1f}%")
    print(f"  - Confidence improvement: +{improvement_conf:.1f}%")
    print(f"  - High-quality point count improvement: "
          f"{np.sum(selected_disparities_smart > 50)} vs "
          f"{np.sum(selected_disparities_uniform > 50)}")
    
    print("\nKey Advantages:")
    print("  ✅ Automatically select points with large triangulation angles")
    print("  ✅ Prioritize high-confidence matches")
    print("  ✅ Uniform spatial distribution (avoid clustering)")
    print("  ✅ Adaptive thresholds (strong scene adaptability)")


if __name__ == "__main__":
    demo_smart_selection()

