"""
Main Structure from Motion pipeline using LoFTR
Orchestrates the complete reconstruction process
"""

import numpy as np
import cv2
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import time
import json

from loftr_matcher import LoFTRMatcher
from pose_estimation import PoseEstimator
from triangulation_ba import Triangulator, BundleAdjustment, SfMDataExporter


class LoFTRSfMPipeline:
    """
    Complete SfM pipeline using LoFTR for feature matching
    """
    
    def __init__(self, K: np.ndarray, output_dir: Path, 
                 loftr_model: str = 'outdoor',
                 match_threshold: float = 0.2):
        """
        Initialize SfM pipeline
        
        Args:
            K: Camera intrinsic matrix
            output_dir: Directory for output files
            loftr_model: LoFTR model type ('outdoor' or 'indoor')
            match_threshold: Matching confidence threshold
        """
        self.K = K
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.matcher = LoFTRMatcher(model_type=loftr_model, 
                                   match_threshold=match_threshold)
        self.pose_estimator = PoseEstimator(K)
        self.triangulator = Triangulator(K)
        self.bundle_adjustment = BundleAdjustment(K)
        
        # Storage for reconstruction
        self.cameras = {}
        self.points_3d = {}
        self.observations = {}
        self.image_paths = []
        
    def load_images(self, image_dir: Path, extensions: List[str] = None) -> List[Path]:
        """
        Load all images from directory
        
        Args:
            image_dir: Directory containing images
            extensions: List of valid extensions
            
        Returns:
            List of image paths
        """
        if extensions is None:
            extensions = ['.jpg', '.jpeg', '.png', '.JPG', '.PNG']
        
        image_paths = []
        for ext in extensions:
            image_paths.extend(sorted(image_dir.glob(f'*{ext}')))
        
        self.image_paths = image_paths
        print(f"[Pipeline] Loaded {len(image_paths)} images from {image_dir}")
        
        return image_paths
    
    def match_all_pairs(self, image_paths: List[Path], 
                       save_matches: bool = True) -> Dict:
        """
        Match features between all image pairs
        
        Args:
            image_paths: List of image paths
            save_matches: Whether to save matches to disk
            
        Returns:
            Dictionary of matches
        """
        print("\n[Pipeline] Starting feature matching...")
        start_time = time.time()
        
        matches_dict = self.matcher.match_multiple(image_paths)
        
        if save_matches:
            matches_dir = self.output_dir / 'matches'
            self.matcher.save_matches(matches_dict, matches_dir)
        
        elapsed = time.time() - start_time
        n_pairs = len(image_paths) * (len(image_paths) - 1) // 2
        print(f"[Pipeline] Matched {n_pairs} pairs in {elapsed:.2f}s")
        
        return matches_dict
    
    def find_best_initial_pair(self, matches_dict: Dict) -> Tuple[int, int]:
        """
        Find the best initial pair for reconstruction
        
        Args:
            matches_dict: Dictionary of all matches
            
        Returns:
            Indices of best initial pair
        """
        best_pair = None
        best_score = 0
        
        n_images = len(self.image_paths)
        
        for i in range(n_images):
            for j in range(i + 1, n_images):
                if (i, j) in matches_dict:
                    matches = matches_dict[(i, j)]
                    
                    # Score based on number of matches and distribution
                    n_matches = len(matches['keypoints0'])
                    
                    if n_matches > 100:  # Minimum matches required
                        # Check spatial distribution
                        pts = matches['keypoints0']
                        std_x = np.std(pts[:, 0])
                        std_y = np.std(pts[:, 1])
                        distribution_score = min(std_x, std_y)
                        
                        score = n_matches * distribution_score
                        
                        if score > best_score:
                            best_score = score
                            best_pair = (i, j)
        
        print(f"[Pipeline] Best initial pair: {best_pair} "
              f"({self.image_paths[best_pair[0]].name} - "
              f"{self.image_paths[best_pair[1]].name})")
        
        return best_pair
    
    def initialize_reconstruction(self, matches_dict: Dict, 
                                 initial_pair: Tuple[int, int]) -> bool:
        """
        Initialize reconstruction with first two views
        
        Args:
            matches_dict: Dictionary of all matches
            initial_pair: Indices of initial image pair
            
        Returns:
            Success flag
        """
        i, j = initial_pair
        matches = matches_dict[(i, j)]
        
        pts1 = matches['keypoints0']
        pts2 = matches['keypoints1']
        confidence = matches['confidence']
        
        print(f"\n[Pipeline] Initializing with {len(pts1)} matches")
        
        # Estimate relative pose
        pose_result = self.pose_estimator.estimate_relative_pose(
            pts1, pts2, confidence, ransac_threshold=1.0
        )
        
        if pose_result['num_inliers'] < 30:
            print(f"[Pipeline] Too few inliers: {pose_result['num_inliers']}")
            return False
        
        print(f"[Pipeline] Found {pose_result['num_inliers']} inliers "
              f"({pose_result['inlier_ratio']:.1%})")
        
        # Set up initial cameras
        self.cameras[i] = (np.eye(3), np.zeros((3, 1)))
        self.cameras[j] = (pose_result['R'], pose_result['t'])
        
        # Triangulate initial points
        P1 = self.K @ np.hstack([np.eye(3), np.zeros((3, 1))])
        P2 = self.K @ np.hstack([pose_result['R'], pose_result['t']])
        
        # Use only inlier matches
        inlier_mask = pose_result['inliers']
        pts1_inliers = pts1[inlier_mask]
        pts2_inliers = pts2[inlier_mask]
        
        points_3d = self.triangulator.triangulate_points(
            pts1_inliers, pts2_inliers, P1, P2
        )
        
        # Filter points by reprojection error and depth
        valid_points = []
        point_id = 0
        
        for idx, pt_3d in enumerate(points_3d):
            # Check if point is in front of both cameras
            if pt_3d[2] > 0:  # In front of first camera
                # Transform to second camera
                pt_cam2 = pose_result['R'] @ pt_3d + pose_result['t'].ravel()
                
                if pt_cam2[2] > 0:  # In front of second camera
                    # Compute reprojection error
                    reproj1 = self.project_point(pt_3d, np.eye(3), 
                                                np.zeros((3, 1)))
                    reproj2 = self.project_point(pt_3d, pose_result['R'], 
                                                pose_result['t'])
                    
                    err1 = np.linalg.norm(reproj1 - pts1_inliers[idx])
                    err2 = np.linalg.norm(reproj2 - pts2_inliers[idx])
                    
                    if err1 < 2.0 and err2 < 2.0:  # Reprojection threshold
                        self.points_3d[point_id] = pt_3d
                        self.observations[point_id] = [
                            (i, pts1_inliers[idx]),
                            (j, pts2_inliers[idx])
                        ]
                        valid_points.append(pt_3d)
                        point_id += 1
        
        print(f"[Pipeline] Initialized with {len(valid_points)} 3D points")
        
        return len(valid_points) > 50
    
    def project_point(self, pt_3d: np.ndarray, R: np.ndarray, 
                     t: np.ndarray) -> np.ndarray:
        """
        Project 3D point to image
        
        Args:
            pt_3d: 3D point
            R: Rotation matrix
            t: Translation vector
            
        Returns:
            2D image point
        """
        pt_cam = R @ pt_3d + t.ravel()
        pt_img = self.K @ pt_cam
        return (pt_img[:2] / pt_img[2]).ravel()
    
    def run(self, image_dir: Path, ba_frequency: int = 5):
        """
        Run complete SfM pipeline
        
        Args:
            image_dir: Directory containing images
            ba_frequency: Run BA every N images
        """
        print("\n" + "="*50)
        print("Starting LoFTR-based Structure from Motion")
        print("="*50)
        
        # Load images
        image_paths = self.load_images(image_dir)
        
        if len(image_paths) < 2:
            print("[Pipeline] Need at least 2 images for reconstruction")
            return
        
        # Match all pairs
        matches_dict = self.match_all_pairs(image_paths)
        
        # Find best initial pair
        initial_pair = self.find_best_initial_pair(matches_dict)
        
        # Initialize reconstruction
        if not self.initialize_reconstruction(matches_dict, initial_pair):
            print("[Pipeline] Failed to initialize reconstruction")
            return
        
        # Save results
        self.save_results()
        
        print("\n" + "="*50)
        print("Reconstruction completed!")
        print(f"Reconstructed {len(self.cameras)} cameras and "
              f"{len(self.points_3d)} 3D points")
        print("="*50)
    
    def save_results(self):
        """Save reconstruction results"""
        # Save to JSON
        json_path = self.output_dir / 'reconstruction.json'
        SfMDataExporter.save_to_json(
            self.cameras, self.points_3d, self.observations,
            self.K, json_path
        )
        
        # Save point cloud
        ply_path = self.output_dir / 'point_cloud.ply'
        SfMDataExporter.save_to_ply(self.points_3d, ply_path)
        
        print(f"[Pipeline] Results saved to {self.output_dir}")