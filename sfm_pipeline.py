"""
Main Structure from Motion pipeline using LoFTR
Orchestrates the complete reconstruction process

OPTIMIZED VERSION with Quality Assurance:
- Triangulation angle checking
- Smart point selection
- Track length filtering
- Global point count control
- Periodic cleanup
"""

import numpy as np
import cv2
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import time
import json
from tqdm import tqdm

from loftr_matcher import LoFTRMatcher
from pose_estimation import PoseEstimator
from triangulation_ba import Triangulator, BundleAdjustment, SfMDataExporter
from quality_config import PipelineConfig, QualityThresholds, PointCountLimits, CleanupConfig
from smart_point_selection import SmartPointSelector
from logger_util import PipelineLogger


class LoFTRSfMPipeline:
    """
    Complete SfM pipeline using LoFTR for feature matching
    """
    
    def __init__(self, K: np.ndarray, output_dir: Path, 
                 loftr_model: str = 'outdoor',
                 match_threshold: float = 0.2,
                 config: Optional[PipelineConfig] = None,
                 logger: Optional[PipelineLogger] = None):
        """
        Initialize SfM pipeline
        
        Args:
            K: Camera intrinsic matrix
            output_dir: Directory for output files
            loftr_model: LoFTR model type ('outdoor' or 'indoor')
            match_threshold: Matching confidence threshold
            config: Pipeline configuration (uses default if None)
            logger: Optional logger instance (if None, uses print)
        """
        self.K = K
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logger
        
        # Load or create configuration
        if config is None:
            self.config = PipelineConfig.default()
            self._log("[Pipeline] Using default quality configuration")
        else:
            self.config = config
            self._log("[Pipeline] Using custom quality configuration")
        
        # Print configuration summary
        if self.config.verbose:
            self.config.print_summary()
        
        # Initialize components
        self.matcher = LoFTRMatcher(model_type=loftr_model, 
                                   match_threshold=match_threshold)
        self.pose_estimator = PoseEstimator(K)
        self.triangulator = Triangulator(K)
        self.bundle_adjustment = BundleAdjustment(K)
        
        # Initialize smart point selector
        if self.config.use_smart_selection:
            self.smart_selector = SmartPointSelector(K)
            self._log("[Pipeline] Smart point selection ENABLED")
        else:
            self.smart_selector = None
            self._log("[Pipeline] Smart point selection DISABLED (using uniform sampling)")
        
        # Storage for reconstruction
        self.cameras = {}
        self.points_3d = {}
        self.observations = {}
        self.image_paths = []
        
        # Metrics storage
        self.metrics = {
            'reprojection_errors': [],
            'point_cloud_density': None,
            'point_distribution_uniformity': None,
            'observation_density': None,
            'triangulation_angles': [],
            'match_confidences': [],
            'track_lengths': []
        }
        
        # Cleanup statistics
        self.cleanup_stats = {
            'total_cleanups': 0,
            'points_removed_short_track': 0,
            'points_removed_high_error': 0,
            'points_removed_total': 0
        }
    
    def _log(self, message: str, to_console: bool = False):
        """Log message to file, optionally to console"""
        if self.logger:
            self.logger.log(message, to_console)
        else:
            if to_console:
                print(message)
        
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
        self._log(f"[Pipeline] Loaded {len(image_paths)} images from {image_dir}")
        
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
        self._log("\n[Pipeline] Starting feature matching...")
        start_time = time.time()
        
        matches_dict = self.matcher.match_multiple(image_paths)
        
        if save_matches:
            matches_dir = self.output_dir / 'matches'
            self.matcher.save_matches(matches_dict, matches_dir)
        
        elapsed = time.time() - start_time
        n_pairs = len(image_paths) * (len(image_paths) - 1) // 2
        self._log(f"[Pipeline] Matched {n_pairs} pairs in {elapsed:.2f}s")
        
        return matches_dict
    
    def find_best_initial_pair(self, matches_dict: Dict) -> Tuple[int, int]:
        """
        Find the best initial pair for reconstruction
        
        Args:
            matches_dict: Dictionary of all matches
            
        Returns:
            Indices of best initial pair
            
        Note:
            Scoring considers:
            - Number of matches (30%)
            - Spatial distribution (20%)
            - Connectivity to other cameras (50%) - prevents isolated pairs
        """
        best_pair = None
        best_score = 0
        
        n_images = len(self.image_paths)
        
        # Pre-compute connectivity for each camera
        # Connectivity = total matches with all other cameras
        self._log("[Pipeline] Computing camera connectivity...")
        connectivity = {}
        for i in range(n_images):
            total_matches = 0
            n_connections = 0
            for j in range(n_images):
                if i != j:
                    pair_key = tuple(sorted([i, j]))
                    if pair_key in matches_dict:
                        total_matches += len(matches_dict[pair_key]['keypoints0'])
                        n_connections += 1
            connectivity[i] = (total_matches, n_connections)
        
        # Find top connected cameras
        sorted_cams = sorted(connectivity.items(), key=lambda x: x[1][0], reverse=True)
        self._log(f"[Pipeline] Top 5 most connected cameras:")
        for cam_id, (matches, conns) in sorted_cams[:5]:
            self._log(f"  Camera {cam_id}: {matches} total matches, {conns} connections")
        
        # Evaluate all pairs
        for i in range(n_images):
            for j in range(i + 1, n_images):
                if (i, j) in matches_dict:
                    matches = matches_dict[(i, j)]
                    
                    # 1. Number of matches
                    n_matches = len(matches['keypoints0'])
                    
                    if n_matches < 100:  # Minimum matches required
                        continue
                    
                    # 2. Spatial distribution
                    # 2. Spatial distribution
                    pts = matches['keypoints0']
                    std_x = np.std(pts[:, 0])
                    std_y = np.std(pts[:, 1])
                    distribution_score = min(std_x, std_y)
                    # 3. Connectivity (key improvement!)
                    conn_i, n_conn_i = connectivity[i]
                    conn_j, n_conn_j = connectivity[j]
                    connectivity_score = (conn_i + conn_j) / 2.0
                    
                    # Normalize scores
                    match_score = n_matches / 1000.0  # Normalize to ~1.0
                    dist_score = distribution_score / 100.0  # Normalize to ~1.0
                    conn_score = connectivity_score / 10000.0  # Normalize to ~1.0
                    
                    # Combined score with connectivity weighted heavily
                    score = (
                        0.3 * match_score +
                        0.2 * dist_score +
                        0.5 * conn_score  # Connectivity is most important!
                    )
                    
                    if score > best_score:
                        best_score = score
                        best_pair = (i, j)
        
        if best_pair:
            i, j = best_pair
            conn_i, n_conn_i = connectivity[i]
            conn_j, n_conn_j = connectivity[j]
            self._log(f"[Pipeline] Best initial pair: {best_pair} "
                  f"({self.image_paths[i].name} - {self.image_paths[j].name})")
            self._log(f"  Camera {i}: {conn_i} total matches, {n_conn_i} connections")
            self._log(f"  Camera {j}: {conn_j} total matches, {n_conn_j} connections")
            self._log(f"  Pair matches: {len(matches_dict[best_pair]['keypoints0'])}")
        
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
        
        self._log(f"\n[Pipeline] Initializing with {len(pts1)} matches")
        
        # Estimate relative pose
        pose_result = self.pose_estimator.estimate_relative_pose(
            pts1, pts2, confidence, ransac_threshold=1.0
        )
        
        if pose_result['num_inliers'] < 30:
            self._log(f"[Pipeline] Too few inliers: {pose_result['num_inliers']}")
            return False
        
        self._log(f"[Pipeline] Found {pose_result['num_inliers']} inliers "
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
        
        self._log(f"[Pipeline] Initialized with {len(valid_points)} 3D points")
        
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
    
    def add_next_camera(self, matches_dict: Dict, 
                       min_matches: int = 50,
                       max_candidates: int = 20) -> Optional[int]:
        """
        Find and add the next best camera to reconstruction (HIGHLY OPTIMIZED)
        
        Args:
            matches_dict: Dictionary of all matches
            min_matches: Minimum 2D-3D correspondences required
            max_candidates: Maximum number of candidate cameras to evaluate in detail
            
        Returns:
            Index of added camera, or None if failed
        """
        reconstructed = set(self.cameras.keys())
        unreconstructed = set(range(len(self.image_paths))) - reconstructed
        
        if not unreconstructed:
            return None
        
        # OPTIMIZATION 1: Build inverse index (point_id -> observations)
        # This is much faster than iterating observations for each camera
        point_to_cameras = {}
        for pt_id, obs_list in self.observations.items():
            point_to_cameras[pt_id] = {}
            for cam_id, pt_2d in obs_list:
                point_to_cameras[pt_id][cam_id] = pt_2d
        
        # OPTIMIZATION 2: Quick scoring - count matches with reconstructed cameras
        # This helps us focus on the most promising candidates
        candidate_scores = {}
        for cam_idx in unreconstructed:
            match_count = 0
            for recon_cam in reconstructed:
                pair_key = tuple(sorted([cam_idx, recon_cam]))
                if pair_key in matches_dict:
                    match_count += len(matches_dict[pair_key]['keypoints0'])
            candidate_scores[cam_idx] = match_count
        
        # OPTIMIZATION 3: Only evaluate top candidates in detail
        top_candidates = sorted(candidate_scores.items(), key=lambda x: x[1], reverse=True)
        top_candidates = [cam_idx for cam_idx, score in top_candidates[:max_candidates] if score > 0]
        
        if not top_candidates:
            return None
        
        best_camera = None
        best_score = 0
        best_correspondences = None
        
        # OPTIMIZATION 4: Stricter matching threshold for better quality
        match_threshold = 1.0  # Reduced from 2.0 for better precision
        
        # Find camera with most HIGH-QUALITY 2D-3D correspondences
        for cam_idx in top_candidates:
            correspondences_2d = []
            correspondences_3d = []
            point_ids = []
            
            # Check matches with reconstructed cameras
            for recon_cam in reconstructed:
                pair_key = tuple(sorted([cam_idx, recon_cam]))
                if pair_key not in matches_dict:
                    continue
                
                matches = matches_dict[pair_key]
                
                # Determine which keypoints correspond to which camera
                if pair_key[0] == cam_idx:
                    kpts_new = matches['keypoints0']
                    kpts_recon = matches['keypoints1']
                else:
                    kpts_new = matches['keypoints1']
                    kpts_recon = matches['keypoints0']
                
                # OPTIMIZATION 5: Use KDTree for fast nearest neighbor search
                # This is much faster than computing all distances
                if len(kpts_recon) > 0:
                    from scipy.spatial import cKDTree
                    
                    # Build list of observations for this camera
                    obs_points = []
                    obs_pt_ids = []
                    for pt_id in point_to_cameras:
                        if recon_cam in point_to_cameras[pt_id]:
                            obs_points.append(point_to_cameras[pt_id][recon_cam])
                            obs_pt_ids.append(pt_id)
                    
                    if len(obs_points) == 0:
                        continue
                    
                    obs_points = np.array(obs_points)
                    
                    # Build KDTree for fast nearest neighbor search
                    tree = cKDTree(obs_points)
                    
                    # Query all keypoints at once
                    distances, indices = tree.query(kpts_recon, k=1)
                    
                    # Filter by distance threshold
                    valid_mask = distances < match_threshold
                    
                    for i in np.where(valid_mask)[0]:
                        pt_id = obs_pt_ids[indices[i]]
                        correspondences_2d.append(kpts_new[i])
                        correspondences_3d.append(self.points_3d[pt_id])
                        point_ids.append(pt_id)
            
            n_correspondences = len(correspondences_2d)
            if n_correspondences > best_score and n_correspondences >= min_matches:
                best_score = n_correspondences
                best_camera = cam_idx
                best_correspondences = (correspondences_2d, correspondences_3d, point_ids)
        
        if best_camera is None:
            return None
        
        # Estimate pose using PnP
        pts_2d = np.array(best_correspondences[0], dtype=np.float32)
        pts_3d = np.array(best_correspondences[1], dtype=np.float32)
        point_ids = best_correspondences[2]
        
        # Log camera addition (to console for progress tracking)
        msg = f"[Pipeline] Adding camera {best_camera} ({self.image_paths[best_camera].name}) with {len(pts_2d)} 2D-3D correspondences"
        self._log(msg, to_console=True)
        tqdm.write(msg)
        
        # Solve PnP with RANSAC
        success, rvec, tvec, inliers = cv2.solvePnPRansac(
            pts_3d, pts_2d, self.K, None,
            iterationsCount=1000,
            reprojectionError=2.0,
            confidence=0.999,
            flags=cv2.SOLVEPNP_EPNP
        )
        
        if not success or inliers is None or len(inliers) < min_matches:
            msg = f"[Pipeline] PnP failed for camera {best_camera}"
            self._log(msg)
            tqdm.write(msg)
            return None
        
        # Convert to rotation matrix
        R, _ = cv2.Rodrigues(rvec)
        t = tvec.reshape(3, 1)
        
        msg = f"[Pipeline] PnP succeeded with {len(inliers)} inliers ({len(inliers)/len(pts_2d):.1%})"
        self._log(msg)
        tqdm.write(msg)
        
        # Add camera
        self.cameras[best_camera] = (R, t)
        
        # Update observations for inlier points
        inlier_indices = inliers.ravel()
        for idx in inlier_indices:
            pt_id = point_ids[idx]
            pt_2d = pts_2d[idx]
            self.observations[pt_id].append((best_camera, pt_2d))
        
        # Triangulate new points with this camera
        self.triangulate_new_points(best_camera, matches_dict)
        
        return best_camera
    
    def triangulate_new_points(self, new_cam_idx: int, matches_dict: Dict):
        """
        Triangulate new 3D points using newly added camera (OPTIMIZED)
        
        MAJOR IMPROVEMENTS:
        - Dynamic max_points_per_pair based on current point count
        - Smart point selection (quality-based) instead of uniform sampling
        - Match confidence filtering
        - Global point count control
        
        Args:
            new_cam_idx: Index of newly added camera
            matches_dict: Dictionary of all matches
        """
        R_new, t_new = self.cameras[new_cam_idx]
        P_new = self.K @ np.hstack([R_new, t_new])
        
        new_points_count = 0
        current_points = len(self.points_3d)
        
        # === GLOBAL POINT COUNT CONTROL ===
        if current_points >= self.config.point_limits.max_total_points * self.config.point_limits.warning_threshold:
            if self.config.verbose:
                self._log(f"[Pipeline] ⚠️  Approaching point limit ({current_points}/{self.config.point_limits.max_total_points}), "
                          f"skipping triangulation")
            return
        
        # === DYNAMIC MAX_POINTS_PER_PAIR ===
        # Adjust based on current point count
        limits = self.config.point_limits
        if current_points < limits.early_stage_point_limit:
            max_points_per_pair = limits.max_points_per_pair_early
            stage = "early"
        elif current_points < limits.mid_stage_point_limit:
            max_points_per_pair = limits.max_points_per_pair_mid
            stage = "mid"
        else:
            max_points_per_pair = limits.max_points_per_pair_late
            stage = "late"
        
        # === PER-CAMERA POINT BUDGET ===
        # Limit total points from this camera (prevent explosion from N camera pairs)
        n_existing_cameras = len(self.cameras) - 1  # Exclude the new camera itself
        
        # Calculate budget: distribute total capacity across all camera pairs
        if n_existing_cameras > 0:
            max_points_this_camera = max_points_per_pair * min(10, max(3, n_existing_cameras // 5))
        else:
            max_points_this_camera = max_points_per_pair * 5
        
        if self.config.verbose:
            self._log(f"[Pipeline] Triangulation stage: {stage}, max_points/pair: {max_points_per_pair}, "
                      f"max_points_this_camera: {max_points_this_camera}, current points: {current_points:,}")
        
        # OPTIMIZATION 1: Build spatial index for existing observations
        from scipy.spatial import cKDTree
        
        camera_kdtrees = {}
        camera_pt_ids = {}
        
        for cam_id in [new_cam_idx] + list(self.cameras.keys()):
            obs_points = []
            pt_ids = []
            for pt_id, obs_list in self.observations.items():
                for obs_cam, obs_pt in obs_list:
                    if obs_cam == cam_id:
                        obs_points.append(obs_pt)
                        pt_ids.append(pt_id)
            
            if obs_points:
                camera_kdtrees[cam_id] = cKDTree(np.array(obs_points))
                camera_pt_ids[cam_id] = pt_ids
        
        # Try to triangulate with all other reconstructed cameras
        for other_cam in self.cameras.keys():
            if other_cam == new_cam_idx:
                continue
            
            # Check per-camera budget
            if new_points_count >= max_points_this_camera:
                if self.config.verbose:
                    self._log(f"[Pipeline] Reached per-camera point budget ({new_points_count}/{max_points_this_camera}), "
                              f"stopping triangulation for camera {new_cam_idx}")
                break
            
            # Get matches between these cameras
            pair_key = tuple(sorted([new_cam_idx, other_cam]))
            if pair_key not in matches_dict:
                continue
            
            matches = matches_dict[pair_key]
            
            # Determine keypoint order
            if pair_key[0] == new_cam_idx:
                kpts_new = matches['keypoints0']
                kpts_other = matches['keypoints1']
            else:
                kpts_new = matches['keypoints1']
                kpts_other = matches['keypoints0']
            
            # Get confidences
            confidences = matches.get('confidence', np.ones(len(kpts_new)))
            
            # === DYNAMIC PER-PAIR QUOTA ===
            # Adjust quota based on remaining budget
            remaining_budget = max_points_this_camera - new_points_count
            effective_max_per_pair = min(max_points_per_pair, remaining_budget)
            
            if effective_max_per_pair <= 0:
                break
            
            # === SMART POINT SELECTION (ALWAYS APPLY QUALITY FILTERING) ===
            if self.config.use_smart_selection and self.smart_selector is not None:
                # Always use intelligent selection for quality filtering
                # Even if there are fewer matches than max_points_per_pair
                R_other, t_other = self.cameras[other_cam]
                
                selected_indices = self.smart_selector.select_best_points_for_triangulation(
                    kpts_new, kpts_other, confidences,
                    R_new, t_new, R_other, t_other,
                    max_points=effective_max_per_pair,  # Use adjusted quota
                    min_angle=self.config.quality.min_triangulation_angle_deg,
                    min_confidence=self.config.quality.min_match_confidence,
                    spatial_radius=self.config.quality.spatial_sampling_radius_px
                )
                
                # Handle empty selection (poor geometry)
                if len(selected_indices) == 0:
                    if self.config.verbose:
                        self._log(f"[Pipeline] Camera pair ({new_cam_idx}, {other_cam}) has no valid points (poor geometry)")
                    continue
                
                kpts_new = kpts_new[selected_indices]
                kpts_other = kpts_other[selected_indices]
                confidences = confidences[selected_indices]
            elif len(kpts_new) > effective_max_per_pair:
                # Smart selection disabled: fall back to uniform sampling (only limit quantity)
                selected_indices = np.linspace(0, len(kpts_new)-1, effective_max_per_pair, dtype=int)
                kpts_new = kpts_new[selected_indices]
                kpts_other = kpts_other[selected_indices]
                confidences = confidences[selected_indices]
            
            # === EXISTING POINT CHECK ===
            points_to_triangulate = []
            
            for i in range(len(kpts_new)):
                pt_new = kpts_new[i]
                pt_other = kpts_other[i]
                conf = confidences[i]
                
                # Fast check using KDTree
                already_exists = False
                
                if new_cam_idx in camera_kdtrees:
                    dist_new, _ = camera_kdtrees[new_cam_idx].query(pt_new, k=1)
                    if dist_new < 1.0:
                        if other_cam in camera_kdtrees:
                            dist_other, _ = camera_kdtrees[other_cam].query(pt_other, k=1)
                            if dist_other < 1.0:
                                already_exists = True
                
                if not already_exists:
                    points_to_triangulate.append((i, pt_new, pt_other, conf))
            
            if not points_to_triangulate:
                continue
            
            # === TRIANGULATION ===
            R_other, t_other = self.cameras[other_cam]
            P_other = self.K @ np.hstack([R_other, t_other])
            
            for i, pt_new, pt_other, conf in points_to_triangulate:
                # Check global point limit
                if len(self.points_3d) >= self.config.point_limits.max_total_points:
                    if self.config.verbose:
                        self._log(f"[Pipeline] Reached max_total_points limit ({self.config.point_limits.max_total_points})")
                    return
                
                # Triangulate new point
                pt_3d = self.triangulator.triangulate_points(
                    pt_new.reshape(1, -1),
                    pt_other.reshape(1, -1),
                    P_new, P_other
                )[0]
                
                # Validate point with confidence
                if self.validate_point(pt_3d, new_cam_idx, other_cam, 
                                      pt_new, pt_other, 
                                      confidence_1=conf, confidence_2=conf):
                    point_id = max(self.points_3d.keys(), default=-1) + 1
                    self.points_3d[point_id] = pt_3d
                    self.observations[point_id] = [
                        (new_cam_idx, pt_new),
                        (other_cam, pt_other)
                    ]
                    new_points_count += 1
        
        self._log(f"[Pipeline] Triangulated {new_points_count} new points (total: {len(self.points_3d):,})")
    
    def validate_point(self, pt_3d: np.ndarray, cam1: int, cam2: int,
                      pt_2d_1: np.ndarray, pt_2d_2: np.ndarray,
                      confidence_1: float = None, confidence_2: float = None) -> bool:
        """
        Validate a triangulated 3D point with comprehensive quality checks
        
        OPTIMIZED with 6 quality metrics:
        1. Triangulation angle (NEW - most important!)
        2. Reprojection error
        3. Match confidence (NEW - LoFTR specific)
        4. Depth validity
        5. Depth ratio (NEW)
        6. All configurable via self.config
        
        Args:
            pt_3d: 3D point
            cam1, cam2: Camera indices
            pt_2d_1, pt_2d_2: Observed 2D points
            confidence_1, confidence_2: Match confidences (optional)
            
        Returns:
            True if point passes all quality checks
        """
        R1, t1 = self.cameras[cam1]
        R2, t2 = self.cameras[cam2]
        
        quality = self.config.quality
        
        # === 1. Depth Check ===
        pt_cam1 = R1 @ pt_3d + t1.ravel()
        pt_cam2 = R2 @ pt_3d + t2.ravel()
        
        depth1 = pt_cam1[2]
        depth2 = pt_cam2[2]
        
        if depth1 < quality.min_depth_m or depth2 < quality.min_depth_m:
            return False
        
        if depth1 > quality.max_depth_m or depth2 > quality.max_depth_m:
            return False
        
        # === 2. Depth Ratio Check (NEW) ===
        depth_ratio = max(depth1, depth2) / min(depth1, depth2)
        if depth_ratio > quality.max_depth_ratio:
            return False
        
        # === 3. Reprojection Error ===
        reproj1 = self.project_point(pt_3d, R1, t1)
        reproj2 = self.project_point(pt_3d, R2, t2)
        
        err1 = np.linalg.norm(reproj1 - pt_2d_1)
        err2 = np.linalg.norm(reproj2 - pt_2d_2)
        
        if err1 >= quality.max_reprojection_error_px or err2 >= quality.max_reprojection_error_px:
            return False
        
        # === 4. Triangulation Angle Check (NEW - CRITICAL!) ===
        if self.config.use_triangulation_angle_check:
            # Compute camera centers in world coordinates
            C1 = -R1.T @ t1.ravel()
            C2 = -R2.T @ t2.ravel()
            
            # Compute rays from cameras to point
            ray1 = pt_3d - C1
            ray2 = pt_3d - C2
            
            # Normalize
            ray1_norm = ray1 / (np.linalg.norm(ray1) + 1e-8)
            ray2_norm = ray2 / (np.linalg.norm(ray2) + 1e-8)
            
            # Compute angle
            cos_angle = np.clip(np.dot(ray1_norm, ray2_norm), -1.0, 1.0)
            angle_rad = np.arccos(cos_angle)
            angle_deg = np.degrees(angle_rad)
            
            if angle_deg < quality.min_triangulation_angle_deg:
                return False
            
            # Store for statistics
            self.metrics['triangulation_angles'].append(angle_deg)
        
        # === 5. Match Confidence Check (NEW) ===
        if self.config.use_match_confidence and confidence_1 is not None and confidence_2 is not None:
            avg_confidence = (confidence_1 + confidence_2) / 2.0
            if avg_confidence < quality.min_match_confidence:
                return False
            
            # Store for statistics
            self.metrics['match_confidences'].append(avg_confidence)
        
        # Store reprojection errors for statistics
        self.metrics['reprojection_errors'].append((err1 + err2) / 2.0)
        
        return True
    
    def cleanup_low_quality_points(self):
        """
        Clean up low quality points from the reconstruction
        
        TRACK LENGTH FILTERING + ERROR REMOVAL:
        - Remove points with track length < min_track_length_cleanup
        - Remove points with high reprojection error
        - Remove orphan observations
        - Update statistics
        """
        cleanup_cfg = self.config.cleanup
        quality_cfg = self.config.quality
        
        if not (cleanup_cfg.enable_short_track_removal or cleanup_cfg.enable_high_error_removal):
            return
        
        points_before = len(self.points_3d)
        
        removed_short_track = 0
        removed_high_error = 0
        points_to_remove = set()
        
        # === 1. SHORT TRACK REMOVAL (Track Length Filtering) ===
        if cleanup_cfg.enable_short_track_removal:
            for pt_id, obs_list in list(self.observations.items()):
                track_length = len(obs_list)
                
                if track_length < quality_cfg.min_track_length_cleanup:
                    points_to_remove.add(pt_id)
                    removed_short_track += 1
                    
                    # Store for statistics
                    self.metrics['track_lengths'].append(track_length)
        
        # === 2. HIGH REPROJECTION ERROR REMOVAL ===
        if cleanup_cfg.enable_high_error_removal:
            for pt_id, pt_3d in list(self.points_3d.items()):
                if pt_id in points_to_remove:
                    continue  # Already marked for removal
                
                if pt_id not in self.observations:
                    points_to_remove.add(pt_id)
                    continue
                
                # Compute reprojection errors for all observations
                errors = []
                for cam_id, pt_2d in self.observations[pt_id]:
                    if cam_id not in self.cameras:
                        continue
                    
                    R, t = self.cameras[cam_id]
                    
                    # Project point
                    pt_cam = R @ pt_3d + t.ravel()
                    if pt_cam[2] <= 0:
                        errors.append(float('inf'))
                        continue
                    
                    pt_proj = self.K @ pt_cam
                    pt_proj_2d = pt_proj[:2] / pt_proj[2]
                    
                    error = np.linalg.norm(pt_proj_2d - pt_2d)
                    errors.append(error)
                
                if not errors:
                    points_to_remove.add(pt_id)
                    continue
                
                # Check average error
                avg_error = np.mean(errors)
                if avg_error > quality_cfg.max_reprojection_error_cleanup_px:
                    points_to_remove.add(pt_id)
                    removed_high_error += 1
        
        # === 3. REMOVE MARKED POINTS ===
        for pt_id in points_to_remove:
            if pt_id in self.points_3d:
                del self.points_3d[pt_id]
            if pt_id in self.observations:
                del self.observations[pt_id]
        
        # === 4. REMOVE ORPHAN OBSERVATIONS ===
        if cleanup_cfg.enable_orphan_observation_removal:
            for pt_id in list(self.observations.keys()):
                if pt_id not in self.points_3d:
                    del self.observations[pt_id]
        
        points_after = len(self.points_3d)
        removed_total = points_before - points_after
        
        # Update statistics
        self.cleanup_stats['total_cleanups'] += 1
        self.cleanup_stats['points_removed_short_track'] += removed_short_track
        self.cleanup_stats['points_removed_high_error'] += removed_high_error
        self.cleanup_stats['points_removed_total'] += removed_total
        
        # Print statistics
        if cleanup_cfg.print_cleanup_stats and removed_total > 0:
            self._log(f"\n[Cleanup #{self.cleanup_stats['total_cleanups']}] Removed {removed_total} points:")
            self._log(f"  - Short track (< {quality_cfg.min_track_length_cleanup} obs): {removed_short_track}")
            self._log(f"  - High error (> {quality_cfg.max_reprojection_error_cleanup_px} px): {removed_high_error}")
            self._log(f"  - Remaining points: {points_after:,}")
            self._log(f"  - Removal rate: {removed_total/points_before*100:.1f}%\n")
    
    def print_quality_statistics(self):
        """Print quality statistics"""
        self._log("\n" + "="*70)
        self._log("Quality Statistics")
        self._log("="*70)
        
        if self.metrics['triangulation_angles']:
            angles = np.array(self.metrics['triangulation_angles'])
            self._log(f"\n📐 Triangulation Angles:")
            self._log(f"  Mean:   {np.mean(angles):.2f}°")
            self._log(f"  Median: {np.median(angles):.2f}°")
            self._log(f"  Min:    {np.min(angles):.2f}°")
            self._log(f"  Max:    {np.max(angles):.2f}°")
            self._log(f"  >5°:    {np.sum(angles > 5)/len(angles)*100:.1f}%")
        
        if self.metrics['match_confidences']:
            confs = np.array(self.metrics['match_confidences'])
            self._log(f"\n🎯 Match Confidences:")
            self._log(f"  Mean:   {np.mean(confs):.3f}")
            self._log(f"  Median: {np.median(confs):.3f}")
            self._log(f"  Min:    {np.min(confs):.3f}")
            self._log(f"  >0.5:   {np.sum(confs > 0.5)/len(confs)*100:.1f}%")
        
        if self.metrics['reprojection_errors']:
            errors = np.array(self.metrics['reprojection_errors'])
            self._log(f"\n📏 Reprojection Errors:")
            self._log(f"  Mean:   {np.mean(errors):.3f} px")
            self._log(f"  Median: {np.median(errors):.3f} px")
            self._log(f"  Max:    {np.max(errors):.3f} px")
            self._log(f"  <1.0px: {np.sum(errors < 1.0)/len(errors)*100:.1f}%")
        
        if self.observations:
            track_lengths = [len(obs) for obs in self.observations.values()]
            self._log(f"\n🔗 Track Lengths:")
            self._log(f"  Mean:   {np.mean(track_lengths):.2f}")
            self._log(f"  Median: {np.median(track_lengths):.1f}")
            self._log(f"  Max:    {np.max(track_lengths)}")
            self._log(f"  ≥3:     {np.sum(np.array(track_lengths) >= 3)/len(track_lengths)*100:.1f}%")
        
        self._log(f"\n🧹 Cleanup Statistics:")
        self._log(f"  Total cleanups:       {self.cleanup_stats['total_cleanups']}")
        self._log(f"  Short track removed:  {self.cleanup_stats['points_removed_short_track']}")
        self._log(f"  High error removed:   {self.cleanup_stats['points_removed_high_error']}")
        self._log(f"  Total removed:        {self.cleanup_stats['points_removed_total']}")
        
        self._log("="*70 + "\n")
    
    def run(self, image_dir: Path, ba_frequency: int = 5, max_cameras: int = None, skip_ba: bool = False, matches_dict: Dict = None):
        """
        Run complete incremental SfM pipeline
        
        Args:
            image_dir: Directory containing images
            ba_frequency: Run BA every N images
            max_cameras: Maximum number of cameras to reconstruct (None = all)
            skip_ba: Skip bundle adjustment (faster but less accurate)
            matches_dict: Optional pre-computed matches dictionary (if provided, skips LoFTR matching)
        """
        self._log("\n" + "="*50)
        self._log("Starting LoFTR-based Structure from Motion")
        self._log("="*50)
        
        # Load images
        image_paths = self.load_images(image_dir)
        
        if len(image_paths) < 2:
            self._log("[Pipeline] Need at least 2 images for reconstruction", to_console=True)
            return
        
        # Match all pairs (or use provided matches)
        if matches_dict is not None:
            self._log("\n[Pipeline] Using pre-computed matches (skipping LoFTR matching)")
            self._log(f"[Pipeline] Loaded {len(matches_dict)} match pairs")
        else:
            matches_dict = self.match_all_pairs(image_paths)
        
        # Find best initial pair
        initial_pair = self.find_best_initial_pair(matches_dict)
        
        # Initialize reconstruction
        if not self.initialize_reconstruction(matches_dict, initial_pair):
            self._log("[Pipeline] Failed to initialize reconstruction", to_console=True)
            return
        
        # Incremental reconstruction: add cameras one by one
        self._log("\n[Pipeline] Starting incremental reconstruction...")
        
        if max_cameras is None:
            max_cameras = len(image_paths)
        
        cameras_added = 0
        consecutive_failures = 0
        max_failures = 10
        
        # Create progress bar
        pbar = tqdm(total=max_cameras - len(self.cameras), 
                   desc="Adding cameras",
                   unit="cam",
                   bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]')
        
        while len(self.cameras) < max_cameras and consecutive_failures < max_failures:
            # Try to add next camera
            new_cam = self.add_next_camera(matches_dict, min_matches=30)
            
            if new_cam is None:
                consecutive_failures += 1
                pbar.set_postfix({'status': f'Failed ({consecutive_failures}/{max_failures})', 
                                 'points': len(self.points_3d)})
                continue
            
            consecutive_failures = 0
            cameras_added += 1
            
            # Update progress bar
            pbar.update(1)
            pbar.set_postfix({'cameras': len(self.cameras), 
                             'points': len(self.points_3d),
                             'status': 'OK'})
            
            # === PERIODIC CLEANUP (NEW - with Track Length Filtering) ===
            cleanup_freq = self.config.cleanup.cleanup_frequency
            if cameras_added % cleanup_freq == 0:
                pbar.set_description("Cleaning up")
                self.cleanup_low_quality_points()
                pbar.set_description("Adding cameras")
                pbar.set_postfix({'cameras': len(self.cameras), 
                                 'points': len(self.points_3d),
                                 'status': 'Cleaned'})
            
            # Run bundle adjustment periodically
            if not skip_ba and cameras_added % ba_frequency == 0:
                self._log(f"[Pipeline] BA triggered at {cameras_added} cameras")
                pbar.set_description("Running BA")
                self._log("[Pipeline] Running bundle adjustment...")
                self.cameras, self.points_3d = self.bundle_adjustment.optimize(
                    self.cameras, self.points_3d, self.observations,
                    fix_cameras=[initial_pair[0]]  # Fix first camera
                )
                msg = f"[Pipeline] BA completed: {len(self.cameras)} cameras, {len(self.points_3d)} points"
                self._log(msg, to_console=True)
                tqdm.write(msg)
                pbar.set_description("Adding cameras")
        
                # Cleanup after BA (more aggressive)
                if cameras_added % (cleanup_freq * 2) == 0:
                    self._log("[Pipeline] Running post-BA cleanup...")
                    self.cleanup_low_quality_points()
        
        self._log("[Pipeline] Closing main progress bar...")
        pbar.close()
        
        # Final bundle adjustment
        if not skip_ba and len(self.cameras) > 2:
            self._log("\n[Pipeline] Starting final bundle adjustment...")
            self.cameras, self.points_3d = self.bundle_adjustment.optimize(
                self.cameras, self.points_3d, self.observations,
                fix_cameras=[initial_pair[0]]
            )
            msg = f"[Pipeline] Final BA completed: {len(self.cameras)} cameras, {len(self.points_3d):,} points"
            self._log(msg, to_console=True)
            print(msg)
        
        # Final cleanup
        if self.config.cleanup.enable_short_track_removal or self.config.cleanup.enable_high_error_removal:
            self._log("\n[Pipeline] Running final cleanup...")
            self.cleanup_low_quality_points()
        
        # Print quality statistics
        if self.config.verbose:
            self.print_quality_statistics()
        
        # Save configuration
        config_path = self.output_dir / 'pipeline_config.json'
        self.config.save_to_json(str(config_path))
        
        # Save results
        self._log("[Pipeline] Saving results...")
        self.save_results()
        
        # Final summary (to console)
        summary = f"\n{'='*50}\nReconstruction completed!\n"
        summary += f"Reconstructed {len(self.cameras)}/{len(image_paths)} cameras and {len(self.points_3d):,} 3D points\n"
        if len(self.metrics['triangulation_angles']) > 0:
            summary += f"Quality: {np.mean(self.metrics['triangulation_angles']):.1f}° avg angle, "
            summary += f"{np.median(self.metrics['reprojection_errors']):.2f}px median error\n"
        summary += "="*50
        self._log(summary, to_console=True)
        print(summary)
    
    def compute_metrics(self):
        """
        Compute reconstruction quality metrics
        """
        self._log("\n[Pipeline] Computing reconstruction metrics...")
        
        # 1. Compute reprojection errors
        errors = []
        for pt_id, obs_list in self.observations.items():
            if pt_id not in self.points_3d:
                continue
            
            pt_3d = self.points_3d[pt_id]
            
            for cam_id, pt_2d in obs_list:
                if cam_id not in self.cameras:
                    continue
                
                R, t = self.cameras[cam_id]
                
                # Project 3D point to 2D
                pt_cam = R @ pt_3d.reshape(3, 1) + t
                pt_proj = self.K @ pt_cam
                pt_proj = pt_proj[:2] / pt_proj[2]
                
                # Compute error
                error = np.linalg.norm(pt_proj.flatten() - pt_2d)
                errors.append(error)
        
        if errors:
            self.metrics['reprojection_errors'] = errors
            median_error = np.median(errors)
            max_error = np.max(errors)
            mean_error = np.mean(errors)
            self._log(f"  Reprojection error - Median: {median_error:.3f} px, Max: {max_error:.3f} px, Mean: {mean_error:.3f} px")
        else:
            self._log("  ⚠️  No reprojection errors computed (no observations)")
        
        # 2. Compute point cloud density
        if len(self.points_3d) > 0:
            points = np.array([pt for pt in self.points_3d.values()])
            
            # Compute bounding box volume
            min_coords = np.min(points, axis=0)
            max_coords = np.max(points, axis=0)
            volume = np.prod(max_coords - min_coords)
            
            if volume > 0:
                density = len(points) / volume
                self.metrics['point_cloud_density'] = density
                self._log(f"  Point cloud density: {density:.4f} points/unit volume")
            else:
                self._log("  ⚠️  Cannot compute density (zero volume)")
        
        # 3. Compute point distribution uniformity (using coefficient of variation)
        if len(self.points_3d) > 10:
            points = np.array([pt for pt in self.points_3d.values()])
            
            # Divide space into grid cells and count points per cell
            n_cells = min(10, int(len(points) ** (1/3)))  # Adaptive grid size
            
            # Create 3D histogram
            hist, edges = np.histogramdd(points, bins=[n_cells, n_cells, n_cells])
            
            # Compute coefficient of variation (lower is more uniform)
            non_empty_cells = hist[hist > 0]
            if len(non_empty_cells) > 1:
                cv = np.std(non_empty_cells) / np.mean(non_empty_cells)
                uniformity = 1.0 / (1.0 + cv)  # Normalize to [0, 1], higher is more uniform
                self.metrics['point_distribution_uniformity'] = uniformity
                self._log(f"  Point distribution uniformity: {uniformity:.4f}")
            else:
                self._log("  ⚠️  Cannot compute uniformity (too few cells)")
        
        # 4. Compute observation density (average observations per point)
        if len(self.observations) > 0:
            obs_counts = [len(obs_list) for obs_list in self.observations.values()]
            avg_obs = np.mean(obs_counts)
            self.metrics['observation_density'] = avg_obs
            self._log(f"  Observation density: {avg_obs:.2f} observations/point")
        else:
            self._log("  ⚠️  No observations to compute density")
        
        return self.metrics
    
    def save_results(self):
        """Save reconstruction results"""
        # Compute metrics before saving
        self.compute_metrics()
        
        # Save to JSON
        json_path = self.output_dir / 'reconstruction.json'
        SfMDataExporter.save_to_json(
            self.cameras, self.points_3d, self.observations,
            self.K, json_path, metrics=self.metrics
        )
        
        # Save point cloud
        ply_path = self.output_dir / 'point_cloud.ply'
        SfMDataExporter.save_to_ply(self.points_3d, ply_path)
        
        self._log(f"[Pipeline] Results saved to {self.output_dir}")