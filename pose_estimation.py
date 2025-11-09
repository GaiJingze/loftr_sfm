"""
Camera pose estimation module for SfM pipeline
Estimates relative and absolute camera poses from feature matches
"""

import numpy as np
import cv2
from typing import Tuple, Dict, List, Optional
from pathlib import Path


class PoseEstimator:
    """
    Estimates camera poses from feature correspondences
    """
    
    def __init__(self, K: np.ndarray):
        """
        Initialize pose estimator
        
        Args:
            K: Camera intrinsic matrix (3x3)
        """
        self.K = K
        self.K_inv = np.linalg.inv(K)
        
    def estimate_essential_matrix(self, pts1: np.ndarray, pts2: np.ndarray,
                                 confidence: Optional[np.ndarray] = None,
                                 ransac_threshold: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
        """
        Estimate essential matrix from point correspondences
        
        Args:
            pts1: Points in first image (Nx2)
            pts2: Points in second image (Nx2)
            confidence: Optional confidence scores for weighted estimation
            ransac_threshold: RANSAC threshold in pixels
            
        Returns:
            E: Essential matrix (3x3)
            mask: Inlier mask
        """
        # Use OpenCV's five-point algorithm with RANSAC
        E, mask = cv2.findEssentialMat(
            pts1, pts2, self.K,
            method=cv2.RANSAC,
            prob=0.999,
            threshold=ransac_threshold
        )
        
        if mask is not None:
            mask = mask.ravel().astype(bool)
        else:
            mask = np.ones(len(pts1), dtype=bool)
        
        # Refine with inliers only
        if np.sum(mask) > 8:
            E, _ = cv2.findEssentialMat(
                pts1[mask], pts2[mask], self.K,
                method=cv2.LMEDS
            )
        
        return E, mask
    
    def decompose_essential_matrix(self, E: np.ndarray, pts1: np.ndarray, 
                                  pts2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Decompose essential matrix to get R and t
        
        Args:
            E: Essential matrix (3x3)
            pts1: Points in first image (Nx2)
            pts2: Points in second image (Nx2)
            
        Returns:
            R: Rotation matrix (3x3)
            t: Translation vector (3x1)
        """
        # Recover pose from essential matrix
        _, R, t, mask_pose = cv2.recoverPose(E, pts1, pts2, self.K)
        
        # Ensure proper shape
        t = t.reshape(3, 1)
        
        return R, t
    
    def estimate_relative_pose(self, pts1: np.ndarray, pts2: np.ndarray,
                              confidence: Optional[np.ndarray] = None,
                              ransac_threshold: float = 1.0) -> Dict:
        """
        Estimate relative pose between two cameras
        
        Args:
            pts1: Points in first image (Nx2)
            pts2: Points in second image (Nx2)
            confidence: Optional confidence scores
            ransac_threshold: RANSAC threshold
            
        Returns:
            Dictionary containing:
                - R: Rotation matrix (3x3)
                - t: Translation vector (3x1)
                - E: Essential matrix (3x3)
                - inliers: Boolean mask of inliers
                - num_inliers: Number of inliers
        """
        # Estimate essential matrix
        E, mask = self.estimate_essential_matrix(pts1, pts2, confidence, ransac_threshold)
        
        # Get inlier points
        pts1_inliers = pts1[mask]
        pts2_inliers = pts2[mask]
        
        # Decompose to get R and t
        R, t = self.decompose_essential_matrix(E, pts1_inliers, pts2_inliers)
        
        return {
            'R': R,
            't': t,
            'E': E,
            'inliers': mask,
            'num_inliers': np.sum(mask),
            'inlier_ratio': np.sum(mask) / len(mask)
        }
    
    def triangulate_points(self, pts1: np.ndarray, pts2: np.ndarray,
                          P1: np.ndarray, P2: np.ndarray) -> np.ndarray:
        """
        Triangulate 3D points from two views
        
        Args:
            pts1: Points in first image (Nx2)
            pts2: Points in second image (Nx2)
            P1: Projection matrix for first camera (3x4)
            P2: Projection matrix for second camera (3x4)
            
        Returns:
            points_3d: Triangulated 3D points (Nx3)
        """
        # Triangulate points
        points_4d = cv2.triangulatePoints(P1, P2, pts1.T, pts2.T)
        
        # Convert from homogeneous to 3D
        points_3d = points_4d[:3] / points_4d[3]
        
        return points_3d.T