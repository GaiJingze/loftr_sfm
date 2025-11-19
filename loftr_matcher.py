"""
LoFTR (Local Feature Transformer) matcher wrapper for SfM pipeline
Provides dense feature matching without explicit keypoint detection
"""

import torch
import cv2
import numpy as np
from pathlib import Path
import kornia as K
import kornia.feature as KF
import matplotlib.pyplot as plt
from typing import Dict, Tuple, List, Optional


class LoFTRMatcher:
    """
    Wrapper for LoFTR dense feature matching
    Uses pretrained outdoor/indoor models for robust matching
    """
    
    def __init__(self, model_type='outdoor', device=None, match_threshold=0.2):
        """
        Initialize LoFTR matcher
        
        Args:
            model_type: 'outdoor' or 'indoor' pretrained model
            device: torch device (cuda/cpu)
            match_threshold: confidence threshold for matches
        """
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.match_threshold = match_threshold
        
        # Load pretrained LoFTR model
        if model_type == 'outdoor':
            self.matcher = KF.LoFTR(pretrained='outdoor').to(self.device).eval()
        else:
            self.matcher = KF.LoFTR(pretrained='indoor').to(self.device).eval()
            
        print(f"[LoFTR] Initialized with {model_type} model on {self.device}")
        
    def load_image(self, img_path: Path, resize: int = 640) -> torch.Tensor:
        """
        Load and preprocess image for LoFTR
        
        Args:
            img_path: Path to image
            resize: Resize longest edge to this size
            
        Returns:
            Preprocessed image tensor
        """
        # Read image
        if isinstance(img_path, (str, Path)):
            img = cv2.imread(str(img_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img = img_path
            if len(img.shape) == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            elif img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
        
        # Store original size
        self.original_size = img.shape[:2]
        
        # Resize if needed
        h, w = img.shape[:2]
        if max(h, w) > resize:
            scale = resize / max(h, w)
            new_w = int(w * scale)
            new_h = int(h * scale)
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            self.scale_factor = scale
        else:
            self.scale_factor = 1.0
            
        # Convert to tensor and normalize
        # K.image_to_tensor adds batch dimension, we need [C, H, W]
        img_tensor = K.image_to_tensor(img, keepdim=False).float() / 255.0
        img_tensor = K.color.rgb_to_grayscale(img_tensor)
        
        # Ensure correct shape: should be [1, H, W] without batch dimension
        # Remove any extra dimensions and keep only [C, H, W]
        if img_tensor.dim() == 4:  # [B, C, H, W]
            img_tensor = img_tensor.squeeze(0)  # Remove batch -> [C, H, W]
        if img_tensor.dim() == 3 and img_tensor.shape[0] == 1:  # [1, H, W] - correct
            pass
        elif img_tensor.dim() == 2:  # [H, W]
            img_tensor = img_tensor.unsqueeze(0)  # Add channel -> [1, H, W]
        
        return img_tensor.to(self.device)
    
    def match_pair(self, img1_path: Path, img2_path: Path, 
                   resize: int = 640) -> Dict[str, np.ndarray]:
        """
        Match features between two images using LoFTR
        
        Args:
            img1_path: Path to first image
            img2_path: Path to second image
            resize: Resize longest edge to this size
            
        Returns:
            Dictionary containing:
                - keypoints0: Keypoints in first image
                - keypoints1: Keypoints in second image
                - confidence: Match confidence scores
                - matches: Match indices
        """
        # Load images
        img1 = self.load_image(img1_path, resize)
        img1_shape = img1.shape[-2:]
        scale1 = self.scale_factor
        
        img2 = self.load_image(img2_path, resize)
        img2_shape = img2.shape[-2:]
        scale2 = self.scale_factor
        
        # Prepare input
        input_dict = {
            'image0': img1.unsqueeze(0),  # Add batch dimension
            'image1': img2.unsqueeze(0)
        }
        
        # Run LoFTR matching
        with torch.no_grad():
            correspondences = self.matcher(input_dict)
        
        # Extract matches
        mkpts0 = correspondences['keypoints0'].cpu().numpy()
        mkpts1 = correspondences['keypoints1'].cpu().numpy()
        confidence = correspondences['confidence'].cpu().numpy()
        
        # Filter by confidence threshold
        mask = confidence > self.match_threshold
        mkpts0 = mkpts0[mask]
        mkpts1 = mkpts1[mask]
        confidence = confidence[mask]
        
        # Scale keypoints back to original image size
        mkpts0 = mkpts0 / scale1
        mkpts1 = mkpts1 / scale2
        
        # Create match indices
        matches = np.column_stack([np.arange(len(mkpts0)), np.arange(len(mkpts1))])
        
        print(f"[LoFTR] Found {len(mkpts0)} matches (threshold={self.match_threshold})")
        
        return {
            'keypoints0': mkpts0.astype(np.float32),
            'keypoints1': mkpts1.astype(np.float32),
            'confidence': confidence.astype(np.float32),
            'matches': matches.astype(np.int32)
        }
    
    def match_multiple(self, image_paths: List[Path], 
                      resize: int = 640) -> Dict[Tuple[int, int], Dict]:
        """
        Match features between all pairs of images
        
        Args:
            image_paths: List of image paths
            resize: Resize longest edge to this size
            
        Returns:
            Dictionary mapping image pairs to match results
        """
        n_images = len(image_paths)
        all_matches = {}
        
        # Match all pairs
        for i in range(n_images):
            for j in range(i + 1, n_images):
                print(f"\n[LoFTR] Matching pair {i}-{j} ({image_paths[i].name} - {image_paths[j].name})")
                
                matches = self.match_pair(image_paths[i], image_paths[j], resize)
                
                # Store matches for both directions
                all_matches[(i, j)] = matches
                
                # Also store reverse direction for convenience
                all_matches[(j, i)] = {
                    'keypoints0': matches['keypoints1'],
                    'keypoints1': matches['keypoints0'],
                    'confidence': matches['confidence'],
                    'matches': matches['matches'][:, [1, 0]]  # Swap indices
                }
        
        return all_matches
    
    def save_matches(self, matches_dict: Dict[Tuple[int, int], Dict], 
                     output_dir: Path):
        """
        Save matches to disk for later use
        
        Args:
            matches_dict: Dictionary of all matches
            output_dir: Directory to save matches
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        
        for (i, j), matches in matches_dict.items():
            if i < j:  # Only save one direction
                filename = output_dir / f"matches_{i:03d}_{j:03d}.npz"
                np.savez(filename, **matches)
                print(f"[LoFTR] Saved matches to {filename}")