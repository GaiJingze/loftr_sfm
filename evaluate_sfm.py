#!/usr/bin/env python3
"""
Evaluate Structure from Motion reconstruction results
Computes various quality metrics for SfM output
"""

import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Tuple
import argparse


class SfMEvaluator:
    """Evaluates SfM reconstruction quality"""
    
    def __init__(self, reconstruction_path: Path):
        """Load reconstruction data"""
        self.reconstruction_path = Path(reconstruction_path)
        
        # Load reconstruction
        with open(reconstruction_path / 'reconstruction.json', 'r') as f:
            self.data = json.load(f)
        
        # Handle different JSON formats
        if 'intrinsics' in self.data and 'points_3d' in self.data:
            # New format: {cameras: {id: {...}}, points_3d: {id: {...}}, intrinsics: [...]}
            intrinsics = self.data['intrinsics']
            if isinstance(intrinsics, dict):
                self.K = np.array(intrinsics['K'])
            else:
                self.K = np.array(intrinsics)
            
            # Convert cameras dict to list format
            self.cameras = []
            for cam_id, cam_data in self.data['cameras'].items():
                self.cameras.append({
                    'id': int(cam_id),
                    'R': cam_data['R'],
                    't': cam_data['t']
                })
            
            # Convert points dict to list format
            self.points = []
            for pt_id, pt_data in self.data['points_3d'].items():
                # Handle both 'coords' and 'coordinates' keys
                coords = pt_data.get('coordinates', pt_data.get('coords'))
                self.points.append({
                    'id': int(pt_id),
                    'coordinates': coords
                })
            
            # Load observations if available in new format
            self.observations = self.data.get('observations', [])
            if not self.observations:
                print("  Note: Detailed observations not available in this format")
            else:
                print(f"  ✓ Loaded {len(self.observations)} detailed observations")
        else:
            # Old format: {cameras: [...], points: [...], observations: [...], intrinsics: {...}}
            self.K = np.array(self.data['intrinsics']['K'])
            self.cameras = self.data['cameras']
            self.points = self.data['points']
            self.observations = self.data.get('observations', [])
        
        # Load pre-computed metrics if available
        self.precomputed_metrics = self.data.get('metrics', None)
        
        print(f"Loaded reconstruction from: {reconstruction_path}")
        print(f"  Cameras: {len(self.cameras)}")
        print(f"  3D Points: {len(self.points)}")
        print(f"  Observations: {len(self.observations)}")
        if self.precomputed_metrics:
            print(f"  ✓ Pre-computed metrics available")
    
    def compute_reprojection_errors(self) -> Dict:
        """
        Compute reprojection errors for all observations
        
        Returns:
            Dictionary with error statistics
        """
        print("\n" + "="*60)
        print("1. REPROJECTION ERROR ANALYSIS")
        print("="*60)
        
        # Use precomputed metrics if available
        if self.precomputed_metrics and self.precomputed_metrics.get('median_reprojection_error') is not None:
            print("\n✓ Using pre-computed metrics from reconstruction")
            results = {
                'mean': self.precomputed_metrics['mean_reprojection_error'],
                'median': self.precomputed_metrics['median_reprojection_error'],
                'max': self.precomputed_metrics['max_reprojection_error'],
                'std': None,
                'min': None,
                'rmse': None,
                'inliers_1px': None,
                'inliers_2px': None,
                'inliers_5px': None
            }
            
            print(f"\nReprojection Error Statistics:")
            print(f"  Mean Error:         {results['mean']:.3f} pixels")
            print(f"  Median Error:       {results['median']:.3f} pixels")
            print(f"  Max Error:          {results['max']:.3f} pixels")
            
            return results, np.array([])
        
        if not self.observations:
            print("\n⚠️  Skipping: Detailed observations not available in reconstruction data")
            return {}, np.array([])
        
        # Build camera lookup
        camera_dict = {cam['id']: cam for cam in self.cameras}
        point_dict = {pt['id']: np.array(pt['coordinates']) for pt in self.points}
        
        errors = []
        
        for obs in self.observations:
            point_id = obs['point_id']
            camera_id = obs['camera_id']
            observed_pt = np.array(obs['coordinates_2d'])
            
            if point_id not in point_dict or camera_id not in camera_dict:
                continue
            
            # Get 3D point and camera pose
            pt_3d = point_dict[point_id]
            camera = camera_dict[camera_id]
            R = np.array(camera['R'])
            t = np.array(camera['t']).reshape(3, 1)
            
            # Project 3D point to image
            pt_cam = R @ pt_3d.reshape(3, 1) + t
            pt_img = self.K @ pt_cam
            pt_img = (pt_img[:2] / pt_img[2]).ravel()
            
            # Compute reprojection error
            error = np.linalg.norm(pt_img - observed_pt)
            errors.append(error)
        
        errors = np.array(errors)
        
        # Compute statistics
        results = {
            'mean': np.mean(errors),
            'median': np.median(errors),
            'std': np.std(errors),
            'min': np.min(errors),
            'max': np.max(errors),
            'rmse': np.sqrt(np.mean(errors**2)),
            'inliers_1px': np.sum(errors < 1.0) / len(errors) * 100,
            'inliers_2px': np.sum(errors < 2.0) / len(errors) * 100,
            'inliers_5px': np.sum(errors < 5.0) / len(errors) * 100,
        }
        
        print(f"\nReprojection Error Statistics:")
        print(f"  Mean Error:         {results['mean']:.3f} pixels")
        print(f"  Median Error:       {results['median']:.3f} pixels")
        print(f"  RMSE:               {results['rmse']:.3f} pixels")
        print(f"  Std Dev:            {results['std']:.3f} pixels")
        print(f"  Min/Max:            {results['min']:.3f} / {results['max']:.3f} pixels")
        print(f"\nInlier Ratios:")
        print(f"  < 1 pixel:          {results['inliers_1px']:.2f}%")
        print(f"  < 2 pixels:         {results['inliers_2px']:.2f}%")
        print(f"  < 5 pixels:         {results['inliers_5px']:.2f}%")
        
        return results, errors
    
    def analyze_point_cloud(self) -> Dict:
        """
        Analyze 3D point cloud properties
        
        Returns:
            Dictionary with point cloud statistics
        """
        print("\n" + "="*60)
        print("2. POINT CLOUD ANALYSIS")
        print("="*60)
        
        # Extract 3D points
        points_3d = np.array([pt['coordinates'] for pt in self.points])
        
        # Compute bounding box
        bbox_min = points_3d.min(axis=0)
        bbox_max = points_3d.max(axis=0)
        bbox_size = bbox_max - bbox_min
        
        # Compute centroid
        centroid = points_3d.mean(axis=0)
        
        # Compute distances from centroid
        distances = np.linalg.norm(points_3d - centroid, axis=1)
        
        # Compute nearest neighbor distances
        from scipy.spatial import cKDTree
        tree = cKDTree(points_3d)
        nn_distances, _ = tree.query(points_3d, k=2)
        nn_distances = nn_distances[:, 1]  # Exclude self
        
        # Compute density and uniformity from precomputed metrics or calculate
        if self.precomputed_metrics:
            density = self.precomputed_metrics.get('point_cloud_density')
            uniformity = self.precomputed_metrics.get('point_distribution_uniformity')
        else:
            # Calculate density
            volume = np.prod(bbox_size)
            density = len(points_3d) / volume if volume > 0 else None
            
            # Calculate uniformity
            if len(points_3d) > 10:
                n_cells = min(10, int(len(points_3d) ** (1/3)))
                hist, _ = np.histogramdd(points_3d, bins=[n_cells, n_cells, n_cells])
                non_empty_cells = hist[hist > 0]
                if len(non_empty_cells) > 1:
                    cv = np.std(non_empty_cells) / np.mean(non_empty_cells)
                    uniformity = 1.0 / (1.0 + cv)
                else:
                    uniformity = None
            else:
                uniformity = None
        
        results = {
            'num_points': len(points_3d),
            'bbox_min': bbox_min.tolist(),
            'bbox_max': bbox_max.tolist(),
            'bbox_size': bbox_size.tolist(),
            'centroid': centroid.tolist(),
            'mean_distance_from_centroid': np.mean(distances),
            'std_distance_from_centroid': np.std(distances),
            'mean_nn_distance': np.mean(nn_distances),
            'median_nn_distance': np.median(nn_distances),
            'point_cloud_density': density,
            'point_distribution_uniformity': uniformity
        }
        
        print(f"\nPoint Cloud Statistics:")
        print(f"  Total Points:       {results['num_points']:,}")
        print(f"  Bounding Box:")
        print(f"    Min: [{bbox_min[0]:.2f}, {bbox_min[1]:.2f}, {bbox_min[2]:.2f}]")
        print(f"    Max: [{bbox_max[0]:.2f}, {bbox_max[1]:.2f}, {bbox_max[2]:.2f}]")
        print(f"    Size: [{bbox_size[0]:.2f}, {bbox_size[1]:.2f}, {bbox_size[2]:.2f}]")
        print(f"  Centroid:           [{centroid[0]:.2f}, {centroid[1]:.2f}, {centroid[2]:.2f}]")
        print(f"  Mean Distance from Centroid: {results['mean_distance_from_centroid']:.2f}")
        print(f"  Mean Nearest Neighbor Distance: {results['mean_nn_distance']:.4f}")
        if density is not None:
            print(f"  Point Cloud Density: {density:.4f} points/unit volume")
        if uniformity is not None:
            print(f"  Point Distribution Uniformity: {uniformity:.4f}")
        
        return results
    
    def analyze_track_lengths(self) -> Dict:
        """
        Analyze observation track lengths
        (how many cameras see each 3D point)
        
        Returns:
            Dictionary with track length statistics
        """
        print("\n" + "="*60)
        print("3. TRACK LENGTH ANALYSIS (Observation Density)")
        print("="*60)
        
        # Use precomputed observation density if available
        if self.precomputed_metrics and self.precomputed_metrics.get('observation_density') is not None:
            print("\n✓ Using pre-computed observation density from reconstruction")
            obs_density = self.precomputed_metrics['observation_density']
            total_obs = self.precomputed_metrics.get('total_observations', 0)
            results = {
                'mean_track_length': obs_density,
                'total_observations': total_obs
            }
            print(f"\nObservation Density:")
            print(f"  Mean observations per point: {obs_density:.2f} views/point")
            print(f"  Total observations: {total_obs:,}")
            return results, np.array([])
        
        if not self.observations:
            print("\n⚠️  Skipping: Detailed observations not available")
            # Use observation count from points_3d if available
            track_counts = []
            for pt_data in self.data.get('points_3d', {}).values():
                if 'observations' in pt_data and isinstance(pt_data['observations'], (int, float)):
                    track_counts.append(int(pt_data['observations']))
            
            if track_counts:
                track_lengths = np.array(track_counts)
                results = {
                    'mean_track_length': float(np.mean(track_lengths)),
                    'median_track_length': float(np.median(track_lengths)),
                    'min_track_length': int(np.min(track_lengths)),
                    'max_track_length': int(np.max(track_lengths)),
                    'std_track_length': float(np.std(track_lengths)),
                }
                print(f"\nTrack Length Statistics (from point metadata):")
                print(f"  Mean:               {results['mean_track_length']:.2f} views/point")
                print(f"  Median:             {results['median_track_length']:.1f} views/point")
                print(f"  Min/Max:            {results['min_track_length']:.0f} / {results['max_track_length']:.0f} views/point")
                return results, track_lengths
            else:
                return {}, np.array([])
        
        # Count observations per point
        point_observations = {}
        for obs in self.observations:
            point_id = obs['point_id']
            if point_id not in point_observations:
                point_observations[point_id] = 0
            point_observations[point_id] += 1
        
        track_lengths = np.array(list(point_observations.values()))
        
        results = {
            'mean_track_length': float(np.mean(track_lengths)),
            'median_track_length': float(np.median(track_lengths)),
            'min_track_length': int(np.min(track_lengths)),
            'max_track_length': int(np.max(track_lengths)),
            'std_track_length': float(np.std(track_lengths)),
        }
        
        print(f"\nTrack Length Statistics:")
        print(f"  Mean:               {results['mean_track_length']:.2f} views/point")
        print(f"  Median:             {results['median_track_length']:.1f} views/point")
        print(f"  Min/Max:            {results['min_track_length']:.0f} / {results['max_track_length']:.0f} views/point")
        print(f"  Std Dev:            {results['std_track_length']:.2f}")
        
        # Distribution
        print(f"\nTrack Length Distribution:")
        for length in [2, 3, 4, 5, 10]:
            count = np.sum(track_lengths >= length)
            pct = count / len(track_lengths) * 100
            print(f"  >= {length:2d} views:         {count:6d} points ({pct:5.1f}%)")
        
        return results, track_lengths
    
    def analyze_camera_poses(self) -> Dict:
        """
        Analyze camera pose distribution
        
        Returns:
            Dictionary with camera pose statistics
        """
        print("\n" + "="*60)
        print("4. CAMERA POSE ANALYSIS")
        print("="*60)
        
        # Extract camera positions
        camera_positions = []
        for camera in self.cameras:
            R = np.array(camera['R'])
            t = np.array(camera['t']).reshape(3, 1)
            # Camera center: C = -R^T @ t
            C = -R.T @ t
            camera_positions.append(C.ravel())
        
        camera_positions = np.array(camera_positions)
        
        # Compute statistics
        centroid = camera_positions.mean(axis=0)
        distances = np.linalg.norm(camera_positions - centroid, axis=1)
        
        # Compute pairwise distances
        from scipy.spatial.distance import pdist
        pairwise_distances = pdist(camera_positions)
        
        results = {
            'num_cameras': len(camera_positions),
            'camera_centroid': centroid.tolist(),
            'mean_distance_from_centroid': np.mean(distances),
            'mean_pairwise_distance': np.mean(pairwise_distances),
            'median_pairwise_distance': np.median(pairwise_distances),
            'min_pairwise_distance': np.min(pairwise_distances),
            'max_pairwise_distance': np.max(pairwise_distances),
        }
        
        print(f"\nCamera Pose Statistics:")
        print(f"  Total Cameras:      {results['num_cameras']}")
        print(f"  Camera Centroid:    [{centroid[0]:.2f}, {centroid[1]:.2f}, {centroid[2]:.2f}]")
        print(f"  Mean Distance from Centroid: {results['mean_distance_from_centroid']:.2f}")
        print(f"\nPairwise Camera Distances:")
        print(f"  Mean:               {results['mean_pairwise_distance']:.2f}")
        print(f"  Median:             {results['median_pairwise_distance']:.2f}")
        print(f"  Min/Max:            {results['min_pairwise_distance']:.2f} / {results['max_pairwise_distance']:.2f}")
        
        return results
    
    def analyze_reconstruction_completeness(self) -> Dict:
        """
        Analyze reconstruction completeness
        
        Returns:
            Dictionary with completeness metrics
        """
        print("\n" + "="*60)
        print("5. RECONSTRUCTION COMPLETENESS")
        print("="*60)
        
        if not self.observations:
            print("\n⚠️  Limited analysis: Detailed observations not available")
            results = {
                'total_observations': 0,
                'mean_observations_per_camera': 0,
                'median_observations_per_camera': 0,
                'min_observations_per_camera': 0,
                'max_observations_per_camera': 0,
                'observations_per_point': 0,
            }
            print(f"\nCompleteness Metrics:")
            print(f"  Total Cameras: {len(self.cameras)}")
            print(f"  Total Points: {len(self.points)}")
            print(f"  Note: Detailed observation statistics not available")
            return results
        
        # Points per camera
        camera_observations = {}
        for obs in self.observations:
            camera_id = obs['camera_id']
            if camera_id not in camera_observations:
                camera_observations[camera_id] = 0
            camera_observations[camera_id] += 1
        
        obs_per_camera = np.array(list(camera_observations.values()))
        
        results = {
            'total_observations': len(self.observations),
            'mean_observations_per_camera': float(np.mean(obs_per_camera)),
            'median_observations_per_camera': float(np.median(obs_per_camera)),
            'min_observations_per_camera': int(np.min(obs_per_camera)),
            'max_observations_per_camera': int(np.max(obs_per_camera)),
            'observations_per_point': float(len(self.observations) / len(self.points)),
        }
        
        print(f"\nCompleteness Metrics:")
        print(f"  Total Observations: {results['total_observations']:,}")
        print(f"  Observations per Camera:")
        print(f"    Mean:             {results['mean_observations_per_camera']:.1f}")
        print(f"    Median:           {results['median_observations_per_camera']:.1f}")
        print(f"    Min/Max:          {results['min_observations_per_camera']:.0f} / {results['max_observations_per_camera']:.0f}")
        print(f"  Observations per Point: {results['observations_per_point']:.2f}")
        
        return results
    
    def generate_summary_report(self, output_path: Path = None):
        """Generate complete evaluation report"""
        print("\n" + "="*60)
        print("EVALUATING SFM RECONSTRUCTION")
        print("="*60)
        
        # Run all evaluations
        reproj_results, reproj_errors = self.compute_reprojection_errors()
        pointcloud_results = self.analyze_point_cloud()
        track_results, track_lengths = self.analyze_track_lengths()
        camera_results = self.analyze_camera_poses()
        completeness_results = self.analyze_reconstruction_completeness()
        
        # Overall quality assessment
        print("\n" + "="*60)
        print("OVERALL QUALITY ASSESSMENT")
        print("="*60)
        
        score = 0
        max_score = 5 if self.observations else 3  # Adjust max score if no observations
        
        # 1. Reprojection error
        if not self.observations:
            print("⚠️  Reprojection Error: Not available (no detailed observations)")
        elif reproj_results.get('mean', float('inf')) < 1.0:
            score += 1
            print("✓ Reprojection Error: EXCELLENT (mean < 1.0 px)")
        elif reproj_results['mean'] < 2.0:
            score += 0.7
            print("✓ Reprojection Error: GOOD (mean < 2.0 px)")
        elif reproj_results['mean'] < 5.0:
            score += 0.4
            print("⚠ Reprojection Error: ACCEPTABLE (mean < 5.0 px)")
        else:
            print("✗ Reprojection Error: POOR (mean >= 5.0 px)")
        
        # 2. Number of points
        if pointcloud_results['num_points'] > 1000:
            score += 1
            print("✓ Point Cloud Density: EXCELLENT (>1000 points)")
        elif pointcloud_results['num_points'] > 500:
            score += 0.7
            print("✓ Point Cloud Density: GOOD (>500 points)")
        elif pointcloud_results['num_points'] > 100:
            score += 0.4
            print("⚠ Point Cloud Density: ACCEPTABLE (>100 points)")
        else:
            print("✗ Point Cloud Density: SPARSE (<100 points)")
        
        # 3. Track length
        if not track_results:
            print("⚠️  Track Length: Limited data available")
        elif track_results.get('mean_track_length', 0) > 5.0:
            score += 1
            print("✓ Track Length: EXCELLENT (mean > 5.0 views)")
        elif track_results['mean_track_length'] > 3.0:
            score += 0.7
            print("✓ Track Length: GOOD (mean > 3.0 views)")
        elif track_results['mean_track_length'] >= 2.0:
            score += 0.4
            print("⚠ Track Length: ACCEPTABLE (mean >= 2.0 views)")
        else:
            print("✗ Track Length: POOR (mean < 2.0 views)")
        
        # 4. Camera coverage
        if camera_results['num_cameras'] >= 10:
            score += 1
            print("✓ Camera Coverage: EXCELLENT (>=10 cameras)")
        elif camera_results['num_cameras'] >= 5:
            score += 0.7
            print("✓ Camera Coverage: GOOD (>=5 cameras)")
        elif camera_results['num_cameras'] >= 2:
            score += 0.4
            print("⚠ Camera Coverage: ACCEPTABLE (>=2 cameras)")
        else:
            print("✗ Camera Coverage: INSUFFICIENT (<2 cameras)")
        
        # 5. Observations per camera
        if not self.observations:
            print("⚠️  Observations per Camera: Not available")
        elif completeness_results.get('mean_observations_per_camera', 0) > 500:
            score += 1
            print("✓ Observations per Camera: EXCELLENT (>500)")
        elif completeness_results['mean_observations_per_camera'] > 200:
            score += 0.7
            print("✓ Observations per Camera: GOOD (>200)")
        elif completeness_results['mean_observations_per_camera'] > 50:
            score += 0.4
            print("⚠ Observations per Camera: ACCEPTABLE (>50)")
        else:
            print("✗ Observations per Camera: LOW (<50)")
        
        overall_score = (score / max_score) * 100
        
        print(f"\n{'='*60}")
        print(f"OVERALL QUALITY SCORE: {overall_score:.1f}/100")
        print(f"{'='*60}")
        
        if overall_score >= 85:
            print("Rating: EXCELLENT - High-quality reconstruction")
        elif overall_score >= 70:
            print("Rating: GOOD - Reliable reconstruction")
        elif overall_score >= 50:
            print("Rating: ACCEPTABLE - Usable with limitations")
        else:
            print("Rating: POOR - Consider improving reconstruction")
        
        # Save report
        if output_path:
            report = {
                'reprojection_error': reproj_results,
                'point_cloud': pointcloud_results,
                'track_lengths': track_results,
                'camera_poses': camera_results,
                'completeness': completeness_results,
                'overall_score': overall_score,
            }
            
            with open(output_path / 'evaluation_report.json', 'w') as f:
                json.dump(report, f, indent=2)
            
            print(f"\n✓ Evaluation report saved to: {output_path / 'evaluation_report.json'}")


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate Structure from Motion reconstruction'
    )
    parser.add_argument('reconstruction_dir', type=str,
                       help='Directory containing reconstruction.json')
    
    args = parser.parse_args()
    
    reconstruction_dir = Path(args.reconstruction_dir)
    
    if not (reconstruction_dir / 'reconstruction.json').exists():
        print(f"Error: reconstruction.json not found in {reconstruction_dir}")
        return
    
    # Run evaluation
    evaluator = SfMEvaluator(reconstruction_dir)
    evaluator.generate_summary_report(output_path=reconstruction_dir)


if __name__ == '__main__':
    main()

