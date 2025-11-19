"""
Quality Configuration for SfM Pipeline
Manages all quality thresholds and control parameters
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class QualityThresholds:
    """Quality thresholds for 3D point validation"""
    
    # === Core Quality Metrics ===
    
    # 1. Triangulation Angle (Most Important!)
    min_triangulation_angle_deg: float = 2.0
    """Minimum triangulation angle in degrees (recommended: 2.0-5.0)"""
    
    # 2. Reprojection Error
    max_reprojection_error_px: float = 1.0
    """Maximum reprojection error in pixels for accepting points"""
    
    max_reprojection_error_cleanup_px: float = 2.0
    """Maximum reprojection error for cleanup (more lenient)"""
    
    # 3. Match Confidence (LoFTR specific)
    min_match_confidence: float = 0.3
    """Minimum LoFTR matching confidence [0-1]"""
    
    min_match_confidence_high: float = 0.5
    """High quality match confidence threshold"""
    
    # 4. Track Length (Observation Count)
    min_track_length: int = 2
    """Minimum number of observations for a point (initial)"""
    
    min_track_length_cleanup: int = 3
    """Minimum track length to keep during cleanup"""
    
    # 5. Depth Validity
    min_depth_m: float = 0.1
    """Minimum valid depth in meters"""
    
    max_depth_m: float = 100.0
    """Maximum valid depth in meters"""
    
    max_depth_ratio: float = 10.0
    """Maximum ratio between depths in two views"""
    
    # 6. Spatial Distribution
    spatial_sampling_radius_px: float = 10.0
    """Minimum distance between selected points in pixels"""


@dataclass
class PointCountLimits:
    """Point count control parameters"""
    
    # === Global Limits ===
    max_total_points: int = 500000
    """Absolute maximum number of 3D points (hard limit)"""
    
    target_points: int = 200000
    """Target number of points to aim for"""
    
    warning_threshold: float = 0.8
    """Warn when reaching this fraction of max_total_points"""
    
    # === Per-Pair Limits (Dynamic) ===
    max_points_per_pair_early: int = 100
    """Max points per camera pair in early stage (< early_stage_cameras)"""
    
    max_points_per_pair_mid: int = 50
    """Max points per camera pair in mid stage"""
    
    max_points_per_pair_late: int = 20
    """Max points per camera pair in late stage (> late_stage_cameras)"""
    
    # === Stage Thresholds ===
    early_stage_cameras: int = 20
    """Number of cameras defining early stage"""
    
    late_stage_cameras: int = 60
    """Number of cameras defining late stage"""
    
    # === Point Count Thresholds for Stages ===
    early_stage_point_limit: int = 50000
    """Point count threshold for early stage"""
    
    mid_stage_point_limit: int = 200000
    """Point count threshold for mid stage"""


@dataclass
class CleanupConfig:
    """Configuration for periodic point cloud cleanup"""
    
    # === Cleanup Frequency ===
    cleanup_frequency: int = 10
    """Run cleanup every N cameras"""
    
    medium_cleanup_frequency: int = 20
    """Run medium cleanup every N cameras"""
    
    # === Cleanup Aggressiveness ===
    enable_short_track_removal: bool = True
    """Remove points with track length below threshold"""
    
    enable_high_error_removal: bool = True
    """Remove points with high reprojection error"""
    
    enable_orphan_observation_removal: bool = True
    """Remove observations pointing to deleted points"""
    
    # === Statistics ===
    print_cleanup_stats: bool = True
    """Print detailed cleanup statistics"""


@dataclass
class PipelineConfig:
    """Complete pipeline configuration"""
    
    quality: QualityThresholds
    point_limits: PointCountLimits
    cleanup: CleanupConfig
    
    # === General Settings ===
    use_smart_selection: bool = True
    """Use intelligent point selection instead of uniform sampling"""
    
    use_match_confidence: bool = True
    """Use LoFTR match confidence for filtering"""
    
    use_triangulation_angle_check: bool = True
    """Check triangulation angle (highly recommended!)"""
    
    verbose: bool = True
    """Print detailed progress information"""
    
    @classmethod
    def default(cls) -> 'PipelineConfig':
        """Create default configuration with recommended settings"""
        return cls(
            quality=QualityThresholds(),
            point_limits=PointCountLimits(),
            cleanup=CleanupConfig(),
            use_smart_selection=True,
            use_match_confidence=True,
            use_triangulation_angle_check=True,
            verbose=True
        )
    
    @classmethod
    def conservative(cls) -> 'PipelineConfig':
        """Create conservative configuration (fewer but higher quality points)"""
        quality = QualityThresholds(
            min_triangulation_angle_deg=3.0,  # Stricter
            max_reprojection_error_px=0.8,    # Stricter
            min_match_confidence=0.4,          # Stricter
            min_track_length_cleanup=4,        # Stricter
        )
        
        point_limits = PointCountLimits(
            max_total_points=300000,           # Lower limit
            target_points=150000,
            max_points_per_pair_early=80,
            max_points_per_pair_mid=40,
            max_points_per_pair_late=15,
        )
        
        cleanup = CleanupConfig(
            cleanup_frequency=8,  # More frequent
        )
        
        return cls(
            quality=quality,
            point_limits=point_limits,
            cleanup=cleanup,
            use_smart_selection=True,
            use_match_confidence=True,
            use_triangulation_angle_check=True,
            verbose=True
        )
    
    @classmethod
    def aggressive(cls) -> 'PipelineConfig':
        """Create aggressive configuration (more points, faster but less strict)"""
        quality = QualityThresholds(
            min_triangulation_angle_deg=1.5,   # More lenient
            max_reprojection_error_px=1.5,     # More lenient
            min_match_confidence=0.2,          # More lenient
            min_track_length_cleanup=2,        # More lenient
        )
        
        point_limits = PointCountLimits(
            max_total_points=800000,           # Higher limit
            target_points=400000,
            max_points_per_pair_early=150,
            max_points_per_pair_mid=80,
            max_points_per_pair_late=30,
        )
        
        cleanup = CleanupConfig(
            cleanup_frequency=15,  # Less frequent
        )
        
        return cls(
            quality=quality,
            point_limits=point_limits,
            cleanup=cleanup,
            use_smart_selection=True,
            use_match_confidence=True,
            use_triangulation_angle_check=True,
            verbose=True
        )
    
    def save_to_json(self, filepath: str):
        """Save configuration to JSON file"""
        import json
        from dataclasses import asdict
        
        config_dict = {
            'quality': asdict(self.quality),
            'point_limits': asdict(self.point_limits),
            'cleanup': asdict(self.cleanup),
            'use_smart_selection': self.use_smart_selection,
            'use_match_confidence': self.use_match_confidence,
            'use_triangulation_angle_check': self.use_triangulation_angle_check,
            'verbose': self.verbose
        }
        
        with open(filepath, 'w') as f:
            json.dump(config_dict, f, indent=2)
        
        print(f"[Config] Saved configuration to {filepath}")
    
    @classmethod
    def load_from_json(cls, filepath: str) -> 'PipelineConfig':
        """Load configuration from JSON file"""
        import json
        
        with open(filepath, 'r') as f:
            config_dict = json.load(f)
        
        quality = QualityThresholds(**config_dict['quality'])
        point_limits = PointCountLimits(**config_dict['point_limits'])
        cleanup = CleanupConfig(**config_dict['cleanup'])
        
        return cls(
            quality=quality,
            point_limits=point_limits,
            cleanup=cleanup,
            use_smart_selection=config_dict.get('use_smart_selection', True),
            use_match_confidence=config_dict.get('use_match_confidence', True),
            use_triangulation_angle_check=config_dict.get('use_triangulation_angle_check', True),
            verbose=config_dict.get('verbose', True)
        )
    
    def print_summary(self):
        """Print configuration summary"""
        print("\n" + "="*70)
        print("SfM Pipeline Configuration")
        print("="*70)
        
        print("\n🎯 Quality Thresholds:")
        print(f"  Min Triangulation Angle:  {self.quality.min_triangulation_angle_deg}°")
        print(f"  Max Reprojection Error:   {self.quality.max_reprojection_error_px} px")
        print(f"  Min Match Confidence:     {self.quality.min_match_confidence}")
        print(f"  Min Track Length:         {self.quality.min_track_length}")
        print(f"  Min Track (Cleanup):      {self.quality.min_track_length_cleanup}")
        
        print("\n📊 Point Count Limits:")
        print(f"  Max Total Points:         {self.point_limits.max_total_points:,}")
        print(f"  Target Points:            {self.point_limits.target_points:,}")
        print(f"  Points/Pair (Early):      {self.point_limits.max_points_per_pair_early}")
        print(f"  Points/Pair (Mid):        {self.point_limits.max_points_per_pair_mid}")
        print(f"  Points/Pair (Late):       {self.point_limits.max_points_per_pair_late}")
        
        print("\n🧹 Cleanup:")
        print(f"  Frequency:                Every {self.cleanup.cleanup_frequency} cameras")
        print(f"  Short Track Removal:      {self.cleanup.enable_short_track_removal}")
        print(f"  High Error Removal:       {self.cleanup.enable_high_error_removal}")
        
        print("\n⚙️  Features:")
        print(f"  Smart Selection:          {self.use_smart_selection}")
        print(f"  Match Confidence:         {self.use_match_confidence}")
        print(f"  Angle Check:              {self.use_triangulation_angle_check}")
        
        print("="*70 + "\n")


if __name__ == "__main__":
    # Demo: Create and save different configurations
    
    print("Creating default configuration...")
    config = PipelineConfig.default()
    config.print_summary()
    config.save_to_json('/hy-tmp/loftr_sfm/config_default.json')
    
    print("\nCreating conservative configuration...")
    config_conservative = PipelineConfig.conservative()
    config_conservative.print_summary()
    config_conservative.save_to_json('/hy-tmp/loftr_sfm/config_conservative.json')
    
    print("\nCreating aggressive configuration...")
    config_aggressive = PipelineConfig.aggressive()
    config_aggressive.print_summary()
    config_aggressive.save_to_json('/hy-tmp/loftr_sfm/config_aggressive.json')

