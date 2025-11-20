"""
Main script to run LoFTR-based Structure from Motion pipeline
Supports both new reconstruction and resume from checkpoint
"""

import numpy as np
import argparse
from pathlib import Path
import json
import time
from sfm_pipeline import LoFTRSfMPipeline
from logger_util import PipelineLogger


def load_camera_intrinsics(calib_path: Path = None, logger=None) -> np.ndarray:
    """Load camera intrinsic matrix"""
    if calib_path and calib_path.exists():
        # Load from calibration file
        data = np.load(calib_path)
        K = data['K'] if 'K' in data else data['mtx']
        if logger:
            logger.log(f"[Calibration] Loaded intrinsics from {calib_path}")
        else:
            print(f"[Calibration] Loaded intrinsics from {calib_path}")
    else:
        # Use default iPhone 12 intrinsics as in your project
        K = np.array([[3183.592270336112,     0.0,              1911.3122172243477],
                      [   0.0,              3183.8330165146126, 1100.814254448177],
                      [   0.0,                 0.0,                 1.0]], dtype=np.float64)
        if logger:
            logger.log("[Calibration] Using default iPhone 12 intrinsics")
        else:
            print("[Calibration] Using default iPhone 12 intrinsics")
    
    if logger:
        logger.log(f"K = \n{K}")
    else:
        print(f"K = \n{K}")
    return K


def load_matches_from_dir(matches_dir: Path) -> dict:
    """
    Load all saved matches from directory
    
    Args:
        matches_dir: Directory containing match files
        
    Returns:
        Dictionary of matches {(i, j): match_data}
    """
    matches_dict = {}
    
    print(f"[Resume] Loading matches from {matches_dir}")
    
    # Find all match files
    match_files = sorted(matches_dir.glob("matches_*.npz"))
    
    if not match_files:
        print(f"[Error] No match files found in {matches_dir}")
        return None
    
    print(f"[Resume] Found {len(match_files)} match files")
    
    for match_file in match_files:
        # Parse filename: matches_XXX_YYY.npz
        filename = match_file.stem
        parts = filename.split('_')
        
        if len(parts) != 3:
            continue
        
        try:
            i = int(parts[1])
            j = int(parts[2])
        except ValueError:
            continue
        
        # Load match data
        data = np.load(match_file)
        
        matches_dict[(i, j)] = {
            'keypoints0': data['keypoints0'],
            'keypoints1': data['keypoints1'],
            'confidence': data['confidence'],
            'matches': data['matches']
        }
        
        # Also add reverse direction
        matches_dict[(j, i)] = {
            'keypoints0': data['keypoints1'],
            'keypoints1': data['keypoints0'],
            'confidence': data['confidence'],
            'matches': data['matches'][:, [1, 0]]
        }
    
    n_unique_pairs = len(match_files)
    print(f"[Resume] Loaded {n_unique_pairs} unique pairs ({len(matches_dict)} total with reverse)")
    
    return matches_dict


def resume_from_checkpoint(checkpoint_dir: Path, args):
    """
    Resume reconstruction from checkpoint directory
    
    Args:
        checkpoint_dir: Previous output directory with matches
        args: Command line arguments (can override some settings)
    """
    checkpoint_dir = Path(checkpoint_dir)
    
    print("\n" + "="*60)
    print("Resuming from Checkpoint")
    print("="*60)
    
    # Load previous config
    config_path = checkpoint_dir / 'config.json'
    if not config_path.exists():
        print(f"[Error] Config file not found: {config_path}")
        print("[Error] Not a valid checkpoint directory")
        return
    
    with open(config_path, 'r') as f:
        prev_config = json.load(f)
    
    print(f"\n[Resume] Previous run:")
    print(f"  Scene: {prev_config['scene']}")
    print(f"  Image dir: {prev_config['image_dir']}")
    print(f"  Model: {prev_config['model_type']}")
    print(f"  Timestamp: {prev_config['timestamp']}")
    
    # Check matches directory
    matches_dir = checkpoint_dir / 'matches'
    if not matches_dir.exists():
        print(f"[Error] Matches directory not found: {matches_dir}")
        print("[Error] Cannot resume without saved matches")
        return
    
    # Load matches
    matches_dict = load_matches_from_dir(matches_dir)
    if matches_dict is None or len(matches_dict) == 0:
        print("[Error] Failed to load matches")
        return
    
    # Create new output directory
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    scene_name = prev_config['scene']
    output_dir = Path(args.output_dir) / f"loftr_sfm_{scene_name}_resumed_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n[Resume] New output directory: {output_dir}")
    
    # Merge configs (command line args can override)
    config = {
        'scene': prev_config['scene'],
        'image_dir': prev_config['image_dir'],
        'model_type': prev_config['model_type'],
        'match_threshold': prev_config['match_threshold'],
        'resize': prev_config.get('resize', 640),
        'ba_frequency': args.ba_frequency if hasattr(args, 'ba_frequency') else prev_config.get('ba_frequency', 5),
        'max_cameras': args.max_cameras if hasattr(args, 'max_cameras') else None,
        'timestamp': timestamp,
        'resumed_from': str(checkpoint_dir),
        'resume_timestamp': timestamp
    }
    
    with open(output_dir / 'config.json', 'w') as f:
        json.dump(config, f, indent=2)
    
    # Load camera intrinsics
    calib_path = Path(args.calib_path) if hasattr(args, 'calib_path') and args.calib_path else None
    K = load_camera_intrinsics(calib_path)
    
    # Load pipeline config if provided
    pipeline_config = None
    from quality_config import PipelineConfig
    
    if hasattr(args, 'config') and args.config:
        # User specified config via --config
        config_path = Path(args.config)
        if config_path.exists():
            print(f"[Config] Loading pipeline configuration from {config_path}")
            pipeline_config = PipelineConfig.load_from_json(str(config_path))
        else:
            print(f"[Warning] Config file not found: {config_path}, using default config")
    elif (checkpoint_dir / 'pipeline_config.json').exists():
        # Try to load config from checkpoint
        print(f"[Config] Loading pipeline configuration from checkpoint")
        pipeline_config = PipelineConfig.load_from_json(str(checkpoint_dir / 'pipeline_config.json'))
    else:
        # Try default config location
        default_config = Path(__file__).parent / 'config.json'
        if default_config.exists():
            print(f"[Config] Loading default pipeline configuration from {default_config}")
            pipeline_config = PipelineConfig.load_from_json(str(default_config))
        else:
            print(f"[Config] No configuration file found, using built-in defaults")
    
    # Initialize pipeline
    print("\n[Resume] Initializing pipeline...")
    pipeline = LoFTRSfMPipeline(
        K=K,
        output_dir=output_dir,
        loftr_model=config['model_type'],
        match_threshold=config['match_threshold'],
        config=pipeline_config
    )
    
    # Load images
    image_dir = Path(config['image_dir'])
    if not image_dir.exists():
        print(f"[Error] Image directory not found: {image_dir}")
        print(f"[Error] Original path may have changed: {image_dir}")
        return
    
    image_paths = pipeline.load_images(image_dir)
    
    if len(image_paths) < 2:
        print("[Error] Need at least 2 images")
        return
    
    # Skip matching - use loaded matches!
    print(f"\n[Resume] ✅ Skipping matching phase (using {len(matches_dict)//2} saved matches)")
    estimated_time_saved = len(image_paths) * (len(image_paths) - 1) // 2 * 0.5
    print(f"[Resume] Estimated time saved: ~{estimated_time_saved:.0f} seconds!")
    
    # Find best initial pair
    print("\n[Resume] Finding best initial pair...")
    initial_pair = pipeline.find_best_initial_pair(matches_dict)
    
    # Initialize reconstruction
    print("\n[Resume] Initializing reconstruction...")
    if not pipeline.initialize_reconstruction(matches_dict, initial_pair):
        print("[Error] Failed to initialize reconstruction")
        return
    
    # Run incremental reconstruction
    print("\n[Resume] Starting incremental reconstruction...")
    
    max_cameras = config.get('max_cameras', None)
    if max_cameras is None:
        max_cameras = len(image_paths)
    
    cameras_added = 0
    consecutive_failures = 0
    max_failures = 10
    
    start_time = time.time()
    
    while len(pipeline.cameras) < max_cameras and consecutive_failures < max_failures:
        new_cam = pipeline.add_next_camera(matches_dict, min_matches=30)
        
        if new_cam is None:
            consecutive_failures += 1
            print(f"[Pipeline] Failed to add camera ({consecutive_failures}/{max_failures})")
            continue
        
        consecutive_failures = 0
        cameras_added += 1
        
        # Run bundle adjustment periodically
        skip_ba = getattr(args, 'skip_ba', False)
        if not skip_ba and cameras_added % config['ba_frequency'] == 0:
            print(f"\n[Pipeline] Running bundle adjustment...")
            pipeline.cameras, pipeline.points_3d = pipeline.bundle_adjustment.optimize(
                pipeline.cameras, pipeline.points_3d, pipeline.observations,
                fix_cameras=[initial_pair[0]]
            )
        
        print(f"[Pipeline] Progress: {len(pipeline.cameras)}/{len(image_paths)} cameras, "
              f"{len(pipeline.points_3d)} points")
    
    # Final bundle adjustment
    skip_ba = getattr(args, 'skip_ba', False)
    if not skip_ba and len(pipeline.cameras) > 2:
        print("\n[Pipeline] Running final bundle adjustment...")
        pipeline.cameras, pipeline.points_3d = pipeline.bundle_adjustment.optimize(
            pipeline.cameras, pipeline.points_3d, pipeline.observations,
            fix_cameras=[initial_pair[0]]
        )
    
    # Save results
    pipeline.save_results()
    
    elapsed = time.time() - start_time
    
    print("\n" + "="*60)
    print("Reconstruction completed!")
    print(f"Reconstructed {len(pipeline.cameras)}/{len(image_paths)} cameras")
    print(f"Total 3D points: {len(pipeline.points_3d)}")
    print(f"Time (reconstruction only): {elapsed:.1f}s")
    print(f"Results saved to: {output_dir}")
    print("="*60)


def run_reconstruction(args):
    """Run the complete reconstruction pipeline"""
    # Create output directory
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) / f"loftr_sfm_{args.scene}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize logger (all output goes to log file, only key events to console)
    log_file = output_dir / 'pipeline.log'
    logger = PipelineLogger(log_file, verbose_console=False)
    logger.log(f"Starting reconstruction for scene: {args.scene}")
    logger.log(f"Output directory: {output_dir}")
    
    # Load camera intrinsics
    K = load_camera_intrinsics(args.calib_path, logger)
    
    # Load pipeline config if provided
    pipeline_config = None
    from quality_config import PipelineConfig
    from dataclasses import asdict
    
    if args.config:
        # User specified config via --config
        config_path = Path(args.config)
        if config_path.exists():
            logger.log(f"[Config] Loading pipeline configuration from {config_path}")
            pipeline_config = PipelineConfig.load_from_json(str(config_path))
        else:
            logger.warning(f"Config file not found: {config_path}, using default config", to_console=True)
            pipeline_config = None
    else:
        # Try default config location
        default_config = Path(__file__).parent / 'config.json'
        if default_config.exists():
            logger.log(f"[Config] Loading default pipeline configuration from {default_config}")
            pipeline_config = PipelineConfig.load_from_json(str(default_config))
        else:
            logger.log("[Config] No configuration file found, using built-in defaults")
    
    # Use default config if none was loaded
    if pipeline_config is None:
        pipeline_config = PipelineConfig.default()
    
    # Save complete configuration (including pipeline config and run parameters)
    config = {
        # Run parameters
        'scene': args.scene,
        'image_dir': str(args.image_dir),
        'model_type': args.model_type,
        'match_threshold': args.match_threshold,
        'resize': args.resize,
        'ba_frequency': args.ba_frequency,
        'timestamp': timestamp,
        # Pipeline configuration (complete)
        'quality': asdict(pipeline_config.quality),
        'point_limits': asdict(pipeline_config.point_limits),
        'cleanup': asdict(pipeline_config.cleanup),
        'use_smart_selection': pipeline_config.use_smart_selection,
        'use_match_confidence': pipeline_config.use_match_confidence,
        'use_triangulation_angle_check': pipeline_config.use_triangulation_angle_check,
        'verbose': pipeline_config.verbose
    }
    
    with open(output_dir / 'config.json', 'w') as f:
        json.dump(config, f, indent=2)
    
    logger.log(f"[Config] Saved complete configuration to {output_dir / 'config.json'}")
    
    # Check if pre-computed matches exist
    script_dir = Path(__file__).parent
    loftr_matches_dir = script_dir / 'loftr_matches' / args.scene
    matches_dict = None
    
    if loftr_matches_dir.exists() and loftr_matches_dir.is_dir():
        match_files = list(loftr_matches_dir.glob("*.npz"))
        if len(match_files) > 0:
            logger.log(f"\n[Matches] Found pre-computed matches in {loftr_matches_dir}")
            logger.log(f"[Matches] Loading {len(match_files)} match files...")
            matches_dict = load_matches_from_dir(loftr_matches_dir)
            if matches_dict is None or len(matches_dict) == 0:
                logger.warning("Failed to load matches, will run LoFTR matching instead", to_console=True)
                matches_dict = None
            else:
                logger.log(f"[Matches] Successfully loaded {len(matches_dict)} match pairs")
        else:
            logger.log(f"[Matches] No match files found in {loftr_matches_dir}, will run LoFTR matching")
    else:
        logger.log(f"[Matches] No pre-computed matches found for scene '{args.scene}', will run LoFTR matching")
    
    # Initialize pipeline
    pipeline = LoFTRSfMPipeline(
        K=K,
        output_dir=output_dir,
        loftr_model=args.model_type,
        match_threshold=args.match_threshold,
        config=pipeline_config,
        logger=logger
    )
    
    # Run reconstruction
    start_time = time.time()
    pipeline.run(
        image_dir=Path(args.image_dir),
        ba_frequency=args.ba_frequency,
        max_cameras=args.max_cameras,
        skip_ba=args.skip_ba,
        matches_dict=matches_dict
    )
    elapsed = time.time() - start_time
    
    logger.log(f"\n[Timing] Total reconstruction time: {elapsed:.2f}s", to_console=True)
    logger.close()
    

def main():
    parser = argparse.ArgumentParser(
        description='LoFTR-based Structure from Motion Pipeline (with resume support)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # New reconstruction
  python run_loftr_sfm.py /path/to/images scene_name
  
  # Resume from checkpoint
  python run_loftr_sfm.py --resume /path/to/output/loftr_sfm_scene_TIMESTAMP
  
  # Resume with different parameters
  python run_loftr_sfm.py --resume /path/to/checkpoint --max_cameras 30 --ba_frequency 10
        """
    )
    
    # Resume mode
    parser.add_argument('--resume', '--ckpt', type=str, default=None,
                       help='Resume from checkpoint directory (e.g., output/loftr_sfm_scene_TIMESTAMP)')
    
    # Required arguments (for new reconstruction)
    parser.add_argument('image_dir', type=str, nargs='?',
                       help='Directory containing input images (required for new reconstruction)')
    parser.add_argument('scene', type=str, nargs='?',
                       help='Scene name (e.g., arch, pavilion) (required for new reconstruction)')
    
    # Optional arguments
    parser.add_argument('--output_dir', type=str, default='output',
                       help='Output directory (default: output)')
    parser.add_argument('--calib_path', type=str, default=None,
                       help='Path to camera calibration file')
    parser.add_argument('--model_type', type=str, default='outdoor',
                       choices=['outdoor', 'indoor'],
                       help='LoFTR model type (default: outdoor)')
    parser.add_argument('--match_threshold', type=float, default=0.2,
                       help='LoFTR matching confidence threshold (default: 0.2)')
    parser.add_argument('--resize', type=int, default=640,
                       help='Resize longest edge to this size (default: 640)')
    parser.add_argument('--ba_frequency', type=int, default=5,
                       help='Run bundle adjustment every N images (default: 5)')
    parser.add_argument('--skip-ba', action='store_true',
                       help='Skip bundle adjustment (faster but less accurate)')
    parser.add_argument('--max_cameras', type=int, default=None,
                       help='Maximum cameras to reconstruct (default: all)')
    parser.add_argument('--config', type=str, default=None,
                       help='Path to pipeline configuration JSON file (e.g., config_relaxed.json)')
    
    args = parser.parse_args()
    
    # Check if resume mode
    if args.resume:
        print(f"[Mode] Resume from checkpoint: {args.resume}")
        checkpoint_dir = Path(args.resume)
        
        if not checkpoint_dir.exists():
            print(f"[Error] Checkpoint directory does not exist: {checkpoint_dir}")
            return
        
        # Resume from checkpoint
        resume_from_checkpoint(checkpoint_dir, args)
        
    else:
        # New reconstruction mode
        if not args.image_dir or not args.scene:
            print("[Error] For new reconstruction, both image_dir and scene are required")
            print("Usage: python run_loftr_sfm.py IMAGE_DIR SCENE_NAME")
            print("   or: python run_loftr_sfm.py --resume CHECKPOINT_DIR")
            parser.print_help()
            return
        
        print(f"[Mode] New reconstruction: {args.scene}")
        
        # Validate input directory
        image_dir = Path(args.image_dir)
        if not image_dir.exists():
            print(f"[Error] Image directory does not exist: {image_dir}")
            return
        
        # Run new reconstruction
        run_reconstruction(args)


if __name__ == '__main__':
    main()