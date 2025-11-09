"""
Main script to run LoFTR-based Structure from Motion pipeline
"""

import numpy as np
import argparse
from pathlib import Path
import json
import time
from sfm_pipeline import LoFTRSfMPipeline


def load_camera_intrinsics(calib_path: Path = None) -> np.ndarray:
    """Load camera intrinsic matrix"""
    if calib_path and calib_path.exists():
        # Load from calibration file
        data = np.load(calib_path)
        K = data['K'] if 'K' in data else data['mtx']
        print(f"[Calibration] Loaded intrinsics from {calib_path}")
    else:
        # Use default iPhone 12 intrinsics as in your project
        K = np.array([[3183.592270336112,     0.0,              1911.3122172243477],
                      [   0.0,              3183.8330165146126, 1100.814254448177],
                      [   0.0,                 0.0,                 1.0]], dtype=np.float64)
        print("[Calibration] Using default iPhone 12 intrinsics")
    
    print(f"K = \n{K}")
    return K


def run_reconstruction(args):
    """Run the complete reconstruction pipeline"""
    # Create output directory
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) / f"loftr_sfm_{args.scene}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save configuration
    config = {
        'scene': args.scene,
        'image_dir': str(args.image_dir),
        'model_type': args.model_type,
        'match_threshold': args.match_threshold,
        'resize': args.resize,
        'ba_frequency': args.ba_frequency,
        'timestamp': timestamp
    }
    
    with open(output_dir / 'config.json', 'w') as f:
        json.dump(config, f, indent=2)
    
    # Load camera intrinsics
    K = load_camera_intrinsics(args.calib_path)
    
    # Initialize pipeline
    pipeline = LoFTRSfMPipeline(
        K=K,
        output_dir=output_dir,
        loftr_model=args.model_type,
        match_threshold=args.match_threshold
    )
    
    # Run reconstruction
    start_time = time.time()
    pipeline.run(
        image_dir=Path(args.image_dir),
        ba_frequency=args.ba_frequency
    )
    elapsed = time.time() - start_time
    
    print(f"\n[Timing] Total reconstruction time: {elapsed:.2f}s")
    

def main():
    parser = argparse.ArgumentParser(
        description='LoFTR-based Structure from Motion Pipeline'
    )
    
    # Required arguments
    parser.add_argument('image_dir', type=str,
                       help='Directory containing input images')
    parser.add_argument('scene', type=str,
                       help='Scene name (e.g., arch, pavilion)')
    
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
    
    args = parser.parse_args()
    
    # Validate input directory
    image_dir = Path(args.image_dir)
    if not image_dir.exists():
        print(f"Error: Image directory {image_dir} does not exist")
        return
    
    # Run reconstruction
    run_reconstruction(args)


if __name__ == '__main__':
    main()