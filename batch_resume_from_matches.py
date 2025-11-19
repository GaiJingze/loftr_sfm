#!/usr/bin/env python3
"""
Batch resume reconstruction from extracted matches

1. Extract matches from each scene in output/ directory
2. Deduplicate by scene name (e.g., arch and arch_resumed are the same scene)
3. Copy matches to output_new/ directory
4. Run resume reconstruction for each scene
"""

import subprocess
import sys
import shutil
import json
import re
from pathlib import Path
from collections import defaultdict


def extract_scene_name(folder_name: str) -> str:
    """
    Extract base scene name from folder name
    
    Examples:
        loftr_sfm_arch_20251112_233445 -> arch
        loftr_sfm_arch_resumed_20251113_162347 -> arch
        loftr_sfm_chinese_heritage_centre_20251113_122116 -> chinese_heritage_centre
    """
    # Remove prefix "loftr_sfm_"
    if folder_name.startswith("loftr_sfm_"):
        folder_name = folder_name[len("loftr_sfm_"):]
    
    # Remove timestamp suffix (format: _YYYYMMDD_HHMMSS)
    # Also remove "_resumed" if present
    folder_name = re.sub(r'_resumed(_\d{8}_\d{6})?$', '', folder_name)
    folder_name = re.sub(r'_\d{8}_\d{6}$', '', folder_name)
    
    return folder_name


def find_scenes_with_matches(output_dir: Path) -> dict:
    """
    Find all scenes with matches, deduplicated by scene name
    
    Returns:
        dict: {scene_name: best_checkpoint_dir}
    """
    scenes = {}
    
    for folder in sorted(output_dir.iterdir()):
        if not folder.is_dir():
            continue
        
        folder_name = folder.name
        
        # Skip test directories
        if folder_name == 'test':
            continue
        
        # Check if matches directory exists
        matches_dir = folder / 'matches'
        if not matches_dir.exists() or not matches_dir.is_dir():
            continue
        
        # Check if matches directory has any .npz files
        match_files = list(matches_dir.glob("matches_*.npz"))
        if len(match_files) == 0:
            continue
        
        # Extract scene name
        scene_name = extract_scene_name(folder_name)
        
        # Keep the one with most matches (or first one if same)
        if scene_name not in scenes:
            scenes[scene_name] = folder
        else:
            # Prefer non-resumed versions, or the one with more matches
            current_matches = len(match_files)
            existing_matches = len(list((scenes[scene_name] / 'matches').glob("matches_*.npz")))
            
            if current_matches > existing_matches:
                scenes[scene_name] = folder
            elif 'resumed' not in folder_name and 'resumed' in scenes[scene_name].name:
                scenes[scene_name] = folder
    
    return scenes


def copy_matches_to_new_dir(source_dir: Path, target_dir: Path, scene_name: str) -> bool:
    """
    Copy matches and necessary config files to new directory
    
    Returns:
        bool: True if successful
    """
    target_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy matches directory
    source_matches = source_dir / 'matches'
    target_matches = target_dir / 'matches'
    
    if target_matches.exists():
        shutil.rmtree(target_matches)
    
    shutil.copytree(source_matches, target_matches)
    print(f"  ✓ Copied {len(list(target_matches.glob('*.npz')))} match files")
    
    # Copy or create config.json
    source_config = source_dir / 'config.json'
    target_config = target_dir / 'config.json'
    
    if source_config.exists():
        with open(source_config, 'r') as f:
            config = json.load(f)
        
        # Update scene name if needed
        config['scene'] = scene_name
        
        with open(target_config, 'w') as f:
            json.dump(config, f, indent=2)
        print(f"  ✓ Copied config.json")
    else:
        # Create minimal config.json
        config = {
            'scene': scene_name,
            'image_dir': str(source_dir),  # Will be overridden by resume
            'model_type': 'outdoor',
            'match_threshold': 0.2,
            'resize': 640
        }
        with open(target_config, 'w') as f:
            json.dump(config, f, indent=2)
        print(f"  ✓ Created minimal config.json")
    
    # Copy pipeline_config.json if exists
    source_pipeline_config = source_dir / 'pipeline_config.json'
    target_pipeline_config = target_dir / 'pipeline_config.json'
    
    if source_pipeline_config.exists():
        shutil.copy2(source_pipeline_config, target_pipeline_config)
        print(f"  ✓ Copied pipeline_config.json")
    
    return True


def main():
    script_dir = Path(__file__).parent
    output_dir = script_dir / 'output'
    output_new_dir = script_dir / 'output_new'
    run_script = script_dir / 'run_loftr_sfm.py'
    
    if not output_dir.exists():
        print(f"Error: Output directory not found: {output_dir}")
        return 1
    
    if not run_script.exists():
        print(f"Error: run_loftr_sfm.py not found: {run_script}")
        return 1
    
    print("="*80)
    print("Batch Resume from Matches")
    print("="*80)
    print(f"Source: {output_dir}")
    print(f"Target: {output_new_dir}\n")
    
    # Find all scenes with matches
    print("Scanning for scenes with matches...")
    scenes = find_scenes_with_matches(output_dir)
    
    if not scenes:
        print("No scenes with matches found!")
        return 1
    
    print(f"\nFound {len(scenes)} unique scenes with matches:\n")
    for scene_name, checkpoint_dir in sorted(scenes.items()):
        n_matches = len(list((checkpoint_dir / 'matches').glob("*.npz")))
        print(f"  • {scene_name:30s} ({n_matches:4d} matches) from {checkpoint_dir.name}")
    
    # Ask for confirmation
    print(f"\n{'='*80}")
    response = input(f"Proceed with extracting matches and running resume for {len(scenes)} scenes? [y/N]: ")
    if response.lower() != 'y':
        print("Cancelled.")
        return 0
    
    # Extract matches to output_new
    print(f"\n{'='*80}")
    print("Step 1: Extracting matches to output_new/")
    print("="*80)
    
    extracted_scenes = {}
    
    for scene_name, checkpoint_dir in sorted(scenes.items()):
        print(f"\n[{scene_name}]")
        print(f"  Source: {checkpoint_dir}")
        
        target_dir = output_new_dir / f"loftr_sfm_{scene_name}_matches"
        
        if copy_matches_to_new_dir(checkpoint_dir, target_dir, scene_name):
            extracted_scenes[scene_name] = target_dir
            print(f"  ✓ Extracted to: {target_dir}")
        else:
            print(f"  ❌ Failed to extract matches")
    
    if not extracted_scenes:
        print("\nNo scenes were successfully extracted!")
        return 1
    
    # Run resume for each scene
    print(f"\n{'='*80}")
    print("Step 2: Running resume reconstruction")
    print("="*80)
    
    processed = 0
    failed = 0
    
    for scene_name, checkpoint_dir in sorted(extracted_scenes.items()):
        print(f"\n{'='*80}")
        print(f"Processing: {scene_name}")
        print(f"{'='*80}")
        print(f"Checkpoint: {checkpoint_dir}")
        
        try:
            # Run resume
            cmd = [
                sys.executable,
                str(run_script),
                '--resume',
                str(checkpoint_dir)
            ]
            
            print(f"Command: {' '.join(cmd)}\n")
            
            result = subprocess.run(
                cmd,
                cwd=script_dir,
                check=False,
                capture_output=False
            )
            
            if result.returncode == 0:
                print(f"\n✓ [{scene_name}] Completed successfully")
                processed += 1
            else:
                print(f"\n❌ [{scene_name}] Failed with exit code {result.returncode}")
                failed += 1
                
        except KeyboardInterrupt:
            print(f"\n\nInterrupted by user")
            break
        except Exception as e:
            print(f"\n❌ [{scene_name}] Error: {e}")
            failed += 1
    
    # Summary
    print(f"\n{'='*80}")
    print("Summary")
    print("="*80)
    print(f"  Extracted: {len(extracted_scenes)} scenes")
    print(f"  Processed: {processed} scenes")
    print(f"  Failed:    {failed} scenes")
    print(f"{'='*80}\n")
    
    return 0 if failed == 0 else 1


if __name__ == '__main__':
    sys.exit(main())

