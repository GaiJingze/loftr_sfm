#!/usr/bin/env python3
"""
Batch evaluation and visualization script

For each result folder in /hy-tmp/loftr_sfm/output:
- If point_cloud.ply exists
- But reconstruction_visualization.png or evaluation_report.json is missing
- Run evaluate_sfm.py and visualize_results.py
"""

import subprocess
import sys
from pathlib import Path


def main():
    # Base output directory
    output_dir = Path(__file__).parent / 'output'
    
    if not output_dir.exists():
        print(f"Error: Output directory not found: {output_dir}")
        return 1
    
    # Scripts to run
    script_dir = Path(__file__).parent
    evaluate_script = script_dir / 'evaluate_sfm.py'
    visualize_script = script_dir / 'visualize_results.py'
    
    if not evaluate_script.exists():
        print(f"Error: evaluate_sfm.py not found: {evaluate_script}")
        return 1
    
    if not visualize_script.exists():
        print(f"Error: visualize_results.py not found: {visualize_script}")
        return 1
    
    # Find all result folders
    result_folders = [d for d in output_dir.iterdir() if d.is_dir()]
    
    if not result_folders:
        print(f"No result folders found in {output_dir}")
        return 0
    
    print(f"Found {len(result_folders)} result folders in {output_dir}\n")
    
    # Process each folder
    processed = 0
    skipped = 0
    errors = 0
    
    for folder in sorted(result_folders):
        folder_name = folder.name
        
        # Check if point_cloud.ply exists
        point_cloud = folder / 'point_cloud.ply'
        if not point_cloud.exists():
            print(f"⏭️  [{folder_name}] Skipping: point_cloud.ply not found")
            skipped += 1
            continue
        
        # Check if both visualization and evaluation already exist
        visualization = folder / 'reconstruction_visualization.png'
        evaluation = folder / 'evaluation_report.json'
        
        if visualization.exists() and evaluation.exists():
            print(f"✓ [{folder_name}] Already has both visualization and evaluation, skipping")
            skipped += 1
            continue
        
        # Check if reconstruction.json exists (required by both scripts)
        reconstruction_json = folder / 'reconstruction.json'
        if not reconstruction_json.exists():
            print(f"⚠️  [{folder_name}] Skipping: reconstruction.json not found (required for evaluation/visualization)")
            skipped += 1
            continue
        
        # Process this folder
        print(f"\n{'='*80}")
        print(f"📁 Processing: {folder_name}")
        print(f"{'='*80}")
        
        missing = []
        if not visualization.exists():
            missing.append("visualization")
        if not evaluation.exists():
            missing.append("evaluation")
        
        print(f"Missing: {', '.join(missing)}")
        
        # Run evaluation if needed
        if not evaluation.exists():
            print(f"\n[1/2] Running evaluation...")
            try:
                result = subprocess.run(
                    [sys.executable, str(evaluate_script), str(folder)],
                    cwd=script_dir,
                    check=True,
                    capture_output=False
                )
                if evaluation.exists():
                    print(f"✓ Evaluation completed: {evaluation}")
                else:
                    print(f"⚠️  Evaluation script ran but {evaluation.name} was not created")
                    errors += 1
                    continue
            except subprocess.CalledProcessError as e:
                print(f"❌ Evaluation failed with exit code {e.returncode}")
                errors += 1
                continue
            except Exception as e:
                print(f"❌ Error running evaluation: {e}")
                errors += 1
                continue
        else:
            print(f"✓ Evaluation already exists: {evaluation}")
        
        # Run visualization if needed
        if not visualization.exists():
            print(f"\n[2/2] Running visualization...")
            try:
                result = subprocess.run(
                    [sys.executable, str(visualize_script), str(folder)],
                    cwd=script_dir,
                    check=True,
                    capture_output=False
                )
                if visualization.exists():
                    print(f"✓ Visualization completed: {visualization}")
                else:
                    print(f"⚠️  Visualization script ran but {visualization.name} was not created")
                    errors += 1
                    continue
            except subprocess.CalledProcessError as e:
                print(f"❌ Visualization failed with exit code {e.returncode}")
                errors += 1
                continue
            except Exception as e:
                print(f"❌ Error running visualization: {e}")
                errors += 1
                continue
        else:
            print(f"✓ Visualization already exists: {visualization}")
        
        processed += 1
        print(f"✅ [{folder_name}] Completed successfully\n")
    
    # Summary
    print(f"\n{'='*80}")
    print(f"Summary:")
    print(f"  Processed: {processed}")
    print(f"  Skipped:   {skipped}")
    print(f"  Errors:    {errors}")
    print(f"{'='*80}\n")
    
    return 0 if errors == 0 else 1


if __name__ == '__main__':
    sys.exit(main())

