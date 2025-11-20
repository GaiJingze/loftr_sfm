#!/bin/bash
# Evaluate and visualize all reconstruction results in output directory

set -e  # Exit on error

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

OUTPUT_DIR="$SCRIPT_DIR/output"

if [ ! -d "$OUTPUT_DIR" ]; then
    echo "Error: Output directory not found: $OUTPUT_DIR"
    exit 1
fi

echo "=================================================================================="
echo "            Batch Evaluation, Visualization, and Reprojection"
echo "            (Automatically skips already completed steps)"
echo "=================================================================================="
echo "Output directory: $OUTPUT_DIR"
echo ""

# Find all result directories (those containing reconstruction.json)
declare -a RESULT_DIRS

for dir in "$OUTPUT_DIR"/*; do
    if [ -d "$dir" ] && [ -f "$dir/reconstruction.json" ]; then
        RESULT_DIRS+=("$dir")
    fi
done

# Check if we found any results
if [ ${#RESULT_DIRS[@]} -eq 0 ]; then
    echo "No reconstruction results found in $OUTPUT_DIR"
    echo "(Looking for directories containing reconstruction.json)"
    exit 0
fi

echo "Found ${#RESULT_DIRS[@]} reconstruction results:"
echo ""
for i in "${!RESULT_DIRS[@]}"; do
    dir_name=$(basename "${RESULT_DIRS[$i]}")
    printf "  %2d. %s\n" $((i+1)) "$dir_name"
done
echo ""

# Ask for confirmation
read -p "Proceed with evaluation and visualization? [y/N]: " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "Cancelled."
    exit 0
fi

echo ""
echo "=================================================================================="
echo "                    Starting Batch Processing"
echo "=================================================================================="
echo ""

# Process each result
SUCCESS=0
FAILED=0
SKIPPED=0

for i in "${!RESULT_DIRS[@]}"; do
    result_dir="${RESULT_DIRS[$i]}"
    dir_name=$(basename "$result_dir")
    
    echo ""
    echo "=================================================================================="
    echo "[$((i+1))/${#RESULT_DIRS[@]}] Processing: $dir_name"
    echo "=================================================================================="
    echo "Directory: $result_dir"
    echo ""
    
    # Check if reconstruction.json exists
    if [ ! -f "$result_dir/reconstruction.json" ]; then
        echo "⚠️  Warning: reconstruction.json not found"
        echo "⏭️  Skipping: $dir_name"
        SKIPPED=$((SKIPPED + 1))
        continue
    fi
    
    # Check which steps are already complete
    has_eval=false
    has_viz=false
    has_reproj=false
    
    if [ -f "$result_dir/evaluation_report.json" ]; then
        has_eval=true
    fi
    if [ -f "$result_dir/reconstruction_visualization.png" ]; then
        has_viz=true
    fi
    if [ -d "$result_dir/reprojection" ] && [ -n "$(ls -A "$result_dir/reprojection" 2>/dev/null)" ]; then
        has_reproj=true
    fi
    
    # Skip if all steps are complete
    if [ "$has_eval" = true ] && [ "$has_viz" = true ] && [ "$has_reproj" = true ]; then
        echo "✓ All evaluation steps already completed:"
        echo "  - evaluation_report.json exists"
        echo "  - reconstruction_visualization.png exists"
        echo "  - reprojection/ directory exists and is non-empty"
        echo "⏭️  Skipping: $dir_name"
        SKIPPED=$((SKIPPED + 1))
        continue
    fi
    
    # Show which steps will be run
    steps_to_run=()
    if [ "$has_eval" = false ]; then
        steps_to_run+=("evaluation")
    fi
    if [ "$has_viz" = false ]; then
        steps_to_run+=("visualization")
    fi
    if [ "$has_reproj" = false ]; then
        steps_to_run+=("reprojection")
    fi
    echo "Running steps: ${steps_to_run[*]}"
    echo ""
    
    step_num=1
    total_steps=${#steps_to_run[@]}
    
    # Step 1: Run evaluation (if needed)
    if [ "$has_eval" = false ]; then
        echo "[$step_num/$total_steps] Running evaluation..."
        echo "Command: python evaluate_sfm.py \"$result_dir\""
        echo ""
        
        if python evaluate_sfm.py "$result_dir"; then
            if [ -f "$result_dir/evaluation_report.json" ]; then
                echo "✓ Evaluation completed: $result_dir/evaluation_report.json"
            else
                echo "⚠️  Evaluation ran but evaluation_report.json was not created"
            fi
        else
            echo "❌ Evaluation failed with exit code $?"
            FAILED=$((FAILED + 1))
            echo ""
            continue
        fi
        echo ""
        step_num=$((step_num + 1))
    else
        echo "⏭️  Evaluation already complete, skipping..."
        echo ""
    fi
    
    # Step 2: Run visualization (if needed)
    if [ "$has_viz" = false ]; then
        echo "[$step_num/$total_steps] Running visualization..."
        echo "Command: python visualize_results.py \"$result_dir\""
        echo ""
        
        if python visualize_results.py "$result_dir"; then
            if [ -f "$result_dir/reconstruction_visualization.png" ]; then
                echo "✓ Visualization completed: $result_dir/reconstruction_visualization.png"
            else
                echo "⚠️  Visualization ran but reconstruction_visualization.png was not created"
            fi
        else
            echo "❌ Visualization failed with exit code $?"
            FAILED=$((FAILED + 1))
            echo ""
            continue
        fi
        echo ""
        step_num=$((step_num + 1))
    else
        echo "⏭️  Visualization already complete, skipping..."
        echo ""
    fi
    
    # Step 3: Run reprojection (if needed)
    if [ "$has_reproj" = false ]; then
        echo "[$step_num/$total_steps] Running reprojection..."
        echo "Command: python reprojection.py \"$result_dir\""
        echo ""
        
        if python reprojection.py "$result_dir"; then
            if [ -d "$result_dir/reprojection" ] && [ -n "$(ls -A "$result_dir/reprojection" 2>/dev/null)" ]; then
                reprojection_count=$(ls -1 "$result_dir/reprojection"/*.jpg "$result_dir/reprojection"/*.png 2>/dev/null | wc -l)
                echo "✓ Reprojection completed: $reprojection_count images in $result_dir/reprojection/"
            else
                echo "⚠️  Reprojection ran but no images were created"
            fi
        else
            echo "❌ Reprojection failed with exit code $?"
            FAILED=$((FAILED + 1))
            echo ""
            continue
        fi
        echo ""
    else
        echo "⏭️  Reprojection already complete, skipping..."
        echo ""
    fi
    
    echo "✅ [$dir_name] Completed successfully"
    SUCCESS=$((SUCCESS + 1))
    
    echo ""
done

# Summary
echo ""
echo "=================================================================================="
echo "                    Summary"
echo "=================================================================================="
echo "  Total:    ${#RESULT_DIRS[@]}"
echo "  Success:  $SUCCESS"
echo "  Failed:   $FAILED"
echo "  Skipped:  $SKIPPED"
echo "=================================================================================="
echo ""

if [ $FAILED -eq 0 ]; then
    echo "✅ All results processed successfully!"
    exit 0
else
    echo "⚠️  Some results failed. Check the output above for details."
    exit 1
fi

