#!/bin/bash
# Run all scenes automatically

set -e  # Exit on error

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=================================================================================="
echo "                    Batch Reconstruction"
echo "=================================================================================="
echo ""

# Scene configurations: (path, scene_name)
declare -a SCENE_PATHS
declare -a SCENE_NAMES

# Extract from run.sh (now hardcoded)
SCENE_PATHS=(
    "/hy-tmp/CV_Assignment1/project/scenes/images/arch"
    "/hy-tmp/CV_Assignment1/project/scenes/cropped/bin_fps2"
    "/hy-tmp/CV_Assignment1/project/scenes/images/chair_fps2"
    "/hy-tmp/CV_Assignment1/project/scenes/images/chinese_heritage_centre"
    "/hy-tmp/CV_Assignment1/project/scenes/images/fire_hydrant_fps2"
    "/hy-tmp/CV_Assignment1/project/scenes/images/name_stand_fps2"
    "/hy-tmp/CV_Assignment1/project/scenes/images/pavilion"
    "/hy-tmp/CV_Assignment1/project/scenes/images/power_cabinet_fps2"
    "/hy-tmp/CV_Assignment1/project/scenes/images/reaching_high_sculpture_fps2"
    "/hy-tmp/CV_Assignment1/project/scenes/images/safety_enclosure_fps2"
)

SCENE_NAMES=(
    "arch"
    "bin"
    "chair"
    "chinese_heritage_centre"
    "fire_hydrant"
    "name_stand"
    "pavilion"
    "power_cabinet"
    "sculpture"
    "safety_enclosure"
)

# Check if arrays have same length
if [ ${#SCENE_PATHS[@]} -ne ${#SCENE_NAMES[@]} ]; then
    echo "Error: Scene paths and names arrays have different lengths!"
    exit 1
fi

echo "Found ${#SCENE_PATHS[@]} scenes:"
echo ""
for i in "${!SCENE_PATHS[@]}"; do
    printf "  %2d. %-30s -> %s\n" $((i+1)) "${SCENE_NAMES[$i]}" "${SCENE_PATHS[$i]}"
done
echo ""

# Ask for confirmation
read -p "Proceed with batch reconstruction? [y/N]: " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "Cancelled."
    exit 0
fi

echo ""
echo "=================================================================================="
echo "                    Starting Batch Reconstruction"
echo "=================================================================================="
echo ""

# Process each scene
SUCCESS=0
FAILED=0
SKIPPED=0

for i in "${!SCENE_PATHS[@]}"; do
    path="${SCENE_PATHS[$i]}"
    scene="${SCENE_NAMES[$i]}"
    
    echo ""
    echo "=================================================================================="
    echo "[$((i+1))/${#SCENE_PATHS[@]}] Processing: $scene"
    echo "=================================================================================="
    echo "Path: $path"
    echo ""
    
    # Check if path exists
    if [ ! -d "$path" ]; then
        echo "⚠️  Warning: Image directory does not exist: $path"
        echo "⏭️  Skipping scene: $scene"
        SKIPPED=$((SKIPPED + 1))
        continue
    fi
    
    # Run reconstruction
    echo "Running: python run_loftr_sfm.py \"$path\" \"$scene\""
    echo ""
    
    if python run_loftr_sfm.py "$path" "$scene"; then
        echo ""
        echo "✅ [$scene] Completed successfully"
        SUCCESS=$((SUCCESS + 1))
    else
        echo ""
        echo "❌ [$scene] Failed with exit code $?"
        FAILED=$((FAILED + 1))
    fi
    
    echo ""
done

# Summary
echo ""
echo "=================================================================================="
echo "                    Summary"
echo "=================================================================================="
echo "  Total:    ${#SCENE_PATHS[@]}"
echo "  Success:  $SUCCESS"
echo "  Failed:   $FAILED"
echo "  Skipped:  $SKIPPED"
echo "=================================================================================="
echo ""

if [ $FAILED -eq 0 ]; then
    echo "✅ All scenes processed successfully!"
    exit 0
else
    echo "⚠️  Some scenes failed. Check the output above for details."
    exit 1
fi
