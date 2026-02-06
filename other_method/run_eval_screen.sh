#!/bin/bash

# Define session name
SESSION_NAME="eval_nano_banana2_images"

# Check if session already exists
if screen -list | grep -q "$SESSION_NAME"; then
    echo "Session '$SESSION_NAME' already exists. Attaching..."
    screen -r "$SESSION_NAME"
else
    echo "Creating new screen session '$SESSION_NAME'..."
    # Create detached session
    screen -dmS "$SESSION_NAME"
    
    # Resolve paths
    DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
    ENV_PATH="$DIR/../artevo"

    # Send commands to the session
    # 1. Activate environment (using absolute path)
    screen -S "$SESSION_NAME" -X stuff "conda activate $ENV_PATH\n"
    # 2. Change directory to other_method
    screen -S "$SESSION_NAME" -X stuff "cd $DIR\n"
    
    # 3. Run evaluation command
    CMD="python evaluate_images.py --image_dir outputs/nano_banana2 --dataset \"../dataset/complexdata.json\" --batch"
    echo "Running: $CMD"
    screen -S "$SESSION_NAME" -X stuff "$CMD\n"
    
    echo "Evaluation started in background screen session '$SESSION_NAME'."
    echo "Use 'screen -r $SESSION_NAME' to view progress."
fi
