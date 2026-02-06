#!/bin/bash

# Define session name
SESSION_NAME="gen_gpt_images"

# Check if session already exists
if screen -list | grep -q "$SESSION_NAME"; then
    echo "Session '$SESSION_NAME' already exists. Attaching..."
    screen -r "$SESSION_NAME"
else
    echo "Creating new screen session '$SESSION_NAME'..."
    # Create detached session
    screen -dmS "$SESSION_NAME"
    
    # Send commands to the session
    # 1. Activate environment
    screen -S "$SESSION_NAME" -X stuff "conda activate artevo\n"
    # 2. Change directory to other_method (assuming script is run from project root or other_method)
    # We use absolute path to be safe
    DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
    screen -S "$SESSION_NAME" -X stuff "cd $DIR\n"
    
    # 3. Run generation command
    # Using complexdata.json and method gpt-image-1 as implied by user context
    CMD="python generate_images.py --dataset \"../dataset/complexdata.json\" --method \"gpt-image-1\""
    echo "Running: $CMD"
    screen -S "$SESSION_NAME" -X stuff "$CMD\n"
    
    echo "Generation started in background screen session '$SESSION_NAME'."
    echo "Use 'screen -r $SESSION_NAME' to view progress."
fi
