#!/bin/bash
# Script to kill all screen sessions started by run_screen_10.sh

SESSION_PREFIX="${1:-artisan_part}"

echo "Searching for screen sessions with prefix: '${SESSION_PREFIX}'..."

# Find session IDs
SESSIONS=$(screen -ls | grep "${SESSION_PREFIX}" | awk '{print $1}')

if [ -z "$SESSIONS" ]; then
    echo "No matching screen sessions found."
    exit 0
fi

echo "Found sessions:"
echo "$SESSIONS"

# Kill them
for SESSION in $SESSIONS; do
    echo "Terminating ${SESSION}..."
    screen -X -S "${SESSION}" quit
done

echo "Done. All sessions terminated."
screen -ls
