#!/bin/bash
# Start the Engine Cycle Simulator on Linux/Mac.
# Run with:  bash start_simulator.sh     (no "chmod +x" needed)
cd "$(dirname "$0")" || exit 1

if ! command -v python3 >/dev/null 2>&1; then
  echo "Python 3 is not installed. On Ubuntu/Debian run:  sudo apt install python3 python3-venv python3-pip"
  exit 1
fi

# Private environment next to the app (avoids the 'externally-managed-environment' pip error)
if [ ! -d ".venv" ]; then
  echo "First start: creating a private Python environment..."
  python3 -m venv .venv || { echo "Could not create the environment. Try:  sudo apt install python3-venv"; exit 1; }
fi

source .venv/bin/activate
echo "Checking required packages (internet needed the first time)..."
python -m pip install --quiet -r requirements.txt || { echo "Package installation failed. Check your internet connection."; exit 1; }

echo "Starting the simulator. Your browser should open; if not, open the Local URL shown below."
python -m streamlit run app.py
