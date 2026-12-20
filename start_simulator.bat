@echo off
cd /d "%~dp0"
echo Installing required packages (first time only, needs internet)...
python -m pip install -r requirements.txt
echo Starting the simulator. A browser window will open.
python -m streamlit run app.py
pause
