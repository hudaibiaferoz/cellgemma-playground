@echo off
REM Double-click to start the CellGemma Explorer (after the one-time setup in README.txt)
call venv\Scripts\activate.bat
if "%HF_TOKEN%"=="" echo Tip: you can also paste your token in the app.
python app.py
pause
