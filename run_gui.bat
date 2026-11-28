@echo off
cd /d "%~dp0"

call "%USERPROFILE%\anaconda3\Scripts\activate.bat" base

python setup_gui.py
if errorlevel 1 (
    echo Setup cancelled by user.
    pause
    exit /b
)

echo.
echo Starting simulation with generated inputs.txt...
findstr /v "^#" inputs.txt | python main_program.py

echo.
echo Execution finished.
pause