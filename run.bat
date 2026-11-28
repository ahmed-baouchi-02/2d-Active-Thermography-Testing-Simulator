@echo off
cd /d "%~dp0"

call "%USERPROFILE%\anaconda3\Scripts\activate.bat" base

python main_program.py

echo.
echo Execution finished.
pause