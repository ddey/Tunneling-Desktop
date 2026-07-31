@echo off
REM ====================================================================
REM  Quantum Tunnelling Experiment - DESKTOP VERSION (student launcher)
REM  Opens one plot window with three sliders.
REM  Needs only numpy and matplotlib.  Close the window to finish.
REM ====================================================================
title Quantum Tunnelling Experiment
cd /d "%~dp0"

set "PY="
if exist "%USERPROFILE%\anaconda3\python.exe"      set "PY=%USERPROFILE%\anaconda3\python.exe"
if exist "%USERPROFILE%\miniconda3\python.exe"     set "PY=%USERPROFILE%\miniconda3\python.exe"
if exist "C:\ProgramData\Anaconda3\python.exe"     set "PY=C:\ProgramData\Anaconda3\python.exe"
if exist "C:\Anaconda3\python.exe"                 set "PY=C:\Anaconda3\python.exe"
if exist "C:\Users\Public\Anaconda3\python.exe"    set "PY=C:\Users\Public\Anaconda3\python.exe"

if not defined PY (
    echo.
    echo  Could not find Anaconda's python.exe in the usual places.
    echo  Open Anaconda Prompt, type   where python
    echo  then edit this file and set PY to that full path.
    echo.
    pause
    exit /b 1
)

echo.
echo  Using: %PY%
echo.
"%PY%" "tunneling_app.py"

echo.
echo  The experiment has closed.
pause
