@echo off
setlocal
cd /d "%~dp0"
title Drumbeat M0 - Gesture Mode

rem ASCII-only on purpose: cmd.exe reads .bat with the active OEM codepage.
rem Any non-ASCII byte here can shift line offsets and produce garbage commands.

rem Pick the FIRST interpreter that can actually import the gesture stack.
rem Existence alone is not enough: the repo .venv may hold only the keyboard
rem deps (pygame/numpy) while a parent .venv holds cv2/mediapipe. Probing the
rem imports lets a half-provisioned venv fall through to a working one.
set "PY="
set "SEEN="
call :probe "%~dp0.venv\Scripts\python.exe"
if not defined PY call :probe "%~dp0drumbeat-m0\.venv\Scripts\python.exe"
if not defined PY call :probe "%~dp0..\.venv\Scripts\python.exe"
if not defined PY call :probe "%~dp0..\..\.venv\Scripts\python.exe"
if not defined PY if defined SEEN goto NODEP
if not defined PY goto NOPY

echo [1/3] python : %PY%
echo [2/3] camera model : drumbeat-m0\models\hand_landmarker.task
if not exist "%~dp0drumbeat-m0\models\hand_landmarker.task" echo         [WARN] model missing, gesture mode will fail to start

echo [3/3] launching gesture mode ...
echo.
echo   right hand right  = walk right
echo   left  hand left   = walk left
echo   hands back center = stop
echo   both up  = jump        both down = crouch
echo   one fist = attack      both fists = finisher
echo   in game: F1 diag  F4 beat hint  F5 toggle gesture  F6 recenter
echo.
cd /d "%~dp0drumbeat-m0"
"%PY%" run.py --pose
set "CODE=%ERRORLEVEL%"
if not "%CODE%"=="0" goto FAILED
exit /b 0

:probe
if defined PY goto :eof
if not exist "%~1" goto :eof
set "SEEN=1"
"%~1" -c "import pygame, cv2, mediapipe" >nul 2>&1
if errorlevel 1 goto :eof
set "PY=%~1"
goto :eof

:NOPY
echo.
echo [ERROR] no python.exe found. Expected one of:
echo     .venv\Scripts\python.exe
echo     drumbeat-m0\.venv\Scripts\python.exe
echo     ..\.venv\Scripts\python.exe
echo.
echo Fix:
echo     python -m venv .venv
echo     .venv\Scripts\python.exe -m pip install -r requirements.txt
echo     .venv\Scripts\python.exe -m pip install -r requirements-pose.txt
echo.
pause
exit /b 1

:NODEP
echo.
echo [ERROR] a python.exe was found, but none can import pygame + cv2 + mediapipe.
echo.
echo Fix (use the same interpreter for both files):
echo     .venv\Scripts\python.exe -m pip install -r requirements.txt
echo     .venv\Scripts\python.exe -m pip install -r requirements-pose.txt
echo.
pause
exit /b 1

:FAILED
echo.
echo [FAILED] exit code %CODE%
echo See drumbeat-m0\crash.log for details.
echo.
pause
exit /b %CODE%
