@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title Drumbeat M0 Launcher

rem ASCII-only on purpose: cmd.exe reads .bat with the active OEM codepage.
rem Any non-ASCII byte here can shift line offsets and produce garbage commands.
rem (The file NAME may be non-ASCII; only the contents must stay ASCII.)

rem ---------------------------------------------------------------- args
rem   start.bat            -> interactive menu
rem   start.bat pose       -> gesture mode, no menu
rem   start.bat key        -> keyboard mode, no menu
rem   start.bat check      -> environment self-check only, no launch
set "MODE=%~1"
if not defined MODE goto MENU
if /i "%MODE%"=="pose"  goto POSE
if /i "%MODE%"=="gesture" goto POSE
if /i "%MODE%"=="key"   goto KEY
if /i "%MODE%"=="check" goto CHECK
echo [ERROR] unknown mode "%MODE%". Use: pose | key | check
exit /b 2

rem ---------------------------------------------------------------- menu
:MENU
echo.
echo   ================================
echo     Drumbeat M0  -  launcher
echo   ================================
echo.
echo     [1]  keyboard mode   (no camera)
echo     [2]  gesture mode    (camera + hand tracking)
echo     [3]  environment check only
echo     [Q]  quit
echo.
set "MODE="
set /p "MODE=  choose [1/2/3/Q] (default 2): "
if not defined MODE set "MODE=2"
if /i "%MODE%"=="1" goto KEY
if /i "%MODE%"=="2" goto POSE
if /i "%MODE%"=="3" goto CHECK
if /i "%MODE%"=="q" exit /b 0
echo   invalid choice.
goto MENU

rem ---------------------------------------------------------------- probe
:probe
if defined PY goto :eof
if not exist "%~1" goto :eof
set "SEEN=1"
"%~1" -c "import pygame, cv2, mediapipe" >nul 2>&1
if errorlevel 1 goto :eof
set "PY=%~1"
goto :eof

:probe_key
if defined PYK goto :eof
if not exist "%~1" goto :eof
set "SEENK=1"
"%~1" -c "import pygame, numpy" >nul 2>&1
if errorlevel 1 goto :eof
set "PYK=%~1"
goto :eof

:find_all
set "PY="
set "PYK="
set "SEEN="
set "SEENK="
call :probe     "%~dp0.venv\Scripts\python.exe"
call :probe     "%~dp0drumbeat-m0\.venv\Scripts\python.exe"
call :probe     "%~dp0..\.venv\Scripts\python.exe"
call :probe     "%~dp0..\..\.venv\Scripts\python.exe"
call :probe_key "%~dp0.venv\Scripts\python.exe"
call :probe_key "%~dp0drumbeat-m0\.venv\Scripts\python.exe"
call :probe_key "%~dp0..\.venv\Scripts\python.exe"
call :probe_key "%~dp0..\..\.venv\Scripts\python.exe"
goto :eof

rem ---------------------------------------------------------------- check
:CHECK
call :find_all
echo.
echo   ---- environment check ----
echo.
if defined PYK (
  echo   [OK]   keyboard interpreter : %PYK%
) else (
  echo   [FAIL] keyboard interpreter : none can import pygame + numpy
)
if defined PY (
  echo   [OK]   gesture interpreter  : %PY%
) else (
  echo   [FAIL] gesture interpreter  : none can import pygame + cv2 + mediapipe
)
if not defined PYK if not defined SEENK echo          no python.exe found at all
if not defined PY if defined SEEN echo          a python.exe exists but lacks cv2 / mediapipe

if exist "%~dp0drumbeat-m0\models\hand_landmarker.task" (
  echo   [OK]   hand model           : drumbeat-m0\models\hand_landmarker.task
) else (
  echo   [FAIL] hand model missing   : drumbeat-m0\models\hand_landmarker.task
)
if exist "%~dp0drumbeat-m0\drumbeat\data\gesture_params.json" (
  echo   [OK]   gesture params       : drumbeat-m0\drumbeat\data\gesture_params.json
) else (
  echo   [WARN] gesture params missing, defaults will be used
)
if exist "%~dp0requirements.txt" (
  echo   [OK]   requirements.txt     : present
) else (
  echo   [WARN] requirements.txt     : missing
)
echo.
echo   ---- camera probe ----
echo.
if defined PY (
  "%PY%" -c "import cv2,sys; c=cv2.VideoCapture(0,cv2.CAP_DSHOW); ok=c.isOpened(); c.release(); print('  [OK]   camera index 0 opened' if ok else '  [FAIL] camera index 0 cannot be opened (in use / no device / blocked)'); sys.exit(0 if ok else 1)"
  if errorlevel 1 echo          close other apps using the camera, or change camera_index in gesture_params.json
) else (
  echo   skipped: no gesture interpreter.
)
echo.
if "%MODE%"=="check" exit /b 0
echo   Press any key to return to the menu . . .
pause >nul
goto MENU

rem ---------------------------------------------------------------- keyboard
:KEY
call :find_all
if not defined PYK if defined SEENK goto NODEP_KEY
if not defined PYK goto NOPY
echo.
echo   python : %PYK%
echo   mode   : keyboard
echo.
cd /d "%~dp0drumbeat-m0"
"%PYK%" run.py
set "CODE=%ERRORLEVEL%"
if not "%CODE%"=="0" goto FAILED
exit /b 0

rem ---------------------------------------------------------------- gesture
:POSE
call :find_all
if not defined PY if defined SEEN goto NODEP_POSE
if not defined PY goto NOPY
echo.
echo   python : %PY%
echo   model  : drumbeat-m0\models\hand_landmarker.task
if not exist "%~dp0drumbeat-m0\models\hand_landmarker.task" echo   [WARN] model missing - gesture mode will fail to start
echo   params : drumbeat-m0\drumbeat\data\gesture_params.json
echo.
echo   Gesture map:
echo     right hand right  = walk right
echo     left  hand left   = walk left
echo     hands back center = stop
echo     both hands up     = jump
echo     both hands down   = crouch (hold)
echo     one fist          = attack
echo     both fists        = finisher
echo.
echo   In game: F1 diag   F4 beat hint   F5 toggle gesture   F6 recenter
echo   Startup takes about 6-10 s while the camera and model warm up.
echo   Keyboard still works while gesture input is warming up.
echo.
cd /d "%~dp0drumbeat-m0"
"%PY%" run.py --pose
set "CODE=%ERRORLEVEL%"
if not "%CODE%"=="0" goto FAILED
exit /b 0

rem ---------------------------------------------------------------- errors
:NOPY
echo.
echo   [ERROR] no python.exe found. Expected one of:
echo       .venv\Scripts\python.exe
echo       drumbeat-m0\.venv\Scripts\python.exe
echo       ..\.venv\Scripts\python.exe
echo.
echo   Fix:
echo       python -m venv .venv
echo       .venv\Scripts\python.exe -m pip install -r requirements.txt
echo.
pause
exit /b 1

:NODEP_KEY
echo.
echo   [ERROR] a python.exe was found, but none can import pygame + numpy.
echo.
echo   Fix:
echo       .venv\Scripts\python.exe -m pip install -r requirements.txt
echo.
pause
exit /b 1

:NODEP_POSE
echo.
echo   [ERROR] a python.exe was found, but none can import pygame + cv2 + mediapipe.
echo.
echo   Fix (install both files with the SAME interpreter):
echo       .venv\Scripts\python.exe -m pip install -r requirements.txt
echo       .venv\Scripts\python.exe -m pip install -r requirements-pose.txt
echo.
pause
exit /b 1

:FAILED
echo.
echo   [FAILED] exit code %CODE%
echo   See drumbeat-m0\crash.log for details.
echo.
pause
exit /b %CODE%
