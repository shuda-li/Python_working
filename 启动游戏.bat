@echo off
setlocal
cd /d "%~dp0"
title Drumbeat M0

rem ASCII-only on purpose: cmd.exe reads .bat with the active OEM codepage.
rem Any non-ASCII byte here can shift line offsets and produce garbage commands.

rem Pick the FIRST interpreter that can actually import the keyboard-mode stack,
rem so a half-provisioned venv falls through to a working one.
set "PY="
set "SEEN="
call :probe "%~dp0.venv\Scripts\python.exe"
if not defined PY call :probe "%~dp0drumbeat-m0\.venv\Scripts\python.exe"
if not defined PY call :probe "%~dp0..\.venv\Scripts\python.exe"
if not defined PY call :probe "%~dp0..\..\.venv\Scripts\python.exe"
if not defined PY if defined SEEN goto NODEP
if not defined PY goto NOPY

echo [1/2] python : %PY%
echo [2/2] launching game ...
cd /d "%~dp0drumbeat-m0"
"%PY%" run.py
set "CODE=%ERRORLEVEL%"
if not "%CODE%"=="0" goto FAILED
exit /b 0

:probe
if defined PY goto :eof
if not exist "%~1" goto :eof
set "SEEN=1"
"%~1" -c "import pygame, numpy" >nul 2>&1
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
echo.
pause
exit /b 1

:NODEP
echo.
echo [ERROR] a python.exe was found, but none can import pygame + numpy.
echo.
echo Fix:
echo     .venv\Scripts\python.exe -m pip install -r requirements.txt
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
