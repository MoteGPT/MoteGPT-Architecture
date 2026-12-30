@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "MOTE_ENTRY=%~dp0tools\mote_launcher.py"
if defined MOTE_PYTHON goto explicit
if exist "%~dp0.mote\venv\Scripts\python.exe" goto localvenv
where py.exe >nul 2>nul || goto pathpython
py -3.11 -I -c "import sys;sys.exit(0 if sys.maxsize>2**32 else 1)" >nul 2>nul && goto py311
py -3.12 -I -c "import sys;sys.exit(0 if sys.maxsize>2**32 else 1)" >nul 2>nul && goto py312
:pathpython
where python.exe >nul 2>nul || goto missing
python.exe -I -c "import sys;sys.exit(0 if sys.version_info[:2] in ((3,11),(3,12)) and sys.maxsize>2**32 else 1)" >nul 2>nul || goto missing
python.exe -I -B -u "%MOTE_ENTRY%" %*
exit /b %errorlevel%
:py311
py -3.11 -I -B -u "%MOTE_ENTRY%" %*
exit /b %errorlevel%
:py312
py -3.12 -I -B -u "%MOTE_ENTRY%" %*
exit /b %errorlevel%
:localvenv
"%~dp0.mote\venv\Scripts\python.exe" -I -B -u "%MOTE_ENTRY%" %*
exit /b %errorlevel%
:explicit
if not exist "%MOTE_PYTHON%" goto missing
"%MOTE_PYTHON%" -I -B -u "%MOTE_ENTRY%" %*
exit /b %errorlevel%
:missing
echo [BLOCKED] Install 64-bit Python 3.11 or 3.12, or set MOTE_PYTHON to its python.exe. 1>&2
exit /b 2
