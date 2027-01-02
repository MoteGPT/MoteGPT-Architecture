@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
if not defined MOTE_PYTHON set "MOTE_PYTHON=python.exe"
"%MOTE_PYTHON%" -B -X utf8 -m foundation %*
set "rc=%errorlevel%"
popd
exit /b %rc%
