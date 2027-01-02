@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
call Foundation.cmd choose
set "rc=%errorlevel%"
if not "%rc%"=="0" pause
popd
exit /b %rc%
