@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start-rally3d.ps1" %*
set "rally_status=%errorlevel%"
if not "%rally_status%"=="0" pause
exit /b %rally_status%
