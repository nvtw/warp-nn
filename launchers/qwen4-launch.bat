@echo off
setlocal
cd /d "%~dp0.."
if /i "%~1"=="agent" (
    wsl.exe bash ./launchers/Qwen4-Coding-Agent-with-Images.sh
) else if /i "%~1"=="agent-gui" (
    wsl.exe bash ./launchers/Qwen4-Desktop-Coding-Agent.sh
) else (
    if not defined WARP_NN_QWEN4_PYTHON (
        if exist ".venv\Scripts\python.exe" (
            set "WARP_NN_QWEN4_PYTHON=.venv\Scripts\python.exe"
        ) else (
            set "WARP_NN_QWEN4_PYTHON=python"
        )
    )
    call :start_chat "%~1"
)
set "status=%errorlevel%"
if not "%status%"=="0" pause
exit /b %status%

:start_chat
"%WARP_NN_QWEN4_PYTHON%" -u "%~dp0launch-qwen4.py" "%~1"
exit /b %errorlevel%
