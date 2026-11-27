@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
echo ======================================================================
echo    INICIANDO MODO CENTINELA AUTOMATIZADO (PILOTO AUTOMATICO MT5)
echo    Horario Local: Venezuela (UTC-4) - Killzones Londres / NY / Tokio
echo ======================================================================
echo Presiona Ctrl + C en cualquier momento para volver o detener.
echo.
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" main.py --sentinel %*
) else (
    python main.py --sentinel %*
)

