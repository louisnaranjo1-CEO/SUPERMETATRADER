@echo off
title FOR TRADING MT5 - SUPER METATRADER5 PRO (15K - 0.50% Prop Firm)
chcp 65001 >nul
cd /d "%~dp0"

echo ===================================================
echo   FOR TRADING MT5 - SUPER METATRADER5 PRO (15K)
echo ===================================================

set "FT_EXE=C:\Program Files\For Traders MetaTrader 5\terminal64.exe"

:: 1. Verificar si la instancia especifica de For Traders MT5 esta abierta
powershell -NoProfile -Command "$p = Get-Process terminal64 -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq '%FT_EXE%' }; if ($p) { exit 0 } else { exit 1 }"
if "%ERRORLEVEL%"=="0" (
    echo [OK] Terminal For Traders MetaTrader 5 ya esta en ejecucion.
) else (
    echo [INFO] Abriendo For Traders MetaTrader 5...
    if exist "%FT_EXE%" (
        start "" "%FT_EXE%"
        timeout /t 5 /nobreak >nul
    ) else (
        echo [WARN] No se encontro "%FT_EXE%". Intentando terminal por defecto...
        start "" terminal64.exe 2>nul
        timeout /t 4 /nobreak >nul
    )
)

:: 2. Iniciar Piloto Autonomo con los 11 Agentes (espera automaticamente la ventana horaria si esta fuera de sesion)
echo [INFO] Activando los 11 Agentes (Prop Firm 0.50%% - BE+ - Espera horaria)...
echo ===================================================

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" main.py --auto-pct 0.50
) else (
    python main.py --auto-pct 0.50
)

pause
