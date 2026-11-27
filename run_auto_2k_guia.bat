@echo off
title SUPER METATRADER5 PRO - BOT AUTONOMO PROP FIRM (0.50%% LIVE)
cd /d "%~dp0"
echo ============================================================================
echo   INICIANDO SUPER METATRADER5 PRO - PROP FIRM 11+7 AGENTES (0.50%% LIVE)
echo ============================================================================
.\.venv\Scripts\python.exe main.py --auto-pct 0.50
pause

