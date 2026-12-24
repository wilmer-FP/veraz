@echo off
cd /d "%~dp0"
title Veraz
if not exist .venv\Scripts\veraz.exe (
    echo Veraz no esta instalado todavia. Ejecuta primero instalar.bat
    pause
    exit /b 1
)
.venv\Scripts\veraz.exe open
if errorlevel 1 pause
