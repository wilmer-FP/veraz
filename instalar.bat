@echo off
setlocal
cd /d "%~dp0"
title Instalar Veraz

set "PATH=%LOCALAPPDATA%\Microsoft\WinGet\Links;%USERPROFILE%\.local\bin;%PATH%"
where uv >nul 2>nul
if errorlevel 1 (
    echo Instalando uv, el gestor de Python...
    winget install --id astral-sh.uv -e --accept-source-agreements --accept-package-agreements
)
where uv >nul 2>nul
if errorlevel 1 (
    echo.
    echo No se encuentra uv. Cierra esta ventana y vuelve a ejecutar instalar.bat.
    goto :failed
)

echo.
echo Creando el entorno de Python...
uv venv --python 3.13 --allow-existing .venv || goto :failed

echo.
echo Instalando dependencias. PyTorch con soporte para GPU ocupa varios GB: puede tardar.
uv pip install --python .venv --torch-backend=auto -e . || goto :failed

echo.
echo Descargando y verificando los modelos, 589 MB...
.venv\Scripts\veraz.exe download || goto :failed

echo.
.venv\Scripts\python.exe -c "import torch; from veraz.priors import best_device as b; print('Se usara:', torch.cuda.get_device_name() if b().type == 'cuda' else 'el procesador (sin GPU)')"
echo.
echo Listo. Abre Veraz con iniciar.bat
pause
exit /b 0

:failed
echo.
echo La instalacion no termino. Revisa el mensaje anterior.
pause
exit /b 1
