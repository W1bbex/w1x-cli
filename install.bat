@echo off
setlocal
chcp 65001 >nul
title Установка W1x CLI

echo ===================================================
echo   Установка W1x CLI — Терминального ИИ для Ollama
echo ===================================================
echo.

set "PY_BIN="
set "USED_VENV=0"
if exist "%~dp0.venv\Scripts\python.exe" (
    set "PY_BIN=%~dp0.venv\Scripts\python.exe"
    set "USED_VENV=1"
    goto :py_found
)
where python >nul 2>&1
if errorlevel 1 (
    echo [ОШИБКА] Python не найден! Установите Python 3.10+ с галочкой "Add Python to PATH".
    pause
    exit /b 1
)
set "PY_BIN=python"

:py_found

echo [1/2] Обновление pip...
"%PY_BIN%" -m pip install --upgrade pip
if errorlevel 1 (
    echo [ПРЕДУПРЕЖДЕНИЕ] Не удалось обновить pip, продолжаю с текущей версией...
)

echo [2/2] Установка пакета и зависимостей...
"%PY_BIN%" -m pip install -e "%~dp0."
if errorlevel 1 (
    echo [ОШИБКА] Не удалось установить пакет w1x-cli!
    pause
    exit /b 1
)

echo.
echo ===================================================
echo   Установка успешно завершена!
if "%USED_VENV%"=="1" (
    echo   Пакет установлен в локальную среду .venv.
    echo   Запуск: .venv\Scripts\w1x.exe  (или после .venv\Scripts\activate: w1x)
) else (
    echo   Теперь вы можете запускать чат командой: w1x
)
echo ===================================================
echo.
pause
