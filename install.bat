@echo off
chcp 65001 >nul
title Установка W1x CLI

echo ===================================================
echo   Установка W1x CLI — Терминального ИИ для Ollama
echo ===================================================
echo.

set "PY_BIN="
if exist "%~dp0.venv\Scripts\python.exe" (
    set "PY_BIN=%~dp0.venv\Scripts\python.exe"
) else (
    where python >nul 2>&1
    if %errorlevel% neq 0 (
        echo [ОШИБКА] Python не найден! Установите Python 3.10+ с галочкой "Add Python to PATH".
        pause
        exit /b 1
    )
    set "PY_BIN=python"
)

echo [1/2] Обновление pip...
"%PY_BIN%" -m pip install --upgrade pip
if %errorlevel% neq 0 (
    echo [ПРЕДУПРЕЖДЕНИЕ] Не удалось обновить pip, продолжаю с текущей версией...
)

echo [2/2] Установка пакета и зависимостей...
"%PY_BIN%" -m pip install -e "%~dp0."
if %errorlevel% neq 0 (
    echo [ОШИБКА] Не удалось установить пакет w1x-cli!
    pause
    exit /b 1
)

echo.
echo ===================================================
echo   ✓ Установка успешно завершена!
echo   Теперь вы можете запускать чат командой: w1x
echo ===================================================
echo.
pause
