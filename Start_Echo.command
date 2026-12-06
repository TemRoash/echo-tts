#!/bin/bash
set -e

cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"

if [ ! -d "venv" ]; then
    echo "Виртуальное окружение venv не найдено. Начинаю первичную настройку..."

    if ! command -v python3 >/dev/null 2>&1; then
        echo "Ошибка: python3 не найден. Установите Python 3 и повторите попытку."
        exit 1
    fi

    echo "Создание виртуального окружения..."
    python3 -m venv venv

    if [ -f "requirements.txt" ]; then
        echo "Установка зависимостей из requirements.txt..."
        ./venv/bin/python -m pip install -r requirements.txt
    else
        echo "Предупреждение: файл requirements.txt не найден."
    fi
fi

exec ./venv/bin/python main.py
