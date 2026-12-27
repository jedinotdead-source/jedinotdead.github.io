@echo off
chcp 65001 >nul
cd /d "%~dp0"

if exist "venv\Scripts\python.exe" (
    set "PY=venv\Scripts\python.exe"
) else (
    set "PY=python"
)

echo Запуск веб-сервиса оценки риска метаболического синдрома...
echo После запуска страница автоматически откроется в браузере.
"%PY%" -m streamlit run app.py --server.port 8511
if errorlevel 1 (
    echo.
    echo [Ошибка] Не удалось запустить Streamlit.
    echo Убедитесь, что установлены зависимости: pip install -r requirements.txt
    echo Для офлайн-просмотра без Python просто откройте файл demo.html в браузере.
    pause
)
