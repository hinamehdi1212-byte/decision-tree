@echo off
setlocal
cd /d "%~dp0"
py -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
echo.
echo Setup complete. Activate with: .venv\Scripts\activate
echo To use Jupyter, run: python -m ipykernel install --user --name breast-cancer-tree --display-name "Python (Breast Cancer Tree)"
pause
