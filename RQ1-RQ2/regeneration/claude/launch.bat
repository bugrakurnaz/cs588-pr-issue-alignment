@echo off
rem Windows.  launch.bat           does the next possible steps
rem           launch.bat COMMAND   runs one command of src.runner, for example: launch.bat status
rem           launch.bat test      runs the offline tests
rem In PowerShell, type .\launch.bat
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "RUNNER_COMMAND=.\launch.bat"
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" goto install
py -3.13 -m venv .venv >nul 2>&1
if exist "%PY%" goto install
py -3.12 -m venv .venv >nul 2>&1
if exist "%PY%" goto install
python -c "import sys; sys.exit(sys.version_info < (3, 12))" >nul 2>&1
if errorlevel 1 goto nopython
python -m venv .venv
if exist "%PY%" goto install
:nopython
echo Python 3.12 or newer is needed. Install it from https://www.python.org/downloads/ and start again.
exit /b 1
:install
fc /b requirements.txt .venv\installed.txt >nul 2>&1
if not errorlevel 1 goto start
"%PY%" -m pip install --quiet --disable-pip-version-check --require-hashes --only-binary :all: -r requirements.txt
if errorlevel 1 exit /b 1
copy /y requirements.txt .venv\installed.txt >nul
:start
if "%~1"=="" goto next
if /i "%~1"=="test" goto test
"%PY%" -m src.runner %*
exit /b %errorlevel%
:next
"%PY%" -m src.runner next
exit /b %errorlevel%
:test
"%PY%" -m pytest -q
exit /b %errorlevel%
