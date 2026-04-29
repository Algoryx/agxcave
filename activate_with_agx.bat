@echo off
REM Activate AGX FIRST so its environment variables and DLL paths are available.
call "C:\Users\nikia\AppData\Local\Algoryx\AGX-2.41.3.0\setup_env.bat"

REM Then activate the project venv so python/pip resolve to this workspace.
call venv\Scripts\activate.bat

echo.
echo AGX and venv are now active!
echo Python:
where python
python -c "import sys; print(sys.executable)"
