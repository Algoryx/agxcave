@echo off
REM Activate venv FIRST (it's self-contained, doesn't need AGX)
call venv\Scripts\activate.bat

REM Then activate AGX environment (preserves venv in PATH)
call "C:\Users\nikia\AppData\Local\Algoryx\AGX-2.41.3.0\setup_env.bat"

REM Optional: Print confirmation
echo.
echo AGX and venv are now active!
echo Python: 
python --version
