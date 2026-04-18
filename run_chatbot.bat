@echo off
cd /d "%~dp0"

call "..\..\sklearn-env\Scripts\activate.bat"

python chatbot.py

pause