@echo off
title Abrir iRoop + Voicemeeter
cd /d "%~dp0"

tasklist /FI "IMAGENAME eq voicemeeter.exe" 2>nul | find /I "voicemeeter" >nul
if errorlevel 1 (
    if exist "C:\Program Files (x86)\VB\Voicemeeter\voicemeeterpro.exe" (
        start "" "C:\Program Files (x86)\VB\Voicemeeter\voicemeeterpro.exe"
    ) else (
        start "" "C:\Program Files (x86)\VB\Voicemeeter\voicemeeter.exe"
    )
    timeout /t 3 /nobreak >nul
)

echo Abrindo iRoopDeepFaceCam...
start "iRoop" cmd /k venv\Scripts\python.exe run.py --execution-provider cuda --execution-threads 5
echo Pronto! Ligue o DEEP VOICE e no Discord escolha o mic "CABLE Output".
timeout /t 4 /nobreak >nul
