@echo off
title iRoopDeepFaceCam (face) + Voice Fish (voz)
cd /d "%~dp0"

set VOICE_ID=8e9d32c3c4a2440fa83047c9bc84b461
set MIC=11
set OUT=15

set "PICKED="
for /f "delims=" %%i in ('venv\Scripts\python.exe voice_fish.py --pick-voice') do set "PICKED=%%i"
if defined PICKED set "VOICE_ID=%PICKED%"

echo [1/2] Iniciando FACE CAM (janela do rosto)...
start "iRoop-FACE" cmd /k venv\Scripts\python.exe run.py --execution-provider cuda --execution-threads 5

timeout /t 3 /nobreak >nul

echo [2/2] Iniciando VOZ (mic -^> Fish Audio voz %VOICE_ID% -^> fone)...
start "iRoop-VOICE" cmd /k venv\Scripts\python.exe voice_fish.py --input %MIC% --output %OUT% --voice %VOICE_ID%

echo.
echo Os dois estao rodando em janelas separadas:
echo  - iRoop-FACE  = facecam (escolha foto+webcam e clique LIVE)
echo  - iRoop-VOICE = sua fala sai com a voz escolhida nos fones (15)
echo    ...pra usar em call/OBS: mude OUT no inicio deste .bat para o Voicemeeter Input
echo Ctrl+C na janela iRoop-VOICE para parar a voz.
echo Esta janela pode ser fechada.
