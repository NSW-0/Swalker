@echo off
rem Starts the Swalker demo: backend (port 8000), frontend (port 5173) and the phone's camera page
rem (port 5174), each in its own window, then opens the site once the backend answers. Close those
rem three windows to stop it.
rem Double-click it, or run "start.bat" from the repo folder in cmd.

setlocal
cd /d "%~dp0"

rem A .bat file can't have its own icon, so make a "Swalker" shortcut with the duck icon next to
rem this file (a shortcut holds full paths, so each machine makes its own). It is rewritten on every
rem run, so the shortcut follows the folder if it moves and always shows the current icon.
powershell -NoProfile -Command "$s = (New-Object -ComObject WScript.Shell).CreateShortcut('%~dp0Swalker.lnk'); $s.TargetPath = '%~dp0start.bat'; $s.WorkingDirectory = '%~dp0'; $s.IconLocation = '%~dp0frontend\src\assets\swalker_detective.ico,0'; $s.Save()"

if not exist "backend\.venv\Scripts\python.exe" (
    echo The backend's Python environment is missing: backend\.venv
    echo Set it up first, see backend\README.md, "Setup".
    goto :fail
)
if not exist "backend\models\stage2_iter70000.pth" (
    echo The model checkpoint is missing: backend\models\stage2_iter70000.pth
    echo Download it from the Kaggle dataset bbiiggnn/gait-checkpoints, see backend\README.md.
    goto :fail
)
where npm >nul 2>nul
if errorlevel 1 (
    echo npm was not found. Install Node.js, then run this again.
    goto :fail
)
rem qrcode.react is the newest package: without it, node_modules is missing or older than that.
if not exist "frontend\node_modules\qrcode.react" (
    echo Installing the frontend's packages...
    pushd frontend
    call npm install
    if errorlevel 1 (
        popd
        goto :fail
    )
    popd
)

start "Swalker backend" /d "%~dp0backend" cmd /k ".venv\Scripts\python -m uvicorn app.main:create_app --factory --port 8000"
start "Swalker frontend" /d "%~dp0frontend" cmd /k "npm run dev"
rem Windows may ask to let Node.js through the firewall: allow it, or phones can't reach this page.
start "Swalker phone" /d "%~dp0frontend" cmd /k "npm run phone"

rem Loading YOLO and GLTNet takes a while; wait up to about 2 minutes for the backend.
echo Waiting for the backend to load the models...
set /a tries=0
:wait
curl -sf http://localhost:8000/api/health >nul 2>nul
if not errorlevel 1 goto :ready
set /a tries+=1
if %tries% geq 60 (
    echo The backend did not answer after 2 minutes. Look at the "Swalker backend" window for the error.
    goto :fail
)
timeout /t 2 /nobreak >nul
goto :wait

:ready
echo Backend is up. Opening http://localhost:5173
start "" http://localhost:5173
echo Model status: http://localhost:8000/api/health ("modelLoaded" should be true)
endlocal
exit /b 0

:fail
echo.
pause
endlocal
exit /b 1
