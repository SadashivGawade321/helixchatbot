@echo off
echo ===================================================
echo Pushing Helix Medical AI to GitHub...
echo ===================================================
cd %~dp0
git remote add origin https://github.com/SadashivGawade321/ollma.git
git branch -M main
git push -u origin main
echo.
echo.
echo ===================================================
echo If a browser window opened, please sign in to GitHub!
echo If you see "Branch main set up to track...", it worked!
echo ===================================================
pause
