@echo off
setlocal

set "SOURCE=%~dp0"
set "DEST=%USERPROFILE%\Desktop\E-Retail-Customer-Segmentation-GitHub"
set "REPO=https://github.com/Rahul29999/E-Retail-Customer-Segmentation-using-K-Means-Clustering.git"

echo [1/4] Checking Git repository...
if not exist "%DEST%\.git" (
    git clone "%REPO%" "%DEST%"
    if errorlevel 1 (
        echo Git clone failed. Check Git installation and repository access.
        pause
        exit /b 1
    )
)

echo [2/4] Copying the production-oriented project files...
robocopy "%SOURCE%" "%DEST%" /E /XD .git .venv venv __pycache__ .pytest_cache /XF *.pyc
if errorlevel 8 (
    echo File copy failed. Check the destination folder permissions.
    pause
    exit /b 1
)

echo [3/4] Committing changes...
git -C "%DEST%" add .
git -C "%DEST%" diff --cached --quiet
if not errorlevel 1 (
    echo No new changes to commit.
) else (
    git -C "%DEST%" commit -m "Upgrade customer segmentation with reproducible RFM KMeans pipeline"
    if errorlevel 1 (
        echo Commit failed.
        pause
        exit /b 1
    )
)

echo [4/4] Pushing to GitHub...
git -C "%DEST%" push origin main
if errorlevel 1 (
    echo Push failed. Complete GitHub browser authentication and run this file again.
    pause
    exit /b 1
)

echo.
echo Upload completed successfully.
echo Repository: https://github.com/Rahul29999/E-Retail-Customer-Segmentation-using-K-Means-Clustering
pause
