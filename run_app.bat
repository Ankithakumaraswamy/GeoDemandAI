@echo off
REM Launch GeoDemand AI using the "geodemand" conda environment
REM (Python 3.11 + scikit-learn 1.2.2, needed to load geodemand_model.pkl).
cd /d "%~dp0"

set "PY=%USERPROFILE%\anaconda3\envs\geodemand\python.exe"

if not exist "%PY%" (
    echo Creating the geodemand environment - first run only, takes a few minutes...
    call "%USERPROFILE%\anaconda3\Scripts\conda.exe" create -y -n geodemand python=3.11 scikit-learn=1.2.2 "numpy<2" pandas
    "%PY%" -m pip install -r requirements.txt
)

REM Headless mode skips Streamlit's first-run email prompt; open the browser ourselves.
start "" cmd /c "timeout /t 6 >nul & start http://localhost:8501"
"%PY%" -m streamlit run app.py --server.headless true --browser.gatherUsageStats false
pause
