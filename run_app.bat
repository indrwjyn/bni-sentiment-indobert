@echo off
cd /d "%~dp0"
echo === Memeriksa dependency Python ===
pip install -r requirements.txt
echo === Menjalankan Aplikasi Web Analisis Sentimen BNI ===
streamlit run app.py
pause
