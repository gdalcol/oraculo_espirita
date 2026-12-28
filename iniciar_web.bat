@echo off
cd /d "%~dp0"
echo Iniciando Oraculo Espirita em http://127.0.0.1:8000 ...
echo (Aguarde ~20s na primeira carga do modelo E5 e ChromaDB)
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
pause
