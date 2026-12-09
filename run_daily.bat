@echo off
set TF_CPP_MIN_LOG_LEVEL=3
set HF_HUB_DISABLE_PROGRESS_BARS=1
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
cd /d C:\Users\ashok\Downloads\stock-mlops
for %%T in (AAPL TSLA MSFT) do (
  python -m src.pipeline --ticker %%T >> logs\daily.log 2>&1
  python -c "from src.predict import predict; print(predict('%%T'))" >> logs\daily.log 2>&1
  python -m src.monitor %%T >> logs\daily.log 2>&1
)