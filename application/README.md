# SMS Shield - English Streamlit Application

The submission ZIP contains only application and source_code. Learned weights, raw data, outputs and virtual environments are excluded.

Extract the code ZIP and SMS_Shield_Runtime_Artifacts_EN.zip into the SAME project directory. The resulting application, source_code, outputs and SMSSpamCollection entries must be siblings. The runtime archive preserves the actual Windows run run_20261128_211425_5956, including its models and evaluation records.

Keep your existing .venv. From the project root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\application\requirements.txt
.\.venv\Scripts\python.exe .\application\app.py
```

Open http://localhost:8501 if the browser does not open automatically. Keep the terminal running. Alternatively, change directory to application and run ../.venv/Scripts/python.exe -m streamlit run streamlit_app.py.

The app automatically loads outputs/latest.json. SMS_RUN_DIR can explicitly select a complete run. No retraining is needed. The submission package contains no demonstration weights. Without runtime files, the app displays installation instructions in English.

All application-authored interface text is English: navigation, forms, validation, loading states, predictions, plots, tables, downloads, methods and provenance. User messages and original experimental data are preserved, not translated.

Submit the code ZIP as source; provide a separate accessible download link for the runtime archive in MODEL_LINKS.md. Never reinsert learned weights into the submitted source ZIP.

Public reference demonstration: https://sms-shield-lzc-2026.zhichenliu818.chatgpt.site
It uses separately trained reference models; the runtime archive contains the actual Windows experiment. The English update does not change model parameters, thresholds, training splits or evaluation metrics.

Dataset: UCI SMS Spam Collection, Almeida and Hidalgo (2011), CC BY 4.0, https://doi.org/10.24432/C5CC84.
