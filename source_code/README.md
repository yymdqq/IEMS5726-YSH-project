# Training, prediction and export

Use Python 3.11 and run commands from the project root, above application and source_code.

Install dependencies: python -m pip install -r source_code/requirements.txt

Training: python source_code/train.py --data-dir ./SMSSpamCollection --models both --epochs 15 --batch-size 64 --device cpu --target-fpr 0.01

Prediction: python source_code/predict.py --run-dir ./outputs/run_20261128_211425_5956 --interactive

Export fitted parameters: python source_code/export_web.py --run-dir ./outputs/run_20261128_211425_5956 --output-dir ./application/assets --source-kind local

Each training run creates a new outputs/run_* directory. The default data path is project-relative. Threshold selection uses calibration data, separately from final evaluation.

Regression checks: python -m unittest discover -s source_code/tests -v

Exported application/assets contains learned parameters and must be excluded from the submitted code ZIP. Use a separate model download link.

The English localization changes presentation only. It does not retrain models or alter evaluation records.
