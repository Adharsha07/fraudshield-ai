# FraudShield AI
A zero-new-spending local fraud detection portfolio prototype. Synthetic data only; not validated for financial decisions.

## Quick start
Python 3.11 recommended. Create and activate a virtual environment, then:
```sh
pip install -r requirements.txt
python train.py
python -m pytest -q
python -m uvicorn app:create_app --factory --host 127.0.0.1 --port 8000
```
In separate activated terminals run `python simulate.py` and `streamlit run dashboard.py --server.address 127.0.0.1`.
API docs: http://127.0.0.1:8000/docs. Dashboard: http://localhost:8501.

## Design
Seeded synthetic data, sequential train/validation/test split, logistic regression, validation-only F1 threshold selection, held-out average precision, precision and recall. Explanations are standardized feature contributions to log odds, not SHAP values. SQLite stores simulated events. No credentials or external services.

## Roadmap
Add public dataset adapters, temporal feature generation, XGBoost, SHAP, Isolation Forest, MLflow, drift monitoring, delayed-label evaluation, Docker and load tests. Do not treat synthetic metrics as real-world performance.

## GitHub deployment
Push to a public repository. CI runs on push and pull request. In Settings > Pages select Deploy from a branch, main, /docs. The page is static; the API and dashboard run locally. No paid runners or cloud services.
