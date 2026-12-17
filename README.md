# FraudShield AI
A zero-new-spending local fraud detection portfolio prototype. Synthetic data only; not validated for financial decisions.

## Architecture and flow

### Architecture diagram
This shows the parts of the project and how data moves between them, from the offline training script to the local scoring service, the SQLite event store and the dashboard.

```mermaid
flowchart TB
    subgraph Inputs["Inputs"]
        direction LR
        GEN["generate()<br/>fraudshield/data.py"]
        SIM["simulate.py<br/>httpx client, seed 99"]
    end

    subgraph Training["Offline training: train.py"]
        FEAT["to_features()<br/>8 model features"]
        SPLIT["sequential_split()<br/>60 / 20 / 20 by row order"]
        FIT["StandardScaler + LogisticRegression<br/>train_model() in model.py"]
        THR["select_threshold()<br/>best F1 on validation only"]
    end

    subgraph Artifacts["Saved artifacts"]
        direction LR
        MODEL[("artifacts/model.joblib")]
        METRICS[("artifacts/metrics.json")]
    end

    subgraph Service["Scoring service: app.py"]
        API["FastAPI create_app()<br/>POST /score"]
        VAL["pydantic Transaction<br/>range checks"]
        SCORE["score_frame() and explain()<br/>model.py"]
        READ["GET /events, /stats, /health"]
    end

    subgraph Storage["Storage: fraudshield/db.py"]
        DB[("SQLite data/events.db<br/>events table")]
    end

    subgraph Outputs["Outputs"]
        direction LR
        RESP["ScoreResponse JSON<br/>score, flagged, top 3 reasons"]
        DASH["Streamlit dashboard.py"]
    end

    subgraph Checks["Checks"]
        direction LR
        CI["GitHub Actions<br/>ci.yml"]
        TESTS["pytest<br/>tests/test_pipeline.py"]
    end

    GEN -- "20,000 rows, seed 7" --> FEAT
    FEAT --> SPLIT
    SPLIT --> FIT
    FIT --> THR
    THR -- "save()" --> MODEL
    THR -- "test split metrics" --> METRICS
    GEN -- "200 rows" --> SIM
    SIM -- "POST /score" --> API
    API --> VAL
    VAL --> SCORE
    MODEL -- "loaded on first request" --> SCORE
    SCORE -- "insert_event()" --> DB
    SCORE --> RESP
    DB -- "recent_events() and stats()" --> READ
    DB -- "reads the same file" --> DASH
    CI -. "python train.py" .-> FIT
    CI -. "python -m pytest" .-> TESTS
    TESTS -. "TestClient" .-> API
```

The top half runs once: `train.py` generates seeded synthetic transactions, turns them into features, splits them by row order, fits a scaled logistic regression and picks the alert threshold on the validation rows, then saves the model bundle and the held-out test metrics. The bottom half is the local loop: `simulate.py` (or any HTTP client) posts transactions to the FastAPI service, which validates, scores and explains each one and writes it to SQLite. The Streamlit dashboard reads that SQLite file directly rather than calling the API, so both must point at the same database path (`data/events.db` unless `FRAUDSHIELD_DB` is set).

### Step-by-step flow
This follows one full run, from training the model to one scored transaction showing up on the dashboard.

```mermaid
flowchart TD
    S(["Start: python train.py"])
    A["Generate 20,000 synthetic rows<br/>seed 7, about 3 percent fraud"]
    B["Build features and split by row order<br/>train 60, validation 20, test 20"]
    C["Fit StandardScaler and LogisticRegression<br/>class_weight balanced"]
    D["Pick threshold with the best F1<br/>on the validation split"]
    E["Score the test split and save<br/>model.joblib and metrics.json"]
    F["Start the API with uvicorn<br/>simulate.py or curl sends POST /score"]
    V{"Input passes the<br/>Transaction range checks?"}
    R422(["End: 422 invalid input"])
    M{"model.joblib exists?"}
    R503(["End: 503 Model not trained yet"])
    G["Load the bundle once and keep it in memory"]
    H["score_frame() gives the fraud probability<br/>explain() gives the top 3 reasons"]
    T{"Score at or above<br/>the saved threshold?"}
    Y["flagged = true"]
    N["flagged = false"]
    I["insert_event() writes the row<br/>to the events table"]
    O(["End: ScoreResponse returned<br/>dashboard shows it after Refresh"])

    S --> A --> B --> C --> D --> E --> F --> V
    V -- "no" --> R422
    V -- "yes" --> M
    M -- "no" --> R503
    M -- "yes" --> G --> H --> T
    T -- "yes" --> Y --> I
    T -- "no" --> N --> I
    I --> O
```

There are three decision points. A request that breaks the pydantic range checks (for example `hour` outside 0 to 23) is rejected with a 422 before any scoring. If `artifacts/model.joblib` is missing the service answers 503 instead of guessing; after the first successful load the bundle stays cached. The flag itself is a single comparison of the score with the threshold that training picked on the validation split, and every scored transaction is stored, flagged or not.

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
