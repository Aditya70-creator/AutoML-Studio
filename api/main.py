from typing import Any
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.engine.automl import run_automl_pipeline

app = FastAPI(
    title="AutoML Studio API",
    description="Automated Tabular ML Training, Benchmarking & Model Leaderboard Service",
    version="1.0.0",
)


class TrainRequest(BaseModel):
    records: list[dict[str, Any]] = Field(..., description="Tabular dataset rows as JSON objects")
    target_column: str = Field(..., description="Name of the target column to predict")
    task_type: str = Field("auto", description="'auto', 'classification', or 'regression'")
    test_size: float = Field(0.2, ge=0.1, le=0.5, description="Validation split ratio")


@app.get("/health", tags=["System"])
def health_check():
    return {"status": "healthy", "service": "AutoML Studio API", "status_code": 200}


@app.post("/train", tags=["AutoML Engine"])
def train_automl(payload: TrainRequest):
    try:
        df = pd.DataFrame(payload.records)
        result = run_automl_pipeline(
            df=df,
            target_col=payload.target_column,
            task_type=payload.task_type,
            test_size=payload.test_size,
        )
        # Exclude non-serializable sklearn pipeline object from JSON response
        return {k: v for k, v in result.items() if k != "best_pipeline"}
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))