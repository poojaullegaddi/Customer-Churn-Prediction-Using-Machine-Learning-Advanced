import pandas as pd
from src.modeling import build_preprocessor
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

def test_preprocessor_pipeline_fits():
    X = pd.DataFrame({
        "tenure": [1, 10, 20, 30, 40, 50],
        "contract": ["Monthly", "Year", "Monthly", "Year", "Two", "Monthly"]
    })
    y = [1, 0, 1, 0, 0, 1]
    pipe = Pipeline([("prep", build_preprocessor(X)),
                     ("model", LogisticRegression(max_iter=1000))])
    pipe.fit(X, y)
    assert pipe.predict_proba(X).shape == (6, 2)
