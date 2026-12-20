import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "tool_calls",
    "token_consumption",
    "execution_duration",
    "authorization_denials",
]

CLASS_PARAMETERS = {
    0: {
        "tool_calls": (10.0, 6.0),
        "token_consumption": (8000.0, 5000.0),
        "execution_duration": (15.0, 10.0),
        "authorization_denials": (1.0, 1.5),
    },
    1: {
        "tool_calls": (20.0, 12.0),
        "token_consumption": (16000.0, 10000.0),
        "execution_duration": (30.0, 20.0),
        "authorization_denials": (4.0, 4.0),
    },
}

def generate_class_samples(
    n_samples: int,
    label: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    classes = CLASS_PARAMETERS[label]
    
    raise NotImplementedError