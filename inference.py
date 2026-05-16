"""Inference script for {{PROJECT_NAME}}."""

import pandas as pd
from mlcore import get_logger
from mlcore.config import load_config
from mlcore.training.models import BaseModelWrapper

log = get_logger(__name__)


def main():
    cfg = load_config("configs/experiment/baseline.yaml")
    test_df = pd.read_csv(cfg.data.test_path)

    # Load trained models and average predictions
    # models = [BaseModelWrapper.load(f"outputs/checkpoints/model_fold{i}.joblib") for i in range(5)]
    # ... generate predictions ...
    log.info("Inference complete")


if __name__ == "__main__":
    main()
