"""Training script for {{PROJECT_NAME}}."""

import pandas as pd
from mlcore import seed_everything, get_logger, Timer
from mlcore.config import load_config
from mlcore.tracking import create_tracker
from mlcore.data import load_data, create_folds
from mlcore.training import TrainingRunner
from mlcore.evaluation import evaluate, cv_report
from mlcore.submission import format_submission, validate_submission, save_submission

log = get_logger(__name__)


def main():
    # Load config (override from CLI: python train.py --model.params.n_estimators=2000)
    cfg = load_config("configs/experiment/baseline.yaml")
    seed_everything(cfg.seed)
    tracker = create_tracker(cfg)

    # Load data
    train_df, test_df = load_data(cfg)
    folds = create_folds(train_df, cfg)

    with tracker.run(cfg.name):
        tracker.log_config(cfg)

        # Train
        with Timer("Cross-Validation Training"):
            runner = TrainingRunner(cfg)
            oof_preds, test_preds, models = runner.train_cv(
                train_df, test_df, folds,
            )

        # Evaluate
        score = evaluate(
            train_df[cfg.data.target], oof_preds,
            metric=cfg.eval.metric,
            task=cfg.model.task,
        )
        report = cv_report(runner.fold_scores)
        log.info(f"Overall CV {cfg.eval.metric}: {score:.6f}")
        tracker.log_metrics({"cv_score": score, **report})

        # Submission
        sub = format_submission(test_preds, cfg, test_df=test_df)
        save_submission(sub, cfg, score=score)


if __name__ == "__main__":
    main()
