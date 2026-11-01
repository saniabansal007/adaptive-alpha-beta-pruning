from __future__ import annotations

import pandas as pd

from algorithms.learned_ranker import RankerBundle, train_bundle
from config import CSV_DIR, MODELS_DIR, SEED, RunConfig


def train_and_save(cfg: RunConfig, log=print) -> RankerBundle:
    bundle = train_bundle(cfg.train_orders_per_n, cfg.instances_per_n, SEED, log)
    bundle.save(MODELS_DIR / "ranker.pkl")
    pd.DataFrame(bundle.metrics).assign(backend=bundle.backend, train_time_s=bundle.train_time).to_csv(
        CSV_DIR / "ranker_metrics.csv", index=False
    )
    pd.DataFrame(
        {"feature": list(bundle.importances), "importance": list(bundle.importances.values())}
    ).sort_values("importance", ascending=False).to_csv(CSV_DIR / "feature_importance.csv", index=False)
    if bundle.joint is not None:
        pd.DataFrame(
            {"feature": list(bundle.joint.importances), "importance": list(bundle.joint.importances.values())}
        ).sort_values("importance", ascending=False).assign(backend=bundle.joint.backend).to_csv(
            CSV_DIR / "joint_feature_importance.csv", index=False
        )
    pd.DataFrame(
        [{"split": "train", "n": n, "order": " ".join(map(str, o))} for n, o in bundle.train_instances]
        + [{"split": "test", "n": n, "order": " ".join(map(str, o))} for n, o in bundle.test_instances]
    ).to_csv(CSV_DIR / "ranker_instance_split.csv", index=False)
    return bundle
