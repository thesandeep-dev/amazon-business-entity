import numpy as np
import lightgbm as lgb

X = np.random.RandomState(0).randn(2000, 10).astype(np.float32)
y = (X[:, 0] > 0.5).astype(np.int8)
model = lgb.LGBMClassifier(
    objective='binary',
    n_estimators=200,
    learning_rate=0.05,
    num_leaves=31,
    max_depth=-1,
    min_child_samples=100,
    subsample=0.85,
    colsample_bytree=0.9,
    reg_lambda=2.0,
    random_state=42,
    n_jobs=1,
)
model.fit(X, y, eval_set=[(X, y)], callbacks=[lgb.early_stopping(10, verbose=False)])
print('ok')
