import pandas as pd
import numpy as np

from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
from sklearn.linear_model import LogisticRegression


def metric_row(y, p):
    scored = pd.DataFrame({'target':np.asarray(y),'p':p}).sort_values('p', ascending=False)
    top5 = scored.head(max(1, int(len(scored)*.05)))
    top10 = scored.head(max(1, int(len(scored)*.10)))
    return {'rows':len(y),'base_rate':y.mean(),'roc_auc':roc_auc_score(y,p),
            'average_precision':average_precision_score(y,p),'brier':brier_score_loss(y,p),
            'log_loss':log_loss(y,p),'precision_top5':top5['target'].mean(),'precision_top10':top10['target'].mean(),
            'expected_positive':p.sum(),'actual_positive':y.sum()}


def calibrate(model, cal, features, target):
    raw = model.predict(cal[features], prediction_type='RawFormulaVal').reshape(-1,1)
    return LogisticRegression(C=1e6).fit(raw, cal[target].astype(int))


def predict_calibrated(model, calibrator, frame, features):
    raw = model.predict(frame[features], prediction_type='RawFormulaVal').reshape(-1,1)
    return calibrator.predict_proba(raw)[:,1]
