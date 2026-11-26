import json,joblib
from pathlib import Path
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
BASE=Path(__file__).resolve().parent
rows=json.load(open(BASE/'artifacts/query_records.json'));train=[r for r in rows if r['split']=='train'];val=[r for r in rows if r['split']=='val'];model=make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True),LogisticRegression(C=4,max_iter=500))
model.fit([r['query'] for r in train],[r['implicit'] for r in train]);pred=model.predict_proba([r['query'] for r in val])[:,list(model[-1].classes_).index(True)];truth=np.array([r['implicit'] for r in val]);print('VALIDATION',len(val),'accuracy',float(((pred>.5)==truth).mean()),flush=True);joblib.dump(model,BASE/'artifacts/query_kind.joblib',compress=3)
