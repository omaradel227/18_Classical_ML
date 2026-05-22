# ML Models — Hands-On Projects
> One project per model, built from scratch. Focus on understanding WHY, not just HOW.

---

## Datasets
| Dataset | Rows | Task |
|---|---|---|
| House Prices (Kaggle) | 1,460 | Regression |
| Telco Customer Churn (Kaggle) | 7,043 | Classification |
| Credit Card Fraud (Kaggle) | 1.85M | Classification |
| Customer Personality (Kaggle) | 2,240 | Clustering |

---

## Results Summary

**Regression** (House Prices):
| Model | Test R² | RMSE ($) |
|---|---|---|
| Linear Regression | 0.909 | $22,980 |
| Ridge | 0.902 | $25,227 |
| Lasso | 0.905 | $24,408 |
| Elastic Net | 0.905 | $24,677 |

**Classification** (Telco Churn — AUC ceiling ~0.86, dataset limited):
| Model | AUC | F1 (churn) |
|---|---|---|
| Logistic Regression | 0.861 | 0.65 |
| KNN | 0.838 | 0.60 |
| Naive Bayes | 0.840 | 0.61 |
| SVM | 0.829 | 0.61 |
| Decision Tree | 0.800 | 0.62 |

**Tree Models** (Credit Card Fraud):
| Model | ROC-AUC | PR-AUC | Precision | Recall |
|---|---|---|---|---|
| Decision Tree | 0.982 | 0.457 | 0.09 | 0.97 |
| Random Forest | 0.992 | 0.873 | 0.65 | 0.87 |
| Gradient Boosting | 0.980 | 0.580 | 0.05 | 0.82 |
| XGBoost | 0.998 | 0.896 🏆 | 0.33 | 0.95 |
| LightGBM | 0.995 | 0.800 | 0.44 | 0.86 |
| Isolation Forest | 0.904 | 0.173 | 0.28 | 0.40 |

---

## Key Lessons by Model

### Linear Regression
- Always check distribution before imputing — mean≈median is NOT enough, check QQ plot
- Log transform target when skewness > 1.0, reverse with expm1 for real values
- Fit scaler on X_train only, transform X_test — never fit on full data
- Drop sub-components when keeping totals (BsmtFinSF1+BsmtFinSF2+BsmtUnfSF = TotalBsmtSF → inf VIF)
- More features can HURT — interaction terms added multicollinearity, dropped R² from 0.912 to 0.888
- Ratio features reduce multicollinearity better than raw values (BsmtRatio corr with TotalSF: 0.123 vs TotalBsmtSF: 0.827)

### Ridge (L2)
- Ridge and manual feature engineering solve the same problem — if you clean well, Ridge adds little
- Ridge's value is stability, not accuracy — gap shrank from 0.034 to 0.026
- Chaos experiment proved it: LR collapsed to 0.52 R², Ridge held at 0.90 on 1644 features
- RidgeCV runs 5-fold CV per alpha — 10 alphas × 5 folds = 50 model trainings

### Lasso (L1)
- On chaos data: zeroed 95.4% of features (1569/1644), kept 75
- Eliminated ALL 300 pure noise features perfectly — zero survived
- Coordinate descent iterations = cycling through all features adjusting each until stable
- Ridge has closed-form solution (instant), Lasso/ElasticNet use iterative coordinate descent

### Elastic Net
- l1_ratio=0.1 → 90% Ridge behavior chosen automatically on multicollinear data
- ElasticNet kept 206 features vs Lasso's 75 — Ridge component prevents full zeroing
- Use tol=1e-3 for faster convergence — negligible accuracy loss
- Same result on both runs confirmed convergence warning didn't affect the answer

### Logistic Regression
- 73.5%/26.5% class imbalance → accuracy is meaningless, use Precision/Recall/F1/AUC
- TotalCharges had hidden spaces " " — isnull().sum()=0 but dtype=object, always check dtypes
- SMOTE, class_weight, threshold tuning all gave identical AUC=0.861 — they shift the boundary, not the probabilities
- SMOTE must be applied AFTER splitting — synthetic samples can leak into test set
- L1 penalty on LogisticRegression = feature selection (same as Lasso)
- Spent hours on feature engineering, multicollinearity fixes, encoding changes → all stuck at 0.65 F1
- Root cause: dataset missing key signals (support calls, complaints, charge history)

### KNN
- K=1 → overfit, K=7000 → underfit, always plot F1 vs K curve
- sqrt(n) is a starting point not the answer — best K=43 vs sqrt=90
- Curse of dimensionality: in high dimensions all points become equidistant
- PCA from 43→19 features gave negligible improvement — 43 features not high enough for PCA to matter
- KNN is O(n) at inference — unusable at 1M+ rows in production

### Naive Bayes
- Independence assumption is always wrong but model still works — captures direction of each feature
- Only one hyperparameter (var_smoothing) — almost nothing to tune
- Shines on text classification where features are actually more independent
- GaussianNB for continuous/binary features, MultinomialNB for counts, BernoulliNB for binary only

### SVM
- GridSearchCV on SVM = disaster (3+ hours on 8k rows) — always use RandomizedSearchCV
- C controls margin: high C = narrow margin = less regularization
- gamma controls influence radius: high = tight wiggly boundary, low = smooth broad boundary
- Was state of art pre-2012, now replaced by XGBoost for tabular data
- Kernel trick helps with non-linearity but not enough to beat LR on this dataset

### Decision Tree
- Single tree dominated by amt (75.9% importance) — couldn't build nuanced boundary
- Depth curve showed classic overfitting: train F1 → 0.98, test F1 peaked at 8 then dropped to 0.51
- Always plot train vs test by depth before choosing max_depth
- Feature importance confirmed EDA findings — Contract_Month-to-month most important
- GridSearch on large datasets: sample first (stratified), tune on sample, train final on full data

### Random Forest
- Feature importance became distributed: amt dropped from 75.9% to 25.4%, engineered features emerged
- Optimal depth INCREASES vs single tree (20 vs 10) — each tree sees fewer features, needs more depth
- OOB Score = free cross-validation built into training — OOB≈test confirms no overfitting
- n_estimators=200 vs 50: PR-AUC improved 0.860→0.873, worth 2x training time for fraud
- class_weight='balanced' over SMOTE at scale — same effect, zero memory overhead

### Gradient Boosting
- No class_weight support — use compute_sample_weight() as workaround
- Low learning_rate + high n_estimators = better generalization (Optuna found lr=0.035, trees=203)
- subsample < 1.0 adds randomness like Random Forest's bagging
- Sequential training = no parallelization = slow. Use XGBoost/LightGBM instead in production
- Conceptual foundation for XGBoost — understand GBM to understand XGBoost

### XGBoost
- scale_pos_weight = negative/positive count = 171.8 → treats each fraud as 171.8 normal transactions
- Early stopping: set n_estimators=500, stopped at 319 — saved training 181 unnecessary trees
- Shallower trees than Random Forest (depth=6 vs 20) — each tree corrects residuals, simpler patterns
- reg_alpha + reg_lambda = built-in Lasso + Ridge on leaf weights
- Best overall: PR-AUC=0.896, ROC-AUC=0.998
- Optuna beats RandomizedSearchCV: found better params by learning from previous trials

### LightGBM
- Leaf-wise growth + GOSS + EFB = 3-10x faster than XGBoost
- num_leaves is primary complexity parameter (not max_depth)
- "Did not meet early stopping" = need more trees — always set n_estimators high
- Lost to XGBoost on extreme imbalance (0.58% fraud) — leaf-wise growth focuses on majority class
- Real advantage is speed for daily retraining pipelines, not accuracy
- Callbacks for early stopping: lgb.early_stopping(50), lgb.log_evaluation(100)

### PCA (Principal Component Analysis)
- Used throughout as a preprocessing step, not a standalone model
- Reduces high-dimensional data to fewer components while preserving variance
- Used in KNN notebook: 43→19 features (96.1% variance kept) — negligible improvement because 43 features isn't high enough
- Used in clustering: 27→2 features for DBSCAN visualization and K-Means visualization
- Components are linear combinations of all features — not interpretable
- Always scale before PCA — features on different scales dominate components
- Rule: n_components=0.95 keeps enough components to explain 95% variance
- Curse of dimensionality: PCA helps when features >> samples or features in thousands
- In DBSCAN experiment: going from 27D→2D made density structure clearer but still not enough for meaningful clusters
- Elbow method + Silhouette together — if they disagree, use business judgment
- Silhouette < 0.5 is normal for real customer data — segments still actionable
- K=2 had best silhouette (0.259) but K=3 gave more actionable business segments
- Found 3 segments: Premium Buyers ($76k income, $1407 spend), Budget Families ($34k, $95), Middle Ground ($57k, $710)

### DBSCAN
- Two parameters: eps (neighborhood radius) and min_samples (density threshold)
- K-distance plot finds optimal eps — elbow = boundary between dense and sparse
- Failed on this dataset: uniform customer density → one giant cluster
- High dimensions (27 features) → curse of dimensionality → all points equidistant
- Fix attempt: PCA to 10D then DBSCAN → still no meaningful separation
- Cluster profiles were identical across 5 clusters → confirmed wrong tool
- Real use case: geographic anomaly detection, network intrusion, astronomical data

### Hierarchical Clustering
- Bottom-up: start with N clusters, merge to 1. Top-down is O(2^n) → never used
- Dendrogram shows natural K — cut where longest vertical lines have no horizontal crossing
- Ward linkage minimizes variance within merged clusters — best for customer segmentation
- Found identical segments to K-Means independently → confirms segments are real data structure
- O(n²) — not scalable, use on samples for visualization only

### Isolation Forest
- No labels needed — finds anomalies from data structure alone
- Short path to isolate = anomaly, long path = normal
- contamination = expected fraud rate (0.006 for our data)
- ROC-AUC=0.904 with ZERO labels — remarkable for unsupervised
- PR-AUC collapsed 0.896→0.173 vs supervised XGBoost — real cost of no labels
- Use case: day 1 deployment before labels collected, novel fraud types, label collection lag
- Production: combine with XGBoost — IF catches unknown patterns, XGBoost catches known ones

---

## Universal Lessons

**Data > Model**
- Telco churn: 5 models all stuck at 0.65 F1 → dataset missing key signals, not model problem
- Fraud dataset: strong signals (8x amount, 86% night) → all models performed well
- Diagnosing WHY a model fails is more valuable than trying every model

**Preprocessing order always:**
```
1. Fix data issues (hidden nulls, wrong dtypes)
2. Feature engineering
3. Encode categoricals
4. Split
5. Scale (fit on train only)
6. SMOTE (on train only)
```

**Metric selection:**
```
Regression          → R², RMSE
Balanced classes    → Accuracy, F1
Imbalanced classes  → AUC-ROC, Recall
Severe imbalance    → PR-AUC (primary), ROC-AUC inflated by TN
```

**Hyperparameter tuning:**
```
Small data  → GridSearchCV
Large data  → RandomizedSearchCV or Optuna (smarter, learns from trials)
SVM         → never GridSearch, always Randomized
Large models → tune on stratified sample, train final on full data
```

**When models hit ceilings:**
```
Linear models ceiling  → data has non-linear patterns → use trees
Single tree ceiling    → high variance → use ensembles
All models same ceiling → data missing key signals → better features/data
```
