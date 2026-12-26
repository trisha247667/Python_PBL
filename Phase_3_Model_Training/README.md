# Phase 3: Model Training

## Objective
Train several classifiers and choose one **without looking at the test set**.

## Models
Each model is a scikit-learn `Pipeline(TfidfVectorizer → classifier)`.

| Model | Why it is included |
|---|---|
| Majority-class baseline | Always predicts "ham". Any real model must beat it. |
| Multinomial Naive Bayes | The standard fast baseline for text. |
| Logistic Regression | Linear and interpretable. Phase 4 plots its strongest words. |
| Linear SVM (`LinearSVC`) | The usual SVM for sparse, high-dimensional text. Faster than the RBF-kernel `SVC()` used originally, and generally just as accurate on TF-IDF features. |

## Hyperparameter search
Stratified 5-fold cross-validation on the training set (`GridSearchCV`), scored by **F1 for the spam class**.

| Searched | Values |
|---|---|
| Text cleaner | `clean_basic`, `clean_normalized` |
| n-grams | (1,1), (1,2) |
| Naive Bayes `alpha` | 0.001, 0.01, 0.1, 1 |
| Logistic Regression `C` / `class_weight` | 1, 10, 100, 1000 / None, balanced |
| Linear SVM `C` / `class_weight` | 0.1, 1, 10, 100 / None, balanced |

## Results (CV F1 for spam)
| Model | Mean ± std |
|---|---|
| Linear SVM | 0.955 ± 0.020 (**selected**) |
| Logistic Regression | 0.952 ± 0.023 |
| Naive Bayes | 0.943 ± 0.018 |
| Baseline | 0.000 |

All three models scored best with `clean_normalized` (`results/phase3_cleaning_ablation.csv`).
The gaps between models are smaller than one standard deviation, so the choice of Linear SVM
is a narrow one. Logistic Regression's best `C` is the largest value searched (very weak
regularisation). That is worth investigating, but its test F1 already lies within the SVM's
confidence interval.

## Run
```bash
python Phase_3_Model_Training/phase3_training.py
```

## Output
- `outputs/models/*.joblib`: one tuned pipeline per model, plus `best_model.joblib`
- `results/phase3_cv_results.csv`, `results/phase3_cleaning_ablation.csv`
- `results/best_model_config.json`: the selected model and its settings (used by the web demo)
