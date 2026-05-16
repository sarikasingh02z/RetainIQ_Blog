# I Expected XGBoost to Win. Logistic Regression Won. Here's What the Data Told Me.

There's a common assumption in machine learning: when you have tabular data and a classification problem, XGBoost wins. It's fast, handles imbalance, deals with missing values, and consistently tops Kaggle leaderboards. So when I started building a customer churn prediction system, I expected XGBoost to be the answer.
It wasn't.
This is the story of what happened when I let the data decide — and what I learned about assumptions, imbalance handling, and threshold tuning along the way.

**The Problem**
I was working with a Telco customer churn dataset — 7,043 customers, 33 features, and a 26.5% churn rate. The goal: predict which customers would leave, explain why, and quantify the revenue at risk.
Simple enough on paper. But before touching any model, I spent time understanding the data. Two things stood out:

-26.5% imbalance — mild, not extreme. The kind most tutorials throw SMOTE at without thinking.
-Mostly linear relationships — tenure, contract type, and monthly charges showed clean, monotonic patterns with churn. No complex interactions, no deep non-linearity.

These two observations would turn out to matter more than I initially realized.

**The Experiment**
Rather than picking one model and tuning it, I compared three — Logistic Regression, XGBoost, and Random Forest — across two imbalance handling techniques, at five different decision thresholds.
That's 3 models × 2 techniques × 5 thresholds = 30 evaluation points.

**Imbalance handling:**
```
# Technique 1 — class_weight
LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)

# Technique 2 — SMOTE
from imblearn.over_sampling import SMOTE
smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
```
**Threshold tuning:**
```
thresholds = [0.3, 0.35, 0.4, 0.45, 0.5]
for t in thresholds:
    y_pred = (y_prob >= t).astype(int)
    r = classification_report(y_test, y_pred, output_dict=True)
    print(f"Threshold {t} | Recall: {r['1']['recall']:.4f} | Precision: {r['1']['precision']:.4f}")
```
**Round 1 — Class Weight vs SMOTE**

Here's what surprised me first. At 26.5% imbalance, SMOTE made things worse across all three models.
Logistic Regression with class_weight: AUC 0.8466, Recall 0.78. The same model with SMOTE: AUC 0.8258, Recall 0.69. XGBoost dropped from 0.8310 to 0.8277. Random Forest went from 0.8364 to 0.8334. Every single model got worse with SMOTE.
SMOTE didn't just fail to improve — it actively hurt performance. AUC dropped. Recall dropped. Across all three models.
Why? At mild imbalance, you have enough real minority class samples (1,869 churned customers) for the model to learn from. SMOTE generates synthetic samples by interpolating between existing minority points. With enough real data, those synthetic points add noise rather than signal. The model starts learning patterns that don't exist in reality.
class_weight='balanced' simply adjusts the loss function to penalize minority class errors more heavily. No fake data. No added variance. Just a reweighted objective.
Lesson 1: SMOTE is not a default. At mild imbalance (15-30%), class_weight is often cleaner.

**Round 2 — Why Logistic Regression Beat XGBoost**
LR won on both AUC (0.8466 vs 0.8310) and recall (0.78 vs 0.69). This genuinely surprised me.
The reason, in hindsight, is obvious: the data's signal was largely linear.
Tenure months had a near-perfect negative correlation with churn. Month-to-month contracts showed clean separation. Electronic check payment method was a consistent churn indicator across all segments.
XGBoost's strength is capturing complex, non-linear interactions between features. When those interactions don't exist — when the signal is clean and monotonic — the added complexity of tree ensembles doesn't help. It can actually hurt, by finding spurious patterns in noise.
LR draws a straight decision boundary. When the truth is roughly linear, a straight line is the right answer.
Lesson 2: Model complexity should match data complexity. Don't add ensemble layers to a linear problem.

**Round 3 — Threshold Tuning**
Default threshold of 0.5 is almost never optimal for imbalanced churn data. I tuned it on a validation set across five values.
At threshold 0.30: Recall 0.8957, Precision 0.4345, F1 0.5852. At 0.35: Recall 0.8824, Precision 0.4539, F1 0.5995. At 0.40: Recall 0.8663, Precision 0.4758, F1 0.6142. At 0.45: Recall 0.8316, Precision 0.4984, F1 0.6232. At 0.50: Recall 0.7807, Precision 0.5150, F1 0.6206.
I chose threshold 0.4. Not because it had the highest F1 — 0.45 did. But because of the business context.
Missing a churner means permanently losing their monthly revenue. A false alarm means one unnecessary retention call. The asymmetry is clear: missing a churner is more costly than a wasted call. Threshold 0.4 catches 87% of actual churners while keeping precision acceptable.
Threshold is a business decision, not a technical one. It depends on whether a missed detection or a false alarm costs more in your specific context.

**Making It Explainable — SHAP**
Aggregate metrics tell you how good a model is. SHAP tells you why a specific customer is at risk.
```
import shap
explainer = shap.LinearExplainer(best_model, X_train)
shap_values = explainer(X_test)
shap.plots.waterfall(shap_values[0])
```
For one specific customer — 72 months tenure, two-year contract, fiber optic internet:
-Tenure of 72 months: −1.65 (strongly toward staying)
-Two-year contract: −1.22 (strongly toward staying)
-Fiber optic internet: +0.35 (pushing toward churn)
-No dependents: +0.40 (pushing toward churn)

Final prediction: very low churn probability. The loyalty signals overwhelm the risk factors.
This is what turns a data science output into a business tool. A retention manager doesn't need to understand AUC. They need to know: this customer is safe because they've been here 6 years and locked in a two-year contract.

**Business Output**
The model scored all 7,043 customers and assigned risk tiers:

-High Risk (probability > 0.6): 2,373 customers — ₹1,83,817/month at risk
-Medium Risk (0.4–0.6): 1,027 customers — ₹63,395/month at risk
-Safe (< 0.4): 3,643 customers

**Total: ₹2,47,212/month in revenue at risk.*
The retention team gets a prioritized CSV — not a confusion matrix. They know who to call today (High Risk, High Value Loyal segment) and who to monitor next month (Medium Risk).

**Final Thought**
The most useful skill in applied ML isn't knowing which model to use. It's knowing why a model behaves the way it does on your specific data — and being willing to let the data tell you something you didn't expect.
I expected XGBoost to win. The data disagreed. I listened.

**Full project**: RetainIQ on GitHub
**Live dashboard**: RetainIQ on HuggingFace
