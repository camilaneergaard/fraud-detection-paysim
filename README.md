# Fraud detection in mobile payments: rules vs. machine learning

Fraud analysis and detection project using **PaySim**, a simulation of mobile money transactions. I compare the system's existing rule, two rules of my own based on data analysis, and machine learning models, using metrics designed around the real work of a fraud team.

**Tools:** Python, pandas, NumPy, Matplotlib, scikit-learn, Google Colab

---

## The problem

The dataset contains **6,362,620 transactions**, of which only **8,213 are fraud (0.13%)**.

The rule that already exists in the system (`isFlaggedFraud`, which flags transfers over 200,000) detects **only 16 of those 8,213 fraud cases**. It generates no false alarms, but it misses 99.8% of fraud.

The goal of the project is to detect much more fraud without generating more alerts than a team can review.

## Data

- Source: [PaySim on Kaggle](https://www.kaggle.com/datasets/moonknightmarvel/paysim) (not included in the repository because of its size, about 470 MB).
- Each row is a transaction, with its type, amount, origin and destination balances before and after, and the `isFraud` label.
- The dataset covers about 31 days of simulated transactions.

## What I found in the data

1. **Fraud only appears in two transaction types:** `TRANSFER` and `CASH_OUT`. The typical pattern is to transfer the money to another account and then cash it out. The rest of the analysis uses only these two types (2.77 million transactions).
2. **Fraud tends to involve larger amounts:** the median is about 441,000 for fraud versus 171,000 for legitimate transactions, but the distributions overlap a lot.
3. **97.6% of fraudulent transactions empty the origin account.** But so do 42.7% of legitimate ones, so this signal alone is not useful.
4. **97.8% of fraudulent transactions move exactly the full account balance.** Among legitimate transactions this almost never happens (about 3 out of 2.76 million).
5. **In half of the fraud cases, the destination balance does not change even though it receives money.** This inconsistency would point to external accounts or money mules in a real setting.
6. **Fraud share spikes in the early morning:** between 2 and 7 a.m., and at 5 a.m. it exceeds 50% of transactions. Fraud happens at any hour, but there are hardly any legitimate transactions at night.

## My rules

Based on these findings, I tested two rules.

| Rule | Fraud detected | False alarms | Precision | Recall |
|---|---|---|---|---|
| System's current rule | 16 | 0 | 100% | 0.2% |
| **Rule 1:** amount equals the full balance | 8,034 | 3 | 99.96% | 97.8% |
| **Rule 2:** empties the account and the destination balance does not change | 3,912 | 1,233 | 76% | 47.6% |

- **Rule 1** detects almost all fraud, but it works so well because this is how the simulator generates fraud. In real life, fraudsters rarely empty an account with a single exact transaction, so this rule would be easy to evade.
- **Rule 2** is more realistic: it combines two signals a fraud team would use at a bank. 3 out of 4 alerts are real fraud, and it generates about 166 alerts per day. But it misses half of the fraud.

> *Precision:* of all alerts, what percentage is real fraud.
> *Recall:* of all fraud, what percentage is detected.

## Models

I trained two types of models with two feature sets:

- **Version A:** all features, including the origin account balances (the information used by rule 1).
- **Version B:** without the origin account balances, so the model cannot rely on the simulator's trace.

I used 80% of the data for training and 20% for testing, keeping the same fraud proportion in both. Since fraud is so rare, I told the model that missing a fraud case is much worse than misclassifying a legitimate transaction (`class_weight='balanced'`).

Results on the test set (554,082 transactions, 1,643 fraud cases):

| Model | Precision | Recall | AUC-PR |
|---|---|---|---|
| Logistic regression A | 6.3% | 89.7% | 0.706 |
| Gradient Boosting A | 31.1% | 99.5% | 0.945 |
| Logistic regression B | 8.1% | 78.8% | 0.271 |
| Gradient Boosting B | 9.3% | 83.8% | 0.770 |

> *AUC-PR:* a score from 0 to 1 of how well the model separates fraud from legitimate transactions. At this level of imbalance, a random model would score about 0.003.

**Gradient Boosting outperforms logistic regression** in both versions. Fraud depends on combinations of signals, and decision trees capture those combinations better.

With the default threshold (0.5), the models generate too many alerts: Gradient Boosting B would produce about 2,400 per day. So the next step was to tune the threshold.

## Final result: threshold tuning

I tuned the threshold of Gradient Boosting B so that it has **the same precision as rule 2** (76%), and compared how much fraud each one detects.

| | Fraud detected | False alarms | Fraud missed | Recall | Alerts per day |
|---|---|---|---|---|---|
| Rule 2 | 787 | 249 | 856 | 47.9% | ~167 |
| **Gradient Boosting B (tuned threshold)** | **1,240** | 389 | 403 | **75.5%** | ~263 |

**At the same alert quality, the model detects 453 more fraud cases than the rule (58% more)**, with an alert volume a team can still review.

![Precision-recall curve: models vs rules](models%20vs%20rules;%20fraud%20detection.png)

In the chart, model B's curve sits above and to the right of rule 2: the model beats the rule at any alert volume. Rule 1, on the other hand, sits outside model A's curve: when an almost perfect signal exists, a simple rule can beat a model.

## Conclusions

- The system's current rule misses almost all fraud.
- Analyzing the data makes it possible to write simple rules that greatly improve detection.
- A machine learning model detects considerably more fraud than a realistic rule, at the same precision.
- In practice, the best approach is to **combine rules and models**: rules for clear patterns and a model for everything else, with a threshold chosen according to how many alerts the team can review.

## Limitations

- **PaySim is a simulator.** Some patterns (such as moving exactly the full balance) are cleaner than in real data.
- **Money cannot be traced between accounts.** A real system would use velocity features, such as the time between receiving a transfer and cashing it out.
- **The threshold was chosen on the test set**, which makes the result somewhat optimistic. The rigorous approach would be to hold out a separate validation set.

## How to run it

1. Open the notebook in Google Colab.
2. Run all cells: the dataset is downloaded automatically with `kagglehub`.

## Author

**Camila Neergaard** · [LinkedIn](https://www.linkedin.com/in/camila-neergaard)
