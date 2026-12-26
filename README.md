# Heart Disease Risk Classification Using a Multilayer Perceptron

CM4310 – Artificial Neural Networks & Evolutionary Computing, Mini Project

In this project I built, trained and evaluated a Multilayer Perceptron (MLP) in Python to classify whether a patient has heart disease. I used the [UCI Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease) (id = 45). I also ran two controlled experiments: one on input standardization and one on the number of hidden neurons and layers.

**Final result:** an MLP with one hidden layer of 2 ReLU neurons. On the test set it reached **83.6% accuracy** and **89.3% recall** for the disease class.

## How to run

You need Python 3.12 and an internet connection (the script downloads the dataset with `ucimlrepo`).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe heart_disease_mlp.py
```

The script prints all results to the console and saves the plots and tables in the `outputs/` folder. It takes about 2 minutes to run. I fixed the random seed (`SEED = 42`), so the results are the same every time.

## Files

```
├── heart_disease_mlp.py        Python code for all tasks
├── requirements.txt            Libraries needed
└── outputs/
    ├── data_quality.csv            Task 1: feature types and missing values
    ├── class_distribution.png      Task 1: class distribution
    ├── summary_statistics.csv      Task 2: summary statistics
    ├── iqr_outliers.csv            Task 2: IQR outlier analysis
    ├── boxplots.png                Task 2: boxplots
    ├── confusion_matrix.png        Task 5: confusion matrix
    ├── final_test_metrics.csv      Task 5: test metrics
    ├── classification_report.txt   Task 5: precision, recall, F1 per class
    ├── experiment_a_scaling.csv    Task 6a: results table
    ├── scaling.png                 Task 6a: plot
    ├── experiment_b_neurons.csv    Task 6b: results table
    └── neurons.png                 Task 6b: plot
```

---

## Task 1: Data quality

The dataset has **303 instances (patients)** and **13 input features**, with **no duplicate rows**.

| Feature | Meaning | UCI type | How I treated it | Unique values | Missing |
|---|---|---|---|---|---|
| age | Age (years) | Integer | Numeric | 41 | 0 |
| sex | Sex (1 = male, 0 = female) | Categorical | Binary | 2 | 0 |
| cp | Chest pain type (1–4) | Categorical | Nominal | 4 | 0 |
| trestbps | Resting blood pressure (mm Hg) | Integer | Numeric | 50 | 0 |
| chol | Serum cholesterol (mg/dl) | Integer | Numeric | 152 | 0 |
| fbs | Fasting blood sugar > 120 mg/dl | Categorical | Binary | 2 | 0 |
| restecg | Resting ECG result (0–2) | Categorical | Nominal | 3 | 0 |
| thalach | Maximum heart rate achieved | Integer | Numeric | 91 | 0 |
| exang | Exercise-induced angina | Categorical | Binary | 2 | 0 |
| oldpeak | ST depression caused by exercise | Integer* | Numeric | 40 | 0 |
| slope | Slope of the peak exercise ST segment (1–3) | Categorical | Nominal | 3 | 0 |
| ca | Number of major vessels (0–3) | Integer | Numeric (ordinal) | 4 | **4** |
| thal | Thalassemia (3 = normal, 6 = fixed, 7 = reversible defect) | Categorical | Nominal | 3 | **2** |

\* UCI lists `oldpeak` as Integer, but it contains decimals (for example 2.3), so I treated it as continuous.

pandas loads every column as a number, even the categorical ones, because they are stored as codes. So I could not rely on the data types. I used the UCI descriptions to decide which features are numeric, binary or nominal. Only **6 values are missing**: 4 in `ca` and 2 in `thal`.

**Class distribution.** The target `num` goes from 0 (no disease) to 4 (most severe). Classes 1–4 are small, so I combined them into one class, which is the usual approach for this dataset. That makes this a **binary** problem: 0 = no disease, 1 = disease.

| num | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Patients | 164 | 55 | 36 | 35 | 13 |

| Class used | Patients | % |
|---|---|---|
| No disease (0) | 164 | 54.1 |
| Disease (1) | 139 | 45.9 |

The two classes are fairly balanced, so I did not need oversampling or class weights.

![Class distribution](outputs/class_distribution.png)

## Task 2: Missing values and noise/outliers

### Missing values

Dropping the 6 rows with missing values would lose about 2% of an already small dataset, so I filled them in (imputation):

- `ca` is a numeric count, so I used the **median**. The median is not affected by the skew in `ca`.
- `thal` is categorical, so I used the **most frequent value** (mode). A mean would give a code that does not exist, such as 4.7.

The imputers are part of the scikit-learn pipeline, so they only learn from the training data (see Task 3).

### Noisy entries

I checked that every categorical feature only contains its valid codes (for example `cp` ∈ {1,2,3,4} and `thal` ∈ {3,6,7}). I found **no invalid codes** and no impossible values, such as a blood pressure or cholesterol of 0.

### Summary statistics and IQR analysis

| Feature | Mean | Std | Min | Median | Max |
|---|---|---|---|---|---|
| age | 54.44 | 9.04 | 29 | 56 | 77 |
| trestbps | 131.69 | 17.60 | 94 | 130 | 200 |
| chol | 246.69 | 51.78 | 126 | 241 | 564 |
| thalach | 149.61 | 22.88 | 71 | 153 | 202 |
| oldpeak | 1.04 | 1.16 | 0.0 | 0.8 | 6.2 |
| ca | 0.67 | 0.94 | 0 | 0 | 3 |

I used the **1.5 × IQR rule**: a value is an outlier if it is below Q1 − 1.5·IQR or above Q3 + 1.5·IQR.

| Feature | Lower limit | Upper limit | Outliers | Outlier values |
|---|---|---|---|---|
| age | 28.5 | 80.5 | 0 | – |
| trestbps | 90 | 170 | 9 | 172, 174, 178, 178, 180, 180, 180, 192, 200 |
| chol | 115 | 371 | 5 | 394, 407, 409, 417, 564 |
| thalach | 84.75 | 214.75 | 1 | 71 |
| oldpeak | −2.4 | 4.0 | 5 | 4.2, 4.2, 4.4, 5.6, 6.2 |
| ca | −1.5 | 2.5 | 20 | 3 |

![Boxplots](outputs/boxplots.png)

### Decision: I kept the outliers and handled them with scaling

I did not remove or cap (winsorize) the outliers, for these reasons:

1. **They are real values, not errors.** Patients can have a blood pressure of 200 mm Hg or a cholesterol level of 564 mg/dl.
2. **They are useful for prediction.** Very high blood pressure, cholesterol or ST depression are signs of heart disease. Capping them would hide information about the patients the model most needs to detect.
3. **There are very few of them.** No feature has more than 3% outliers (except `ca`), and the dataset only has 303 rows.
4. **The `ca` outliers are not real outliers.** `ca` is a count from 0 to 3 and is mostly 0, so the value 3 is flagged only because the distribution is skewed. It is a valid value.
5. **Standardization takes care of their size.** After `StandardScaler`, the extreme values are only a few standard deviations from the mean, which the MLP can handle.

## Task 3: Categorical encoding and train/test split

### Encoding

| Type | Features | What I did |
|---|---|---|
| Numeric | age, trestbps, chol, thalach, oldpeak, ca | Median imputation, then standardization (mean 0, std 1) |
| Nominal | cp, restecg, slope, thal | Mode imputation, then **one-hot encoding** |
| Binary | sex, fbs, exang | Mode imputation, kept as 0/1 |

- I used **one-hot encoding** for `cp`, `restecg`, `slope` and `thal` because their numbers are only labels. For example, `thal` = 7 is not "more" than `thal` = 6. If I gave the codes to the network as normal numbers, it would assume an order that does not exist.
- The **binary** features are already 0/1, so they did not need encoding.
- I kept **`ca`** as one numeric (ordinal) feature because it is a count of vessels (0–3) with a real order.

After encoding there are **22 input features** (6 numeric + 13 one-hot + 3 binary).

### Split without data leakage

1. I split the data **before** fitting anything: **80% training (242 patients)** and **20% testing (61 patients)**. I used a **stratified** split so that both sets have the same proportion of disease cases.
2. I put the imputers, the one-hot encoder, the scaler and the MLP together in **one scikit-learn `Pipeline`**. Because of this, the medians, modes, means and standard deviations are always learned from the training data only.
3. For validation I used **5-fold stratified cross-validation, repeated 3 times**, on the training set. The pipeline is fitted again inside each fold, so the validation fold never leaks into the preprocessing.
4. I used the **test set only once**, to evaluate the final model.

## Task 4: The MLP model

I used scikit-learn's `MLPClassifier`.

| Part | Setting |
|---|---|
| Input layer | 22 features |
| Hidden layer | Fully connected, **ReLU** activation. The size is tested in Task 6b; the final model has 1 hidden layer with 2 neurons |
| Output layer | 1 neuron with **sigmoid (logistic)** activation, which gives the probability of disease. The model predicts "disease" if the probability is above 0.5 |
| Loss function | **Binary cross-entropy (log-loss)** |
| Optimizer | Adam, learning rate 0.001, L2 penalty alpha = 0.0001 |
| Training | Up to 2000 epochs; stops early when the loss stops improving |
| Random seed | 42 |

I chose ReLU because it is simple, fast to train and widely used. For binary classification, a sigmoid output with cross-entropy loss is the standard choice.

## Task 5: Confusion matrix and metrics (test set)

These are the results of the final model (one hidden layer with 2 neurons) on the 61 test patients.

![Confusion matrix](outputs/confusion_matrix.png)

|  | Predicted: No disease | Predicted: Disease |
|---|---|---|
| **Actual: No disease (33)** | TN = 26 | FP = 7 |
| **Actual: Disease (28)** | FN = 3 | TP = 25 |

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| No disease | 0.897 | 0.788 | 0.839 | 33 |
| Disease | 0.781 | 0.893 | 0.833 | 28 |
| **Accuracy** | | | **0.836** | 61 |

- **Accuracy = 0.836:** 51 of the 61 patients were classified correctly.
- **Precision = 0.781:** 25 of the 32 patients predicted to have disease really had it.
- **Recall = 0.893:** the model found 25 of the 28 patients who had disease.
- **F1-score = 0.833:** a balance between precision and recall.

### Why false negatives and false positives matter

- A **false negative** is a patient who **has heart disease but is told they are healthy**. They might not get further tests or treatment, and the disease could get worse and lead to a heart attack. This is the **more dangerous error**.
- A **false positive** is a **healthy patient who is told they might have heart disease**. This causes stress and extra tests, but the follow-up tests would show that the patient is fine, so the mistake can be corrected.

Because of this, **recall** is the most important metric in medical screening: we want to miss as few sick patients as possible. My model has a recall of 0.893, missing only 3 patients. It makes more false positives (7) than false negatives (3), which is the safer trade-off for screening.

## Task 6: Controlled experiments

I tested every configuration with **5-fold cross-validation repeated 3 times** on the training set. In the tables:

- **Train acc** is the average accuracy on the training folds.
- **Val acc** is the average accuracy on the validation folds (± standard deviation).
- **Gap** is train acc − val acc.

I also trained each configuration on the full training set and recorded its test accuracy. I did not use the test accuracy to choose any model.

### 6a. Effect of input standardization

I kept the architecture (1 hidden layer, 16 neurons) and the random seed (42) the same. The only change was whether the numeric features were standardized.

| Inputs | Train acc | Val acc | Val recall | Val F1 | Test acc |
|---|---|---|---|---|---|
| Raw (no scaling) | 0.541 | 0.541 ± 0.006 | 0.000 | 0.000 | 0.541 |
| **Standardized** | **0.991** | **0.773 ± 0.051** | **0.741** | **0.749** | **0.787** |

![Effect of standardization](outputs/scaling.png)

**Discussion:**

- **Without scaling, the model learned nothing.** It predicted "No disease" for every patient, so its accuracy (0.541) is just the percentage of healthy patients, and its recall for disease is **0**. It would miss every sick patient.
- **Why:** the raw features have very different ranges. Cholesterol is around 250 and blood pressure around 130, while the one-hot and binary features are only 0 or 1. These large values made the input to the output neuron very large and negative, so the sigmoid output was almost exactly 0 for every patient. The loss stayed at 16.53 from the first epoch and never improved, so training stopped after only 12 epochs.
- **With standardization,** all numeric features have mean 0 and standard deviation 1, so they are on the same scale as each other and as the 0/1 features. The network trained normally: validation accuracy went up from 0.541 to 0.773 and recall went up from 0 to 0.741.
- **Conclusion:** standardization is necessary for training an MLP on this data, so I used it in all the other experiments.

### 6b. Effect of hidden layer neurons and depth

I changed the number of neurons in one hidden layer from 8 to 128, as suggested in the brief. I also tried 2 and 4 neurons to see what happens with a very small network. Then I tried adding a second hidden layer. *Params* is the number of weights and biases in the network.

| Hidden layers | Params | Train acc | Val acc | Gap | Val recall | Val F1 | Test acc |
|---|---|---|---|---|---|---|---|
| **(2)** | 49 | 0.879 | **0.811 ± 0.053** | **0.068** | **0.774** | **0.791** | 0.836 |
| (4) | 97 | 0.900 | 0.798 ± 0.059 | 0.102 | 0.744 | 0.771 | 0.836 |
| (8) | 193 | 0.973 | 0.766 ± 0.052 | 0.207 | 0.741 | 0.743 | 0.869 |
| (16) | 385 | 0.991 | 0.773 ± 0.051 | 0.219 | 0.741 | 0.749 | 0.787 |
| (32) | 769 | 0.999 | 0.767 ± 0.047 | 0.231 | 0.735 | 0.743 | 0.852 |
| (64) | 1537 | 1.000 | 0.771 ± 0.061 | 0.228 | 0.747 | 0.750 | 0.869 |
| (128) | 3073 | 1.000 | 0.777 ± 0.057 | 0.223 | 0.741 | 0.753 | 0.869 |
| (8, 4) | 225 | 0.983 | 0.762 ± 0.055 | 0.222 | 0.760 | 0.744 | 0.803 |
| (16, 8) | 513 | 0.995 | 0.755 ± 0.058 | 0.240 | 0.723 | 0.730 | 0.820 |
| (32, 16) | 1281 | 1.000 | 0.769 ± 0.068 | 0.231 | 0.744 | 0.746 | 0.820 |
| (64, 32) | 3585 | 1.000 | 0.774 ± 0.058 | 0.226 | 0.762 | 0.756 | 0.869 |

![Effect of hidden neurons and depth](outputs/neurons.png)

**Discussion: underfitting and overfitting**

- **Underfitting** means the model is too simple to learn the pattern, so accuracy is low on **both** the training data and the validation data. **Overfitting** means the model is so complex that it memorises the training data, so training accuracy is very high but validation accuracy is much lower. The gap between them shows how much it overfits.
- **More neurons gave higher training accuracy.** Training accuracy went from 0.879 (2 neurons) to 0.973 (8 neurons), and reached **1.000 at 64 neurons**. So the large networks memorised the training data completely.
- **More neurons did not give higher validation accuracy.** Validation accuracy was highest with 2 neurons (0.811) and dropped to about 0.77 from 8 neurons upwards. The gap grew from **0.07 to about 0.23**, which shows that the larger networks **overfit**. With only 242 training patients, networks with hundreds or thousands of weights have too much capacity for the amount of data.
- **I did not see strong underfitting.** Even the 2-neuron network learned the training data well (0.879) and gave the best validation result. This suggests that the problem is fairly simple, so a small network is enough. Underfitting would show up as low training **and** low validation accuracy. The raw-input model in 6a is an example of a model that did not learn, but there the cause was the missing scaling, not the network size.
- **Adding a second hidden layer did not help.** The two-layer networks reached 0.98–1.00 training accuracy, but their validation accuracy (0.755–0.774) was no better than that of the one-layer networks. The extra layer just added more capacity and more overfitting.
- **The test accuracy changes a lot between configurations (0.787–0.869),** because the test set only has 61 patients: one patient changes the accuracy by about 1.6%. This is why I chose the model using cross-validation and not the test set.

**Choosing the final model:** I picked the smallest network whose validation accuracy was within 0.01 of the best. This was the network with **one hidden layer of 2 neurons**. It also had the highest validation recall and F1, and the smallest train–validation gap. Its test results are shown in Task 5.

## Conclusion

- The final MLP (22 inputs → 2 hidden neurons → 1 output) reached **83.6% accuracy** and **89.3% recall** on the test set. It missed only 3 of the 28 patients with heart disease.
- **Standardizing the inputs was essential.** Without it, the model did not learn anything.
- **Bigger or deeper networks overfit** this small dataset. The small network generalised best.
- For medical screening, **recall** is the most important metric, because a missed patient (false negative) is the most serious error.

## Reference

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart Disease* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X
