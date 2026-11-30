# COMP3122 Assignment 2 — Complete Guide

**Applied Data Science · Brake-pad inspection modelling**

This guide walks you through every part of the notebook the way a 3rd-year student would approach it. The completed student-style notebook is in `COMP3122-A2_completed_student.ipynb`.

---

## Before you start

1. Read the memo at the top of the notebook. The manager cares about two things:
   - Missing a bus that is below the 3.0 mm safety limit is expensive ($4,000).
   - Pulling in a bus that is fine is cheap ($250).
2. Run the **Setup** cell first. It loads `inspections`, defines `FEATURES`, the two costs, the list of thresholds, and the empty `results` dictionary.
3. Work through the parts in order. Later parts use variables created earlier.
4. After each part, run the grey **Validate** cells. They print `ok` when that part is correct.
5. Do not reassign `inspections`. Do not change the grey cells.

---

## Part A — The fleet and the picture (15 marks)

**Goal:** Describe the data and show the pattern the models will learn.

### Steps

1. **Number of inspections**
   ```python
   n_inspections = len(inspections)
   ```

2. **Share below the limit** (3 decimals)
   ```python
   below = inspections["pad_mm"] < 3.0
   share_below_limit = round(below.mean(), 3)
   ```

3. **Depot with the highest share below the limit**
   The brief says not to use `groupby`. Loop over the unique depot names:
   ```python
   depot_shares = {}
   for d in inspections["depot"].unique():
       rows = inspections[inspections["depot"] == d]
       depot_shares[d] = (rows["pad_mm"] < 3.0).mean()
   depot_most_below_limit = max(depot_shares, key=depot_shares.get)
   ```

4. **Scatter plot**
   ```python
   fig, ax = plt.subplots()
   ax.scatter(inspections["km_since_service"], inspections["pad_mm"], alpha=0.6)
   ax.axhline(3.0, color="red", linestyle="--", label="3.0 mm safety limit")
   ax.set_title("Pad thickness vs kilometres since last service")
   ax.set_xlabel("Kilometres since last brake service (km)")
   ax.set_ylabel("Pad thickness (mm)")
   ax.legend()
   ```
   Store the Axes object as `results["ax_wear"] = ax`. The tests read the Axes, not the image.

### Store
```python
results["n_inspections"] = n_inspections
results["share_below_limit"] = share_below_limit
results["depot_most_below_limit"] = depot_most_below_limit
results["ax_wear"] = ax
```

---

## Part B — How fast do pads wear? (15 marks)

**Goal:** Fit a linear regression that predicts `pad_mm` from the six features and check the team’s claim about old buses.

### Steps

1. **Exact split** (must match the brief)
   ```python
   from sklearn.model_selection import train_test_split
   X_train, X_test, y_train, y_test = train_test_split(
       inspections[FEATURES], inspections["pad_mm"],
       test_size=0.2, random_state=42
   )
   ```

2. **Fit the model on training rows only**
   ```python
   from sklearn.linear_model import LinearRegression
   lin_model = LinearRegression()
   lin_model.fit(X_train, y_train)
   ```

3. **Test metrics**
   ```python
   from sklearn.metrics import r2_score, mean_squared_error
   y_pred = lin_model.predict(X_test)
   test_r2 = round(r2_score(y_test, y_pred), 3)
   rmse_mm = round(np.sqrt(mean_squared_error(y_test, y_pred)), 3)
   ```

4. **Coefficients**
   - `mm_per_10000km` is the **positive** amount of pad lost per 10 000 km:
     ```python
     km_coef = lin_model.coef_[FEATURES.index("km_since_service")]
     mm_per_10000km = round(-km_coef * 10000, 3)
     ```
   - `mm_per_year_of_age` keeps the sign of the age coefficient:
     ```python
     age_coef = lin_model.coef_[FEATURES.index("bus_age_years")]
     mm_per_year_of_age = round(age_coef, 3)
     ```

5. **`age_drives_wear`**
   The team believes old buses wear pads faster. Compare the effect of moving age from 1 to 15 years with the typical effect of the other features:
   ```python
   age_swing = abs(age_coef * 14)
   other_swings = []
   for i, col in enumerate(FEATURES):
       if col != "bus_age_years":
           span = inspections[col].max() - inspections[col].min()
           other_swings.append(abs(lin_model.coef_[i] * span))
   age_drives_wear = (age_coef < 0) and (age_swing >= 0.25 * np.median(other_swings))
   ```

### Store
```python
results["lin_model"] = lin_model
results["test_r2"] = test_r2
results["rmse_mm"] = rmse_mm
results["mm_per_10000km"] = mm_per_10000km
results["mm_per_year_of_age"] = mm_per_year_of_age
results["age_drives_wear"] = bool(age_drives_wear)
```

---

## Part C — Two classifiers (15 marks)

**Goal:** Turn the problem into classification (below limit = 1) and compare KNN and logistic regression against a “always fine” baseline.

### Steps

1. **Binary labels** (same split as Part B)
   ```python
   y_train_cls = (y_train < 3.0).astype(int)
   y_test_cls = (y_test < 3.0).astype(int)
   ```

2. **Scale features** (fit the scaler on training data only)
   ```python
   from sklearn.preprocessing import StandardScaler
   scaler = StandardScaler()
   X_train_scaled = scaler.fit_transform(X_train)
   X_test_scaled = scaler.transform(X_test)
   ```

3. **Fit the two models**
   ```python
   from sklearn.neighbors import KNeighborsClassifier
   from sklearn.linear_model import LogisticRegression
   knn_model = KNeighborsClassifier(n_neighbors=5)
   knn_model.fit(X_train_scaled, y_train_cls)
   log_model = LogisticRegression(max_iter=1000)  # raise max_iter if needed
   log_model.fit(X_train_scaled, y_train_cls)
   ```

4. **Baseline and metrics**
   ```python
   from sklearn.metrics import accuracy_score, precision_score, recall_score
   baseline_pred = np.zeros(len(y_test_cls), dtype=int)  # always “fine”
   knn_pred = knn_model.predict(X_test_scaled)
   log_pred = log_model.predict(X_test_scaled)
   ```
   Round each score to 3 decimals.

### Store
```python
results["scaler"] = scaler
results["knn_model"] = knn_model
results["log_model"] = log_model
results["baseline_accuracy"] = round(accuracy_score(y_test_cls, baseline_pred), 3)
results["knn_accuracy"] = round(accuracy_score(y_test_cls, knn_pred), 3)
results["knn_recall"] = round(recall_score(y_test_cls, knn_pred), 3)
results["log_accuracy"] = round(accuracy_score(y_test_cls, log_pred), 3)
results["log_precision"] = round(precision_score(y_test_cls, log_pred), 3)
results["log_recall"] = round(recall_score(y_test_cls, log_pred), 3)
```

---

## Part D — Which model costs least (15 marks)

**Goal:** Count misses and false pull-ins for each model and compute the dollar cost.

### Definitions
- **Miss**: bus is below the limit (`y_true == 1`) but the model did not flag it (`y_flag == 0`). Cost = $4,000.
- **Pull-in**: model flagged the bus (`y_flag == 1`) but it was not below the limit (`y_true == 0`). Cost = $250.

### Steps

1. **Helper function** (optional but tidy)
   ```python
   def count_misses_and_pullins(y_true, y_flag):
       y_true = np.asarray(y_true)
       y_flag = np.asarray(y_flag)
       misses = ((y_true == 1) & (y_flag == 0)).sum()
       pullins = ((y_true == 0) & (y_flag == 1)).sum()
       return int(misses), int(pullins)
   ```

2. **Flags**
   ```python
   flag_linear = (y_pred < 3.0).astype(int)   # predicted thickness under 3 mm
   flag_knn = knn_pred
   flag_logistic = log_pred
   ```

3. **Costs**
   ```python
   cost_linear = misses_linear * COST_MISS + pullins_linear * COST_PULL
   # same for knn and logistic
   ```

4. **Cheapest model**
   ```python
   costs = {"linear_regression": cost_linear, "knn": cost_knn, "logistic_regression": cost_logistic}
   best_default_model = min(costs, key=costs.get)
   ```

### Store
All the misses, costs, and `best_default_model` (exact string).

---

## Part E — Moving the threshold (20 marks)

**Goal:** Use logistic regression’s probabilities and try every threshold in `THRESHOLDS`. Find the cheapest one and describe the trade-off versus 0.5.

### Steps

1. **Probabilities** (class 1 = below limit)
   ```python
   p_below = log_model.predict_proba(X_test_scaled)[:, 1]
   ```

2. **Loop over thresholds**
   ```python
   cost_by_threshold = {}
   for t in THRESHOLDS:
       flag = (p_below >= t).astype(int)
       misses, pullins = count_misses_and_pullins(y_test_cls, flag)
       cost = misses * COST_MISS + pullins * COST_PULL
       cost_by_threshold[t] = cost
   ```

3. **Best threshold and trade-off**
   ```python
   best_threshold = min(cost_by_threshold, key=cost_by_threshold.get)
   extra_pullins = pullins_at_best - pullins_at_05
   misses_avoided = misses_at_05 - misses_at_best
   saving_vs_default = cost_at_05 - cost_at_best
   ```

### Store
`p_below`, `cost_by_threshold` (dict), `best_threshold`, and the three trade-off numbers.

---

## Part F — What you would tell the manager (10 marks)

**Goal:** Answer four judgment questions using the numbers you already have.

1. **`accuracy_fell`**
   ```python
   acc_05 = accuracy_score(y_test_cls, (p_below >= 0.5).astype(int))
   acc_best = accuracy_score(y_test_cls, (p_below >= best_threshold).astype(int))
   accuracy_fell = bool(acc_best < acc_05)
   ```

2. **`zero_misses_guaranteed`**
   Always `False`. Performance on 240 test buses does not guarantee zero misses next year.

3. **`best_threshold_if_miss_cost_halved`**
   Redo the Part E loop with miss cost = 2000 instead of 4000. Report the cheapest threshold.

4. **`recommendation`**
   Compare the four options on the 240 test buses:
   - `"linear_regression_at_3mm"` → `results["cost_linear"]`
   - `"knn"` → `results["cost_knn"]`
   - `"logistic_at_default"` → `results["cost_logistic"]`
   - `"logistic_at_best_threshold"` → `results["cost_by_threshold"][best_threshold]`
   Choose the string with the lowest cost.

---

## AI Usage Declaration (10 marks)

Fill the `declaration` dictionary completely.

- If you did **not** use AI: set `used_ai` to `False`, give your name and 9-digit student number, set both statements to `True`, and leave the lists empty.
- If you **did** use AI: list the tools and purposes with the exact strings shown, describe what AI produced, and how you reviewed it.

Both `accurate_and_truthful` and `own_work` must be `True`.

---

## Final checklist

1. Kernel → Restart Kernel and Run All Cells.
2. Every Validate cell prints `ok`.
3. AI Usage Declaration is complete.
4. Do not copy-paste cells; add new cells with `+` if you need to experiment.
5. Submit through Nbgrader → Assignment List.

Late penalty: 20 marks per started day, down to 0 after five days.
