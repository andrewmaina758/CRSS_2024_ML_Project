How to Run the Random Forest Model

1. Overview

This section runs the Random Forest model to predict whether a crash involves an injury (injury_involved).

It compares two feature sets:

* Context: Uses context-related features.
* Combined: Uses the combined feature set.

It also tests two different Random Forest configurations.

2. Requirements

Make sure the following Python libraries are installed:

pip install numpy pandas scikit-learn

3. Before Running the Model

Run the previous notebook cells first. The model depends on variables and functions defined earlier:

* development: Development dataset.
* folds: Five-fold cross-validation assignments.
* SEED: Random seed.
* CONTEXT and COMBINED: Feature lists.
* NUMERIC_CONTEXT and NUMERIC_COMBINED: Numeric feature lists.
* weighted_brier(): Function used to calculate the weighted Brier score.

The dataset must also be loaded and prepared before running the Random Forest section.

4. Running the Model

Run the Random Forest code cells in order.

The model will:

1. Prepare numerical and categorical features.
2. Train two Random Forest configurations.
3. Perform five-fold cross-validation.
4. Generate out-of-fold predictions.
5. Calculate weighted Brier scores.
6. Select the best configuration for each feature set.
7. Calculate additional evaluation metrics.

5. Understanding the Results

The model produces two main result tables:

rf_results

* Compares the different Random Forest configurations.
* Displays their pooled weighted Brier scores.
* Lower Brier scores indicate better probability predictions.

rf_secondary

* Reports additional performance metrics for the best configuration of each feature set.
* Includes ROC-AUC, Average Precision, Precision, Recall, and F1-score.

6. Important Notes

* Run the notebook cells in order to avoid undefined variables.
* Make sure the dataset is available at the path expected by the data-loading section.
* The model uses injury_involved as its target variable.
* The random seed is used to make results reproducible.
