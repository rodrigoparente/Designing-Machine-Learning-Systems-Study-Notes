# Chapter 05 - Feature Engineering

* Feature engineering is often the most significant factor in boosting model performance once a workable model is in place, frequently outperforming algorithmic techniques like hyperparameter tuning.
* Even state-of-the-art model architectures can perform poorly without a good set of features.
* A major part of ML engineering and data science roles involves developing new, useful features.

## Learned Features Versus Engineered Features

* Deep learning, sometimes called feature learning, promises to automate feature extraction, reducing the need for handcrafted features.
* While deep learning has automated many tasks—such as replacing manual text processing (lemmatization, n-grams) with simple tokenization—it hasn't fully eliminated the need for feature engineering.
* Production ML systems often require data beyond raw text or images, such as user account age, engagement metrics, or context, which still require manual engineering.
* Domain-specific tasks, like fraud detection, heavily rely on subject matter expertise to develop useful features.

## Common Feature Engineering Operations

Standard techniques have been developed to streamline feature engineering due to its ubiquity in ML projects.

### Handling Missing Values

* Not all missing values are equal; they generally fall into three categories:
    * **Missing not at random (MNAR):** The value is missing because of the true value itself (e.g., high-income earners not disclosing income).
    * **Missing at random (MAR):** The value is missing due to another observed variable (e.g., a specific gender preferring not to disclose age).
    * **Missing completely at random (MCAR):** There is no pattern to the missing data; this is rare in practice.
* **Deletion:**
    * Column deletion removes variables with too many missing values but risks losing important correlated information.
    * Row deletion removes samples with missing values; this works only if data is MCAR and the percentage of affected samples is very small (e.g., <0.1%).
    * Deleting rows when data is MNAR can remove critical signals, and deleting when data is MAR can introduce bias (e.g., removing all respondents of one gender).
* **Imputation:**
    * Missing values can be filled with defaults (e.g., empty strings), mean, median, or mode.
    * Avoid filling missing values with possible valid values (like filling missing "number of children" with 0), as the model cannot distinguish between missing data and actual data.

### Scaling

* Features with larger ranges (e.g., annual income) might be given undue importance by models over features with smaller ranges (e.g., age), regardless of their actual predictive utility.
* Scaling puts features into similar ranges, often boosting performance, especially for classical algorithms like gradient-boosted trees and logistic regression.
* Common techniques include min-max scaling to a [0, 1] or [-1, 1] range, and standardization (zero mean, unit variance) for normally distributed variables.
* Log transformation can be used to mitigate skewness in feature distributions.
* Scaling often requires global statistics (min, max, mean), making it a common source of data leakage if not handled correctly.

### Discretization

* Also known as quantization or binning, this process turns continuous features into discrete buckets (e.g., grouping incomes into "lower," "middle," and "upper").
* It simplifies the learning task for models by focusing on fewer categories, which can be helpful when training data is limited.
* A downside is introducing discontinuities at bucket boundaries, treating very similar values (e.g., $34,999 vs. $35,000) as completely different categories.

### Encoding Categorical Features

* While static categories (e.g., age brackets) are easy to handle, production environments often have dynamic categories (e.g., new Amazon brands, new user accounts) that can crash models if unseen during training.
* Standard solutions like creating an "UNKNOWN" category for new items can lead to poor performance because the model treats all new, potentially high-value items as generic "unknowns".
* **The Hashing Trick:** A solution where a hash function generates a hashed value for each category, which becomes its index.
    * Allows fixing the number of encoded values in advance without knowing all possible categories.
    * Collisions (two categories getting the same index) can occur, but a large enough hash space minimizes the performance impact.

### Feature Crossing

* Combines two or more features to generate new ones (e.g., combining "marital status" and "number of children"), helping models learn nonlinear relationships.
* This is essential for models that struggle with nonlinear relationships, like linear and logistic regression, and can also speed up learning in neural networks.
* Caveats include potentially exploding the feature space (requiring more data) and causing overfitting.

### Discrete and Continuous Positional Embeddings

* Models that process data in parallel (like transformers) require explicit positional encoding to understand sequence order, unlike sequential models like RNNs.
* Positions are typically handled via embeddings rather than absolute numbers to maintain unit-variance inputs.
* Positional embeddings can be **learned** (updated during training) or **fixed** (predefined using functions like sine and cosine).
* **Fourier features** are a generalized form of fixed positional embeddings used for continuous coordinates, such as 3D object surfaces.

## Data Leakage

* Data leakage occurs when label information "leaks" into features used for predictions, but this information is not available during actual inference.
* It leads to overly optimistic performance during evaluation but unexpected failures in production.
* Common causes include:
    * **Splitting randomly instead of by time:** In time-correlated data (e.g., stock prices, music trends), random splitting leaks future information into the training set.
    * **Scaling before splitting:** Using global statistics from the entire dataset (including the test split) to scale features leaks test set distribution information into the training process.
    * **Improper missing value handling:** Filling missing values using statistics (mean/median) from the entire dataset instead of just the train split.
    * **Data duplication:** Failing to remove duplicates before splitting can result in the same samples appearing in both train and test sets.
    * **Group leakage:** Strongly correlated examples (e.g., multiple scans of the same patient, photos taken milliseconds apart) are split between train and test sets.
    * **Data generation process:** Artifacts from how data was collected (e.g., a specific CT machine used only for severe cases) can become unintended predictors.
* Detecting leakage involves monitoring features for unusually high correlations with the target and conducting ablation studies to see if removing a feature causes drastic performance drops.

## Engineering Good Features

* Adding features generally improves performance, but too many can lead to data leakage, overfitting, increased memory requirements, higher inference latency, and technical debt.
* Unused or harmful features should be removed to help models learn faster and prioritize good features.
* **Feature Importance:**
    * Measures how much a model's performance deteriorates if a feature is removed.
    * Can be measured using built-in functions (e.g., in XGBoost) or model-agnostic methods like SHAP, which also shows a feature's contribution to specific predictions.
    * Typically, a small number of top features account for the majority of total importance.
* **Feature Generalization:**
    * Features must generalize to unseen data; identifiers (like comment IDs) are not generalizable, though user identifiers might be.
    * **Coverage:** The percentage of samples containing the feature. Low coverage often means low generalizability unless the missingness itself is a strong signal.
    * **Distribution:** If the distribution of feature values in the training set does not overlap with the test set (e.g., training only on weekdays, testing on weekends), the feature may hurt performance.
    * There is often a trade-off between generalization and specificity (e.g., "hour of day" is specific, while "is rush hour" is more generalizable).

## Key Takeaways

* **Features > Algorithms:** Good features often provide a larger performance boost than complex model architectures or hyperparameter tuning.
* **Deep Learning isn't Magic:** While it automates some feature extraction (like raw text processing), significant manual feature engineering is still required for most production systems.
* **Know Your Missing Data:** Identifying if data is MNAR, MAR, or MCAR is crucial, as poor handling (deletion or naive imputation) can introduce severe bias.
* **Beware of Leakage:** Data leakage is a pervasive, often non-obvious problem that leads to spectacular production failures after successful evaluations.
* **Split by Time:** For any time-correlated data, always split training and test data chronologically, not randomly, to prevent leaking future information.
* **Split *Then* Process:** Operations that use global statistics—like scaling, normalizing, and imputing—must be calculated solely on the training split to avoid leakage.
* **The Hashing Trick:** This is a vital technique for handling dynamic, ever-growing categorical features in production without crashing models.
* **Feature hygiene:** Too many features create technical debt and latency; regularly evaluate feature importance and generalization, removing those that no longer add value.