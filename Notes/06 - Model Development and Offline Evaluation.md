# Chapter 06 - Model Development and Offline Evaluation

* Following data creation and feature engineering, model development is often considered the most enjoyable part of the process, allowing experimentation with various algorithms.
* This phase transforms hard work on data into a system whose predictions can be evaluated to measure success.
* Development is iterative; each cycle involves comparing performance against previous versions and assessing suitability for production.

## Model Selection and Training

* Selecting an algorithm requires strategic thinking due to limited time and compute resources; you cannot simply try every possible solution.
* While deep learning receives significant attention, "classical" ML algorithms (like collaborative filtering for recommendations or gradient-boosted trees for latency-sensitive classification) remain vital and are often used in tandem with neural networks.
* Model selection should consider not just accuracy metrics (like F1 or log loss) but also training data requirements, compute needs, inference latency, and interpretability.
* Knowledge of common ML tasks (e.g., knowing fraud detection is an anomaly detection problem) helps narrow down suitable algorithms quickly.

### Six Tips for Model Selection

* **Avoid the state-of-the-art trap:** Newer models may only perform better on static academic datasets and might be too slow, expensive, or complex for specific business needs.
* **Start with simplest models:** Simple models are easier to deploy, validate pipelines early, are easier to debug, and serve as a baseline for complex iterations.
* **Avoid human biases:** Engineers often favor architectures they are excited about, spending more time tuning them; ensure comparable setups when comparing different architectures.
* **Evaluate current vs. future performance:** Use learning curves to estimate if a model (like a neural network) might eventually outperform a currently better model (like a tree-based model) as more training data becomes available.
* **Evaluate trade-offs:** Consider typical trade-offs like false positives vs. false negatives, or higher accuracy vs. increased compute requirements and lower interpretability.
* **Understand model assumptions:** Every model approximates reality using assumptions (e.g., linear boundaries, independent and identically distributed data); knowing these helps evaluate suitability for a given use case.

## Ensembles

* Ensembles combine multiple base learners to improve performance, a technique nearly ubiquitous in winning Kaggle competition solutions.
* They are less favored in production due to complexity in deployment and maintenance, but are used when small performance boosts yield large financial gains (e.g., ad click-through rates).
* Ensembles work best when base learners are uncorrelated; if all models make identical predictions, the ensemble offers no benefit over an individual model.

### Types of Ensembles

* **Bagging (Bootstrap Aggregating):** Improves stability and reduces variance by training models independently on different random data samples (bootstraps) and averaging their predictions (e.g., Random Forest).
* **Boosting:** An iterative family of algorithms that converts weak learners to strong ones by weighting future samples based on previous misclassifications (e.g., Gradient Boosting Machines, XGBoost, LightGBM).
* **Stacking:** Involves training base learners and then training a "meta-learner" to combine their outputs into a final prediction.

## Experiment Tracking and Versioning

* Tracking is essential for managing the many architectures and hyperparameter configurations tested during development.
* **Experiment tracking** involves logging learning processes (loss curves, metrics, system performance like GPU utilization) to debug issues and compare results across different runs.
* **Versioning** logs details to recreate experiments; while code versioning is standard, data versioning is challenging due to large file sizes and difficulties in defining "diffs" for data.
* Aggressive tracking aids reproducibility, though nondeterminism in frameworks and hardware can still make perfect replication difficult.

## Debugging ML Models

* Debugging ML is frustrating because models often "fail silently"—code compiles and runs, but predictions are wrong without obvious error messages.
* The validation loop is slow; fixing a bug might require waiting hours for a model to retrain and converge.
* Failures stem from many sources: theoretical mismatches, implementation bugs, poor hyperparameters, data issues, or poor feature choices.

### Debugging Techniques

* **Start simple:** Gradually add components (e.g., start with a single RNN layer before stacking more) to isolate what helps or hurts performance.
* **Overfit a single batch:** After initial implementation, try to achieve perfect loss on a tiny amount of data; if the model can't overfit a small sample, the implementation likely has a bug.
* **Set a random seed:** Ensures consistency between runs, reducing randomness (like weight initialization or data shuffling) to make comparisons fair and errors reproducible.

## Distributed Training

* As models and datasets grow beyond the memory capacity of a single machine, training must be scaled across multiple machines.
* **Data parallelism:** The most common method; splits data across machines that train the same model and accumulate gradients.
    * *Challenge:* Synchronous Stochastic Gradient Descent (SGD) can be slowed by "straggler" machines, while asynchronous SGD can suffer from "gradient staleness".
* **Model parallelism:** Different components of the model are trained on different machines.
* **Pipeline parallelism:** Breaks computation into micro-batches, allowing different machines to process different stages of computation simultaneously to increase utilization.

## AutoML

* AutoML aims to automate finding ML algorithms, potentially replacing manual expert tuning with increased computation.
* **Soft AutoML (Hyperparameter Tuning):** Finds optimal non-learned parameters (e.g., learning rate, batch size) using methods like random search, grid search, and Bayesian optimization.
* **Hard AutoML (Architecture Search):** Attempts to automate finding the model architecture itself (e.g., Neural Architecture Search or NAS), typically using reinforcement learning or evolutionary algorithms to explore a discrete search space.

## Four Phases of ML Model Development

* **Phase 1: Before ML:** Start with non-ML solutions like simple heuristics (e.g., recommending most popular items) to establish a baseline.
* **Phase 2: Simplest ML models:** Use simple algorithms (logistic regression, k-NN) to validate data and frame the problem, giving visibility into how it works.
* **Phase 3: Optimizing simple models:** Improve the simple models via hyperparameter search, feature engineering, or ensembles.
* **Phase 4: Complex models:** Move to complex models only when simple ones reach their limits and significant use-case improvements are required.

## Model Offline Evaluation

* Proper evaluation methods are crucial for distinguishing good models from bad ones and convincing stakeholders to adopt ML.
* Ideally, development evaluation matches production evaluation, though production often lacks immediate ground truth labels.

### Baselines

* Evaluation metrics mean little without baselines to compare against (e.g., 90% accuracy is poor if the positive class appears 90% of the time).
* Useful baselines include:
    * **Random baseline:** What is the performance if predictions are made uniformly at random or following the label distribution? 
    * **Simple heuristic:** How does a basic non-ML rule perform (e.g., chronological ranking)? 
    * **Zero rule baseline:** Always predicting the most common class.
    * **Human baseline:** Necessary when the goal is automating human work or when user trust depends on matching human performance.
    * **Existing solutions:** New models must be compared against whatever system (business logic, third-party) they are intended to replace.

### Evaluation Methods

* **Perturbation tests:** Make small changes (noise) to test splits to see if the model is robust against noisy real-world data.
* **Invariance tests:** Ensure that changes to sensitive inputs that *shouldn't* affect the output (e.g., race or gender) indeed do not affect it, helping to detect bias.
* **Directional expectation tests:** Verify that changes to inputs cause predictable changes in outputs (e.g., increasing square footage should not decrease predicted house price).
* **Model calibration:** Measures if predicted probabilities match actual frequencies (e.g., if a model predicts 70% probability 100 times, the event should happen roughly 70 times). Crucial for risk assessment and accurate ranking.
* **Slice-based evaluation:** Assesses performance on specific data subsets rather than just aggregate metrics, which can hide biases or critical failures due to phenomena like Simpson's paradox.
    * Critical slices can be found via heuristics (domain knowledge), error analysis (manually checking misclassifications), or automated slice finder tools.

## Key Takeaways

* **Start Simple:** Always begin with the simplest possible baselines (heuristics, simple ML models) before moving to complex architectures to establish trust and valid comparison points.
* **Avoid SOTA Traps:** Don't automatically choose state-of-the-art models; they may be overkill, too slow for production, or perform worse on your specific noisy data than simpler options.
* **Evaluation Requires Baselines:** Metrics like accuracy or F1 score are meaningless without context; compare them against random, heuristic, or human baselines to determine true utility.
* **Debug by Overfitting:** A powerful debugging technique is trying to overfit a model on a tiny batch of data; failure to do so usually indicates an implementation bug.
* **Test for Robustness, Not Just Accuracy:** Use perturbation, invariance, and directional expectation tests to ensure the model isn't just memorizing training data but behaving logically.
* **Beware of Aggregated Metrics:** Use slice-based evaluation to uncover biases or failures in critical subgroups that are hidden by overall high performance metrics (Simpson's Paradox).
* **Track Everything:** Intensive experiment tracking and versioning are necessary to manage the iterative nature of model development and to debug silent failures.