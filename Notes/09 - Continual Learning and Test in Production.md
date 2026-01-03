# Chapter 9 - Continual Learning and Test in Production

* This chapter explains how to adapt machine learning models to the **data distribution shifts** discussed in Chapter 8.
* The primary solution is **continual learning**, which involves regularly updating ML models in production.
* The author argues that continual learning is largely an **infrastructural problem**.
* The chapter will cover a four-stage plan to implement continual learning , how to determine model retraining frequency , and the necessity of **"test in production"**.
* Testing in production is required because evaluating a model on a stationary (old) test set is insufficient when the model is being updated to adapt to a new, changing environment.
* It is a *proactive* process of evaluating a new model, whereas monitoring is a *passive* process of tracking the current model.

## Continual Learning

* Continual learning is often misunderstood as updating a model with every single incoming sample.
* This single-sample update approach is rare in practice for two reasons:
    1.  **Catastrophic Forgetting:** Neural networks are susceptible to abruptly forgetting past information when learning new, individual samples.
    2.  **Inefficiency:** Most hardware is optimized for batch processing, making single-sample training wasteful.
* In reality, companies implement continual learning by updating models in **micro-batches** (e.g., every 512 or 1,024 samples).
* The process involves a **champion model** (the current production model) and a **challenger model** (an updated replica).
* A replica of the champion is updated with new data to become the challenger, which is then evaluated. If the challenger performs better, it replaces the champion.
* The *frequency* of updates (e.g., every 5 minutes) is not the defining feature. Many companies don't need such high frequency if their models don't decay quickly or they lack sufficient new data .
* The key distinction of continual learning is the *manner* in which the model is retrained.

### Stateless Retraining vs. Stateful Training

* **Stateless Retraining:** The common approach where the model is trained from scratch on a new dataset (e.g., all data from the last three months).
* **Stateful Training:** The model continues training from its last saved state (a checkpoint) using only new data (e.g., data from the last day). This is also known as fine-tuning or incremental learning.
* Stateful training is more efficient, allowing models to converge faster with less data and significantly less compute power. Grubhub, for example, reduced training compute costs 45-fold by switching from daily stateless to daily stateful training.
* A key (and often overlooked) benefit of stateful training is that data samples are only used once, meaning data may not need to be stored, which helps with privacy concerns.
* Even with stateful training, models are still occasionally retrained from scratch to re-calibrate.
* Continual learning is about having the infrastructure to allow *both* methods, making training frequency a "knob to twist".

### Model Iteration vs. Data Iteration

* The text identifies two types of model updates:
    1.  **Model Iteration:** Changing the model architecture or adding/removing features.
    2.  **Data Iteration:** Refreshing the model with new data while keeping the architecture and features the same.
* Currently, stateful training (fine-tuning) is almost exclusively used for **data iteration**. Model iteration still requires training from scratch.

## Why Continual Learning?

* **1. Combat Data Distribution Shifts:** This allows models to adapt to sudden, unexpected changes.
    * *Example:* A ride-sharing app's pricing model must adapt quickly to a sudden demand surge from a local event. If it doesn't, riders face long waits and the company loses revenue .
* **2. Adapt to Rare Events:** For events like Black Friday, historical data is insufficient. The model must learn *throughout the day* with fresh data to improve performance.
* **3. Overcome the Continuous Cold Start Problem:**
    * The **cold start problem** refers to making predictions for new users with no history.
    * **Continuous cold start** is a broader issue affecting existing users who, for example, switch devices, aren't logged in, or use the service very infrequently (e.g., booking flights) .
    * Continual learning allows models to adapt *within a user's session*, providing relevant recommendations quickly. TikTok is a key example of this.

## Continual Learning Challenges

* **1. Fresh Data Access Challenge:**
    * To update frequently, you need fresh data. Pulling from data warehouses is often too slow.
    * A faster alternative is to pull data directly from **real-time transports** (like Kafka) *before* it's warehoused.
    * The main bottleneck is often **labeling speed**.
    * The best tasks for continual learning have **natural labels** with **short feedback loops** (e.g., ad clicks, recommendations).
    * These labels must be extracted via **label computation** (e.g., joining a "click" event with a "recommendation" event), which can be slow if done in batch . Using stream processing to extract labels in real-time is much faster.
* **2. Evaluation Challenge:**
    * This is the **biggest challenge**. How do you ensure the newly updated model is safe to deploy?.
    * The risk of failure is amplified in continual learning for two reasons:
        1.  More frequent updates mean more opportunities for a bad update to fail.
        2.  Models learning online are more susceptible to **adversarial attacks** or manipulation.
    * The 2016 **Microsoft Tay chatbot** is a famous example. Trolls fed it offensive data, and it began posting racist tweets within 16 hours, forcing a shutdown .
    * Evaluation itself can be a bottleneck. An A/B test for a fraud model (an imbalanced task) might need two weeks to gather enough data, limiting model updates to that same two-week cycle .
* **3. Algorithm Challenge:**
    * This is a "softer" challenge affecting specific model types.
    * **Neural networks** are easy to update incrementally.
    * **Matrix-based** (e.g., collaborative filtering) and **tree-based** models are difficult to update statefully. They often require the entire dataset to be recomputed, which is slow and expensive.
    * Feature scaling statistics (like mean or variance) also fluctuate wildly if computed on small, new batches of data, making "online" (running) statistic computation necessary.

## Four Stages of Continual Learning

* This section describes the typical evolution of a company's ML update infrastructure.
* **Stage 1: Manual, Stateless Retraining**
    * The team's focus is on building *new* models, not maintaining old ones.
    * Updates are manual, ad-hoc, and very infrequent (e.g., every 6-12 months).
    * The process is painful, manual, and error-prone, often causing bugs when production code doesn't match training code.
* **Stage 2: Automated Retraining**
    * Priority shifts to maintaining existing models.
    * The manual process from Stage 1 is automated with a script, usually run on a fixed schedule (e.g., nightly) as a batch job.
    * This stage requires three key infrastructure pieces: a **scheduler** (like Airflow) , **automated data pipelines** (often the hardest part) , and a **model store** (like MLflow).
* **Stage 3: Automated, Stateful Training**
    * The team implements **stateful training** (fine-tuning) to avoid the high cost of training from scratch every time.
    * The automated script is modified to load the *previous checkpoint* before training on new data.
    * This requires a **mindset change** away from the "train from scratch" norm  and a robust **model lineage** system to track which model was updated with what data.
* **Stage 4: Continual Learning**
    * The "holy grail" stage. Model updates are no longer on a *fixed schedule*.
    * Updates are **triggered automatically** based on specific events.
    * **Common Triggers:**
        * **Time-based:** e.g., every 5 minutes.
        * **Performance-based:** e.g., whenever model accuracy plummets.
        * **Volume-based:** e.g., whenever new labeled data increases by 5%.
        * **Drift-based:** e.g., whenever a major data distribution shift is detected.
    * This stage requires a solid **monitoring solution** (to provide reliable triggers)  and a solid **evaluation pipeline** (to test the triggered update).

## How Often to Update Your Models

* The answer depends on the **"value of data freshness"**.
* You can quantify this value by running an experiment: train several models on data from different time windows (e.g., Model A on Jan-June data, Model B on April-Sept data) and test them *all* on a single, recent test set (e.g., December data).
* The performance difference shows the gain from using fresher data. Facebook did this and found a significant-enough gain to move from weekly to daily retraining for ad-click prediction.
* You must also balance **model iteration vs. data iteration**. If refreshing your data daily gives a 1% boost for minimal cost, it's a better use of resources than a 100x compute-cost model architecture change that *also* gives a 1% boost.

## Test in Production

* Offline evaluation on static test splits or **backtests** (testing on recent data) is not sufficient. A recent backtest, for example, could be corrupted.
* The only way to truly know if a model will perform well is to deploy it and test it with live data.
* This section covers five techniques for doing this safely.

### Key Techniques

* **1. Shadow Deployment**
    * The candidate model is deployed in parallel with the existing model.
    * Live traffic is routed to *both* models, but only the *existing* model's prediction is shown to the user.
    * The new model's predictions are logged for offline analysis.
    * **Pro:** Very safe; zero risk to the user.
    * **Con:** Very expensive; it doubles inference compute costs.
* **2. A/B Testing**
    * A randomized experiment to compare two variants (A: existing model, B: candidate model).
    * A portion of live traffic is randomly routed to Model B, while the rest goes to Model A.
    * It requires a sufficient number of samples to determine if the performance difference is **statistically significant**.
* **3. Canary Release**
    * A technique to *slowly* roll out a new model (the "canary") to a small subset of users.
    * If the canary's performance is good, its traffic is gradually increased.
    * If its metrics degrade, the canary is **aborted**, and all traffic reverts to the existing model.
    * This continues until the canary either serves 100% of traffic or is aborted.
* **4. Interleaving Experiments**
    * Primarily used for ranking and recommendation systems.
    * Instead of splitting *users* (like A/B testing), a single user is shown a *mixed list* of results from both Model A and Model B.
    * The winning model is determined by which recommendations the user *prefers* (i.e., clicks on).
    * Netflix found this method identifies the best algorithm with a **much smaller sample size** than traditional A/B testing.
* **5. Bandits**
    * An algorithm that balances **exploitation** (using the model that seems best) with **exploration** (trying other models that *might* be better).
    * Unlike A/B testing, which is *stateless*, bandits are **stateful**. They use a model's *current performance* to dynamically route traffic.
    * Bandits are significantly more **data-efficient** than A/B tests. They find the best model faster and reduce opportunity cost by routing more traffic to the better model *sooner*.
    * One experiment showed a bandit needed <12,000 samples to find a winner, while an A/B test needed >630,000.
    * **Con:** Much harder to implement than A/B testing because they require a complex, stateful system to track real-time performance.
* **Final Note on Evaluation:** A good evaluation pipeline isn't just about *what* tests to run, but *who* runs them. The ad-hoc, biased process of data scientists testing their own models  should be replaced with a clear, automated, and standardized pipeline (like CI/CD) to ensure model quality.

## Key Takeaways

* **Stateful vs. Stateless:** The key to efficient continual learning is moving from **stateless retraining** (training from scratch) to **stateful training** (fine-tuning from a checkpoint), which is vastly more efficient in terms of data and compute.
* **Why Bother?** Continual learning is crucial for adapting to sudden data shifts (e.g., event surges), rare events (e.g., Black Friday), and solving the "continuous cold start" problem for new or infrequent users.
* **The 4 Stages:** Companies typically mature from (1) Manual, stateless retraining $\rightarrow$ (2) Automated, stateless retraining $\rightarrow$ (3) Automated, stateful training $\rightarrow$ (4) Trigger-based continual learning.
* **Top Challenges are Infrastructural:** The biggest blockers are not algorithms. They are **fresh data access** (especially real-time label computation) and, most importantly, **robust evaluation**.
* **Evaluation is the True Bottleneck:** The hardest part of continual learning is safely evaluating the new model. This "test in production" step (e.g., a 2-week A/B test) often becomes the bottleneck that dictates the maximum update frequency.
* **Test in Production Toolbox:** You must move beyond static test sets. Key techniques include **Shadow Deployment** (safest), **A/B Testing** (most common), **Canary Release** (slow rollout), **Interleaving** (efficient for rankers), and **Bandits** (most data-efficient).
* **Bandits > A/B Testing (in efficiency):** Bandits are much more data-efficient than A/B tests because they are *stateful*. They dynamically send more traffic to the winning model, reducing opportunity cost and finding a winner with far less data.
* **Automate Evaluation:** A standardized, automated evaluation pipeline (like CI/CD for software) is essential to remove the bias and ad-hoc nature of data scientists testing their own models.