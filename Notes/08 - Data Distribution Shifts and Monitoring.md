# Chapter 08 - Data Distribution Shifts and Monitoring

* The chapter opens with a story of a grocery inventory prediction model that performed well at deployment but failed a year later due to overestimating and underestimating demand.
* This illustrates a critical lesson: **deploying a model isn't the end of the process**. A model's performance naturally degrades over time, which requires continuous monitoring and updates.
* This chapter focuses on why models fail, with a deep dive into **data distribution shifts** (when production data diverges from training data) and how to monitor for them.

## Causes of ML System Failures

* An ML system failure occurs when the system violates either its **operational expectations** (like latency) or its **ML performance expectations** (like accuracy).
* Operational failures (e.g., a 404 error) are easy to detect. ML performance failures (e.g., a subtly incorrect translation) are hard to detect, meaning **ML systems often "fail silently"**.
* Failures are broken into two main types:

### Software System Failures

* These are traditional engineering problems that are not specific to ML.
* Examples include:
    * **Dependency failure:** A software package your system relies on breaks.
    * **Deployment failure:** Accidentally deploying an old model version or having incorrect permissions.
    * **Hardware failures:** CPUs or GPUs malfunctioning.
    * **Downtime:** A server or hosted service (like AWS) crashing.
* A Google study found that 60 out of 96 major ML pipeline breakages were caused by these non-ML issues, often related to distributed systems or data pipelines.
* This highlights that "ML engineering is mostly engineering, not ML".

### ML-Specific Failures

* These failures are unique to ML systems and are often harder to detect and fix. Key examples include:

* **Production data differing from training data**
    * Models learn the *distribution* of training data and assume unseen data comes from the same distribution.
    * This assumption fails for two reasons:
        1.  It's very hard to create a training dataset that perfectly represents the complexity of real-world data. This gap causes **train-serving skew**: a model that works well in development (on test data) but performs poorly in production.
        2.  The real world is not stationary; data distributions shift over time. This causes a model's performance to degrade after deployment.
    * Shifts can be sudden (e.g., a new event), gradual (e.g., cultural trends), or seasonal (e.g., winter vs. summer).
    * A large percentage of *perceived* data shifts are actually just internal bugs, like missing values being inputted incorrectly.

* **Edge cases**
    * These are extreme data samples that cause a model to make catastrophic mistakes.
    * A self-driving car that is 99.99% safe is still unusable if the 0.01% failures are fatal.
    * This also applies to brand risk, like a chatbot that sometimes outputs racist content.
    * **Outlier vs. Edge Case:** An **outlier** is a data point that differs significantly from others. An **edge case** is a data point where the model performs significantly worse. An outlier is not an edge case if the model can still handle it correctly.

* **Degenerate feedback loops**
    * This occurs when a system's outputs are used to generate its future inputs, which in turn influence its future outputs.
    * The model's own predictions influence the feedback it receives, creating a biased loop.
    * **Example (Recommender System):** A song is ranked slightly higher -> it gets more clicks *because* it's shown first -> the system sees these clicks as positive feedback -> the system ranks the song even higher. This leads to popularity bias and filter bubbles.
    * **Example (Hiring Model):** A model learns "Feature X" (e.g., "graduated from Stanford") predicts success. It recommends candidates with X, so recruiters only interview people with X, and the company only hires people with X. This feedback makes the model put *even more* weight on Feature X, amplifying bias.
    * **Detecting Loops:** Hard to detect offline. Online, it can be spotted by measuring the *diversity* of the system's outputs. If predictions become more homogeneous over time, a feedback loop is likely.
    * **Correcting Loops:**
        1.  **Randomization:** Introduce randomness by showing users random items (as TikTok does with new videos) to gather unbiased feedback.
        2.  **Positional Features:** Add the *position* of the item (e.g., "was_1st_recommendation: True/False") as a feature during training. This allows the model to learn the bias of position itself.

## Data Distribution Shifts

* This section provides a formal look at data shifts, which occur when the **source distribution** (training data) and **target distribution** (inference data) are different.
* Understanding the *type* of shift is mostly for research; in production, the goal is simply to *handle* the shift.
* The types are defined using the joint distribution $P(X,Y)$, where $X$ is the input and $Y$ is the output.

### Types of Data Distribution Shifts

* **Covariate Shift**
    * **Definition:** $P(X)$ changes, but $P(Y|X)$ remains the same.
    * **Meaning:** The distribution of *inputs* changes, but the *relationship* between inputs and outputs stays the same.
    * **Example:** A breast cancer model is trained on data with many women over 40. In production, it sees fewer women over 40 (so $P(X)$ changes). However, the *probability* of cancer *given* a specific age (the relationship, $P(Y|X)$) is unchanged.
* **Label Shift**
    * **Definition:** $P(Y)$ changes, but $P(X|Y)$ remains the same.
    * **Meaning:** The overall distribution of the *output labels* changes, but the *inputs* associated with a specific label do not.
    * **Example:** A new drug reduces the overall rate of breast cancer ($P(Y)$ changes). However, the age distribution *of those who still get cancer* ($P(X|Y)$) remains the same.
* **Concept Drift**
    * **Definition:** $P(Y|X)$ changes, but $P(X)$ remains the same.
    * **Meaning:** The *relationship* between inputs and outputs fundamentally changes. The "same input" now leads to a "different output".
    * **Example:** Before COVID, a 3-bedroom apartment in SF ($X$) cost \$2M ($Y$). After COVID, the *same apartment* ($X$) costs \$1.5M ($Y$). The features $X$ are the same, but their mapping to the output $Y$ has changed. This is often seasonal (e.g., weekend vs. weekday pricing).

### General Data Distribution Shifts

* Other shifts include:
* **Feature Change:** The features themselves change. This can be a bug (e.g., a feature becomes all NaNs) or a schema change (e.g., "age" feature changes from years to months).
* **Label Schema Change:** The set of possible $Y$ values changes.
    * *Regression:* The range of a credit score changes from 300-850 to 250-900.
    * *Classification:* A new class is added (e.g., a new disease) or a class is split (e.g., "NEGATIVE" becomes "SAD" and "ANGRY"). This often requires relabeling data and retraining the model from scratch.

## Detecting Data Distribution Shifts

* A shift is only a problem if it causes performance to degrade.
* **The most direct method** is to monitor accuracy-related metrics (F1, AUC, etc.). However, this requires ground truth labels, which are often unavailable or delayed in production.
* **When labels are unavailable**, the most common approach is to monitor the input distribution $P(X)$, specifically the feature distributions.

### Techniques for Detection

* **Statistical Methods**
    * **Simple Statistics:** Compare basic stats (min, max, mean, median, variance, quantiles) of the inference data to the training data. This is a good start but not sufficient; similar stats don't guarantee the distributions are the same.
    * **Two-Sample Hypothesis Test:** A statistical test (e.g., **Kolmogorov-Smirnov (KS) test**) to determine if two data samples come from the same distribution.
    * A "statistically significant" difference implies a shift has occurred.
    * *KS Test Drawback:* It only works for 1-dimensional data. This is fine for monitoring a single prediction or label, but not for high-dimensional feature inputs.
    * *Recommendation:* For high-dimensional data, it's best to use dimensionality reduction *before* applying a two-sample test.

### Time Scale Windows

* When monitoring for temporal (time-based) shifts, the *time window* used for comparison is critical.
* An event on "Day 15" might look like a shift if compared to "Days 9-14," but it might look like normal seasonal variation if compared to "Days 1-14".
* **Cumulative vs. Sliding Statistics:**
    * **Sliding:** Calculated over a fixed, recent window (e.g., "F1 score in the last hour").
    * **Cumulative:** Calculated over all data since deployment.
    * *Problem:* Cumulative statistics can hide sudden problems. A sharp, recent drop in accuracy (seen in a sliding window) will be averaged out and obscured by the cumulative metric.
* Shorter time windows (e.g., hourly) detect changes faster but can lead to false alarms (like in the seasonal example).

## Addressing Data Distribution Shifts

* Many companies assume shifts are inevitable and **retrain models on a fixed schedule** (e.g., daily or weekly) regardless of whether a shift is detected.
* When a shift *is* handled, there are three main approaches:
    1. **Train on Massive Datasets:** A research-heavy approach based on the hope that if the training dataset is large enough, it will already contain the data from the "new" distribution.
    2. **Adapt Model (No New Labels):** Uses techniques like unsupervised domain adaptation to adjust the model to the new data without needing new labels. This is not widely adopted in industry.
    3. **Retrain on New Labeled Data:**
        * This is the most common approach in industry today.
        * This raises two new questions that must be answered through experimentation:
            * **How to retrain?** *Stateless retraining* (from scratch) or *stateful training* (fine-tuning the existing model)? 
            * **What data to use?** Only the new data? The last 7 days of data? All data since the drift began? 

### Proactive System Design

* You can design your system to be more robust to shifts from the beginning.
* **Feature Choice:** Be aware of the **performance vs. stability trade-off**. A feature like "app store rank" is highly predictive (good performance) but changes constantly (low stability). Bucketing this feature (e.g., "Top 10," "Top 100") makes it more stable.
* **Model Granularity:** A single model serving multiple markets (e.g., housing prices in SF and rural Arizona) must be updated at the pace of the *fastest-changing* market (SF). Using **separate models for each market** allows you to update each only when necessary.

## Monitoring and Observability

* **Monitoring:** The act of tracking and logging metrics to determine *when* something goes wrong.
* **Observability:** The practice of "instrumenting" a system (e.g., adding detailed logging) to provide visibility so you can investigate *what* went wrong. You cannot monitor what you do not make observable.
* An observable system allows you to understand its internal state purely from its external outputs (logs, metrics) without shipping new code to debug it.
* In ML, **observability encompasses interpretability**; it's about understanding the *entire system's* behavior, not just the model's.

### What to Monitor

* **Operational Metrics:** Standard software health metrics like latency, throughput, CPU/GPU utilization, and uptime (SLAs/SLOs).
* **ML-Specific Metrics:** Monitor four key artifacts, from easiest to hardest:
    1.  **Accuracy-Related Metrics:** The best and most direct metric, *if* you have ground truth labels. User feedback (clicks, downvotes, watch time) can be used as **natural labels** or proxies.
    2.  **Predictions:** Easy to monitor because they are low-dimensional (usually a single number). A shift in the prediction distribution is a strong proxy for an input shift.
    3.  **Features:** The focus of most industry ML monitoring.
        * **Feature Validation:** Using tools like *Great Expectations* , you check that features follow an expected schema (e.g., `min_value=60`, `max_value=75`, `column_is_not_null`).
        * **Concerns:**
            * *Cost:* Tracking stats for thousands of features is computationally expensive.
            * *Alert Fatigue:* Features shift constantly, but most shifts are benign. This leads to a high rate of false positives, causing teams to ignore alerts.
            * *Root Cause:* A feature change could be a real data shift or just a bug in the data processing pipeline.
    4.  **Raw Inputs:** Hardest to monitor. Data may be unstructured and come from many sources. This is often the responsibility of a separate data platform team, not the ML team.

### Monitoring Toolbox

* **Logs:** Records of runtime events (e.g., function calls, errors). In modern microservices, **distributed tracing** (using unique IDs to follow a request) is essential to find *where* in the 30-hop chain a problem occurred.
* **Dashboards:** Visualizations of metrics. They are useful but not sufficient; a "wiggly line" graph requires experience to interpret. "Dashboard rot" (too many metrics) can be counterproductive.
* **Alerts:** Notifications sent when a metric breaches a threshold (the "alert policy").
    * Alerts should be sent to specific **notification channels** (e.g., Slack, PagerDuty) and include a **description** with a runbook for mitigation.
    * **Alert fatigue** is a serious danger. If alerts are too frequent or trivial, people become desensitized and may miss critical alerts.

## Key Takeaways

* **Models Fail Silently:** Deploying an ML model is the *start*, not the end. A model's performance will degrade over time, and this degradation is often "silent" (e.g., accuracy drops without any system crash).
* **Failure Types:** ML system failures are either traditional **Software System Failures** (e.g., deployment, hardware) or **ML-Specific Failures** (e.g., data shifts, edge cases).
* **Key ML Failure: Data Shift:** A primary cause of failure is **data distribution shift**, when production data no longer matches the training data. This comes in three main forms: **covariate shift** (input $P(X)$ changes), **label shift** (output $P(Y)$ changes), and **concept drift** (relationship $P(Y|X)$ changes).
* **Key ML Failure: Feedback Loops:** **Degenerate feedback loops** are a dangerous failure where a model's own predictions (e.g., recommendations) influence user behavior, and that biased behavior is fed back as training data, amplifying bias (e.g., popularity bias).
* **Monitor Proxies:** Since ground truth labels are often delayed, monitoring focuses on **proxies**. The most common are the feature distributions ($P(X)$) and the model's prediction distribution ($P(Y_{pred})$).
* **Beware Alert Fatigue:** Monitoring features is noisy. Features shift constantly, and most shifts are benign. Alerting on every shift leads to "alert fatigue," a dangerous state where real, critical alerts are ignored.
* **Monitoring vs. Observability:** **Monitoring** tells you *when* something is wrong. **Observability** (through instrumentation) tells you *what* is wrong by giving you the visibility to investigate.
* **Addressing Shifts:** The most common way to fix a data shift is to **retrain the model** on new, labeled data. This requires experimenting to find the right retraining strategy (e.g., from scratch vs. fine-tuning) and data selection (e.g., last 7 days vs. all new data).