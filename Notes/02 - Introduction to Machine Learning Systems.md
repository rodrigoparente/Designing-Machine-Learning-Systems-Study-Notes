# Chapter 02 - Introduction to ML Systems Design

* ML systems design requires a holistic approach, considering all components—business requirements, data stack, infrastructure, deployment, and monitoring—to ensure they work together to meet objectives.
* Before development begins, it is essential to define *why* the system is needed (objectives) and *what* requirements it must satisfy.

## Business and ML Objectives

* Data scientists often focus on ML metrics (e.g., accuracy, F1 score, latency), but most companies primarily value business metrics (e.g., profit, sales, customer satisfaction).
* Successful ML projects must tie the performance of the ML system directly to overall business performance.
* Some use cases, like ad click-through rates or fraud detection, easily map to business metrics (revenue gained or money saved).
* Other companies use proxy metrics to bridge this gap; for example, Netflix uses "take-rate" (quality plays per recommendation) because it correlates with higher streaming hours and lower cancellation rates.
* Measuring the exact impact of ML on business can be difficult, often requiring experiments like A/B testing to determine which model actually drives better business results, regardless of its ML metrics.
* Returns on ML investment typically depend on the maturity of adoption; companies using ML for longer periods generally have faster deployment cycles and more efficient pipelines.

## Requirements for ML Systems

Most ML systems must meet four general requirements:

* **Reliability:** The system must continue to function correctly even under adversity (hardware/software faults or human error).
    * Unlike traditional software that might crash, ML systems often fail "silently," producing incorrect predictions while appearing to work normally.
* **Scalability:** The system must have reasonable ways to handle growth in various dimensions:
    * *Resource scaling:* Includes up-scaling (expanding resources) and down-scaling (reducing resources) to handle fluctuating traffic, often using autoscaling.
    * *Artifact management:* Managing hundreds of models requires different automation for monitoring and retraining compared to managing a single model.
* **Maintainability:** Workloads and infrastructure should be structured so different contributors (ML engineers, DevOps, SMEs) can work together effectively using their preferred tools.
* **Adaptability:** Systems must have the capacity to evolve quickly to handle shifting data distributions and changing business requirements without service interruption.

## Iterative Process

* Developing ML systems is a continuous cycle rather than a linear, one-off task; systems in production require continual monitoring and updating.
* The iterative workflow generally includes six steps:
    1.  **Project Scoping:** Identifying stakeholders, goals, constraints, and allocating resources.
    2.  **Data Engineering:** Collecting raw data, curating training data, and generating labels.
    3.  **ML Model Development:** Extracting features, selecting models, training, and evaluating them.
    4.  **Deployment:** Making the developed model accessible to users.
    5.  **Monitoring and Continual Learning:** Observing models for performance decay and adapting them to changing environments.
    6.  **Business Analysis:** Evaluating model performance against business goals to generate insights for future projects.

## Framing ML Problems

* Business problems must be translated into ML problems, which are defined by inputs, outputs, and an objective function.
* The output dictates the task type:
    * **Classification:** Categorizing inputs. This can be *binary* (two classes), *multiclass* (more than two classes), or *multilabel* (an example can belong to multiple classes simultaneously).
    * **Regression:** Outputting a continuous value.
* **High cardinality** refers to classification tasks with a very large number of classes (e.g., thousands of products), which complicates data collection due to rare classes.
* How a problem is framed significantly affects its difficulty. For example, recommending the next app to open can be framed as:
    * *Multiclass classification:* Input user features, output a probability distribution over all apps. This is rigid; adding new apps may require retraining the whole model.
    * *Regression:* Input user features AND app features, output a single score between 0 and 1. This is more flexible; new apps can be added without full retraining.

## Objective Functions

* An objective function (or loss function) guides the learning process by minimizing the error between outputs and ground truth labels (e.g., RMSE for regression, cross-entropy for classification).
* When dealing with multiple, potentially conflicting objectives (e.g., maximizing engagement vs. minimizing misinformation), it is often best to **decouple** them.
* Decoupling involves training separate models for each objective and combining their outputs (e.g., `alpha * quality_score + beta * engagement_score`).
* This approach makes maintenance easier because different objectives may require different update schedules (e.g., spam evolves faster than content quality).

## Mind Versus Data

* There is an ongoing debate in the ML community regarding the relative importance of intelligent architectural design ("mind") versus massive amounts of computation and data.
* Some experts, like Judea Pearl, argue that "data is profoundly dumb" and that relying solely on it is a short-term approach.
* Others, like Richard Sutton, argue the "bitter lesson" that general methods leveraging massive computation are ultimately more effective than human domain knowledge in the long run.
* Currently, both industry and research trends show that ML progress heavily relies on increasing data quality and quantity.

## Key Takeaways

* **Business drives ML:** ML metrics must eventually map to business metrics; if a model doesn't improve business outcomes, it is likely to fail regardless of its accuracy.
* **Core System Requirements:** Good ML systems must be reliable, scalable, maintainable, and adaptable.
* **Iterative Cycle:** ML systems are never truly "done"; they require a continuous loop of scoping, engineering, development, deployment, monitoring, and analysis.
* **Problem Framing Matters:** The way a business problem is framed as an ML task (e.g., regression vs. classification) radically changes its difficulty and flexibility.
* **Decouple Objectives:** When facing conflicting goals, train separate models for each and combine their outputs to simplify tuning and maintenance.
* **Data is Critical:** Despite debates on "intelligent design," current ML success is overwhelmingly fueled by massive quantities of quality data.