# Chapter 01 - Overview of Machine Learning Systems

* Machine learning (ML) has rapidly spread across industries, driven by successes like Google's 2016 neural machine translation update, which improved translation quality more in one leap than in the previous decade combined.
* While many equate "ML systems" solely with algorithms (like logistic regression or neural networks), algorithms are only a small part of a production system.
* A complete ML system in production includes business requirements, user/developer interfaces, data stacks, logic for developing/monitoring/updating models, and the infrastructure to deliver that logic.

* **MLOps vs. ML Systems Design**:
    * *MLOps* comes from DevOps and focuses on the tools and best practices required to operationalize ML (deploying, monitoring, and maintaining).
    * *ML systems design* takes a holistic approach, ensuring all components and stakeholders work together to meet specified objectives.

## When to Use Machine Learning

* ML is not a magic tool for all problems; before starting a project, it is crucial to determine if ML is necessary or cost-effective.
* ML generally functions as an approach to learn complex patterns from existing data to make predictions on unseen data.

### Key Characteristics of ML Problems

* **Capacity to Learn**: The system must be able to learn from data, unlike relational databases which require explicit relationship definitions.
* **Complex Patterns**: ML is useful when patterns exist but are too complex to manually specify (e.g., predicting stock prices or rental values based on numerous characteristics).
    * If patterns are simple (e.g., zip codes mapping to states), traditional software like lookup tables is sufficient.
    * ML is sometimes called "Software 2.0" because it learns patterns from inputs/outputs rather than using hand-specified rules.
* **Existing Data**: ML requires data to learn from; you cannot build a predictive model (like for taxes) without access to relevant historical data.
    * Even "zero-shot learning" relies on previous training from related tasks.
* **Predictive Nature**: ML solves problems that require estimating future values (predictive answers).
    * Compute-intensive problems (like graphic rendering) can sometimes be reframed as predictive problems to get fast approximations rather than exact, costly calculations.
* **Unseen Data Similarity**: Models only work if future (unseen) data shares patterns with the training data.
    * Training and unseen data must come from similar distributions; if behaviors change drastically, models will perform poorly.

### Additional favorable conditions for ML

* **Repetitive tasks**: Machines learn easier when patterns are repeated multiple times.
* **Low cost of wrong predictions**: ML is best when mistakes are forgiving (e.g., recommender systems).
    * High-stakes domains (like self-driving cars) may still use ML if the aggregate benefit outweighs the occasional high cost of failure.
* **At scale**: ML requires significant upfront investment, so it makes sense for problems requiring many predictions (scaling).
* **Changing patterns**: ML is superior to hardcoded rules when patterns constantly shift (e.g., evolving spam trends), as models can just be updated with new data.

## Machine Learning Use Cases

* ML applications are growing in both consumer and enterprise sectors.

### Consumer Applications

* Used heavily in search engines and recommender systems (Netflix, Amazon) to help users navigate vast amounts of information.
* Integral to smartphones: predictive typing, photo enhancement, and biometric authentication (face/fingerprint unlock).
* Other common uses include machine translation and smart home assistants (Alexa, Google Assistant).

### Enterprise Applications

* Often have different requirements than consumer apps: they may demand stricter accuracy (small improvements can save millions) but might be more tolerant of higher latency.
* **Common internal and external use cases**:
    * *Fraud detection*: Learning from historical data to spot anomalies in new transactions.
    * *Price optimization*: Estimating prices to maximize objectives like revenue, useful in dynamic markets like ride-sharing or air travel.
    * *Customer acquisition and retention*: Reducing high acquisition costs by targeting the right users, and predicting churn to retain existing ones.
    * *Support automation*: Classifying tickets to route them to the correct departments efficiently.
    * *Brand monitoring*: Using sentiment analysis to track public perception.

## Understanding Machine Learning Systems

* Designing systems requires understanding how ML in production differs significantly from ML in academic or research settings.

### Key Differences: Research vs. Production

* **Stakeholders and Objectives**:
    * Research often has a single objective: state-of-the-art performance on benchmark datasets.
    * Production involves many stakeholders (Sales, Product, Infrastructure, Management) with conflicting requirements (e.g., maximizing revenue vs. maximizing clicks vs. low latency).
* **Computational Priorities**:
    * Research prioritizes fast training and high throughput (processing many samples per second).
    * Production prioritizes fast inference and low latency (time from receiving a query to returning a result).
    * High latency can directly hurt business metrics like conversion rates.
    * *Note on Batching*: In production, processing queries in batches can increase throughput but may also increase latency, as the system must wait for a batch to fill.
* **Data**:
    * Research uses static, clean, well-formatted benchmark datasets.
    * Production data is messy, noisy, unstructured, constantly shifting, and may be biased.
* **Fairness**:
    * Often an afterthought in research, but critical in production where biased algorithms can discriminate at scale (e.g., loan rejections based on zip codes).
* **Interpretability**:
    * Research is rarely incentivized to focus on interpretability, while production often demands it for user trust, debugging, and regulatory reasons ("right to explanation").

### ML Systems vs. Traditional Software

* While ML falls under software engineering (SWE), it has unique challenges that prevent simply applying all traditional SWE best practices.
* **Separation of Concerns**: Traditional SWE separates code and data; ML systems are inextricably mix code, data, and artifacts created from them.
* **Testing and Versioning**: In ML, you must version not just code, but also data, which is difficult because data quality varies and indiscriminately adding data can hurt performance.
* **Model Size**: Modern ML models can have billions of parameters, requiring massive RAM, making deployment on edge devices a significant engineering challenge.

## Key Takeaways

* **ML Systems > ML Algorithms**: A production ML system includes not just the model, but also business logic, user interfaces, data stacks, and infrastructure.
* **Core ML Criteria**: ML is suitable when a problem requires learning complex patterns from existing data to make predictive answers on new data that shares similar distributions.
* **Good ML Use Cases**: ML excels in repetitive tasks at scale where patterns constantly change, or where the cost of occasional wrong predictions is low.
* **Enterprise Requirements Differ**: Unlike consumer apps, enterprise ML often prioritizes strict accuracy over ultra-low latency to drive significant cost savings or revenue boosts.
* **Research vs. Production Gap**: Production ML faces conflicting stakeholder objectives, requires fast inference (not just fast training), deals with messy/shifting data, and must actively address fairness and interpretability.
* **Unique Engineering Challenges**: ML cannot just use traditional software tools because it tightly couples code with data, requires complex data versioning, and must manage increasingly massive model sizes.