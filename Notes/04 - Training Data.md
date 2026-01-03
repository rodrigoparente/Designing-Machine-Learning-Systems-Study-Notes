# Chapter 04 - Training Data

* While modeling is often considered the "fun" part of ML, data is messy, complex, and critical; mishandling it can sink ML operations.
* From a data science perspective, "training data" includes all data used during development, including training, validation, and test splits.
* The term "training data" is preferred over "dataset" because production data is rarely finite or stationary—it evolves along with the model throughout the project lifecycle.
* **Caution on Bias:** Data contains biases from collection, sampling, or labeling. ML models trained on this data can perpetuate these historical human biases.

## Sampling

* Sampling is necessary when access to real-world data is limited, when processing all available data is infeasible, or for faster and cheaper experimentation.
* Understanding sampling methods helps avoid biases and improves efficiency.

### Nonprobability Sampling

* Data selection is not based on probability criteria; it is often fast and easy but not representative of real-world data and highly prone to selection bias.
* Common criteria include:
    * **Convenience sampling:** Selected based on availability.
    * **Snowball sampling:** Future samples selected based on existing ones (e.g., scraping Twitter followers of initial accounts).
    * **Judgment sampling:** Experts decide what to include.
    * **Quota sampling:** Meeting specific quotas for data slices without randomization.
* Often used in language modeling (using Wikipedia/Reddit data) and sentiment analysis (using available IMDB/Amazon reviews), which biases data toward active internet users.

### Random Sampling Methods

* **Simple Random Sampling:** Every member has an equal probability of selection. It is easy to implement but may miss rare data categories.
* **Stratified Sampling:** Population is divided into groups (strata) and sampled separately to ensure rare groups are included. This is challenging in multilabel tasks where samples belong to multiple groups.
* **Weighted Sampling:** Samples are given specific weights determining their selection probability, allowing leveraging of domain expertise to prioritize valuable data (distinct from "sample weights" used during training to affect loss).
* **Reservoir Sampling:** Used for streaming data where the total number of elements ($n$) is unknown. It ensures every element has an equal probability ($k/n$) of being selected, even if the algorithm is stopped at any time.
* **Importance Sampling:** Allows sampling from a difficult distribution $P(x)$ by using an easier proposal distribution $Q(x)$ and reweighing samples accordingly. Frequently used in reinforcement learning for policy updates.

## Labeling

* Despite interest in unsupervised learning, most production models are supervised and require quality labeled data.
* **Hand Labels:** Obtaining them is difficult because it can be expensive (requiring subject matter experts), slow (impeding iteration speed), and pose data privacy threats.
    * *Label Multiplicity:* Conflicts arise when using multiple data sources or annotators with different expertise levels. Resolving this requires clear problem definitions and annotator training.
    * *Data Lineage:* It is important to track the origin of data samples and labels to flag biases and debug model deterioration caused by new, lower-quality data.

* **Natural Labels:** Some tasks have inherent ground truth automatically evaluated by the system (e.g., estimated time of arrival, stock prices, recommender system clicks).
    * *Feedback Loop Length:* The time between a prediction and the associated feedback. Short loops (minutes) allow quick issue detection, while long loops (weeks/months, like fraud disputes) delay performance reporting and debugging.

### Handling Lack of Labels

* **Weak Supervision:** Generates noisy labels using heuristics (labeling functions) like keywords, regex, or database lookups. It is privacy-friendly and adaptive to changes.
* **Semi-supervision:** Leverages a small set of initial labels and structural assumptions to generate more. Methods include self-training (training on high-confidence predictions) and perturbation (assuming small changes shouldn't alter labels).
* **Transfer Learning:** Reuses models pre-trained on tasks with abundant data (like language modeling) for new downstream tasks, often via fine-tuning. This lowers entry barriers for ML applications.
* **Active Learning:** Improves label efficiency by having the model select the most helpful samples for human annotation, often based on uncertainty measurements or committee disagreement.

## Class Imbalance

* Refers to substantial differences in the number of samples between classes in classification tasks, or skewed value distributions in regression. It is very common in real-world applications like fraud detection and disease screening.
* Imbalance makes learning difficult due to insufficient signal for minority classes, the ease of exploiting simple heuristics (always predicting the majority), and asymmetric costs of error (false negatives are often costlier).

### Handling Class Imbalance

* **Right Evaluation Metrics:** Accuracy is insufficient as it is dominated by the majority class. Better metrics include Precision, Recall, F1 score, and area under the ROC or Precision-Recall curves.
* **Data-level Methods (Resampling):** Modifying training data distribution.
    * *Undersampling:* Removing majority class instances (e.g., Tomek links).
    * *Oversampling:* Adding minority class copies or synthesizing new ones (e.g., SMOTE).
    * *Risk:* Resampling can lead to overfitting or loss of important data; models should never be evaluated on resampled data.
* **Algorithm-level Methods:** Modifying the learning algorithm, usually the loss function, to be more robust.
    * *Cost-sensitive learning:* Adjusts loss based on a cost matrix for different misclassification types.
    * *Class-balanced loss:* Weights classes inversely proportional to their number of samples.
    * *Focal loss:* Adjusts loss to give higher weight to samples that are difficult to classify.

## Data Augmentation

* Techniques to increase training data amount, originally for limited data but now used to improve robustness to noise and adversarial attacks.
* **Simple Label-Preserving Transformations:**
    * *Computer Vision:* Cropping, flipping, rotating, erasing parts of images.
    * *NLP:* Replacing words with synonyms or words with similar embeddings.
* **Perturbation:** Adding noise to samples. While sometimes used for adversarial attacks, "adversarial augmentation" (training with noisy samples) can improve decision boundaries.
* **Data Synthesis:** Generating new data from scratch. Examples include using templates for NLP queries, "mixup" for combining images/labels, or using GANs for medical imaging.

## Key Takeaways

* **Data over modeling:** Success in ML often depends more on handling messy, complex data correctly than on the modeling itself.
* **Dynamic nature of data:** "Training data" is preferred over "dataset" because production data is not finite or stationary; it evolves continuously.
* **Sampling impact:** The choice of sampling method (nonprobability vs. varied random techniques) directly impacts bias and model representation of the real world.
* **Labeling bottlenecks:** Getting hand labels is slow and expensive. Industry often relies on natural labels (feedback loops), or alternatives like weak supervision and transfer learning.
* **Imbalance is the norm:** Real-world data is rarely balanced. Standard accuracy metrics fail here; asymmetric metrics (Precision/Recall/F1) are required.
* **Addressing imbalance:** Handle imbalance by resampling data (SMOTE, undersampling) or modifying established loss functions (focal loss, cost-sensitive learning).
* **Augmentation for robustness:** Data augmentation isn't just for small datasets; it's now standard for making models robust against noise and adversarial attacks.
* **Data Lineage importance:** Tracking where data and labels come from is essential for debugging when model performance inevitably changes or degrades.