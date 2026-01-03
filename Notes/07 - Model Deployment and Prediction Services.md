# Chapter 07 - Model Deployment and Prediction Services

* **Deployment** generally defines the process of making a model running and accessible.
* Production is a spectrum varying by team needs; it can range from generating plots in notebooks to maintaining high-availability systems for millions of users.
* Developing ML app logic (data engineering, feature engineering, models, metrics) requires both ML knowledge and subject matter expertise.
* While creating a simple functional deployment (wrapping a predict function in a Flask/FastAPI endpoint) can take just an hour, the difficulty lies in scaling to millions of users with millisecond latency and 99% uptime.
* Separating model development from deployment across different teams can cause communication overhead, slow down updates, and complicate debugging.

## Machine Learning Deployment Myths

Common misconceptions can lead those new to deployment to underestimate the required effort.

### Myth 1: You only deploy one or two ML models at a time

* Academic projects often focus on single models, but real-world applications involve many.
* A single app like Uber uses separate models for ride demand, driver availability, ETA, pricing, and fraud, potentially multiplied by regions (e.g., 200+ models for 20 countries).
* Major companies operate at massive scale: Netflix leverages ML across many tasks, Uber has thousands of models in production, and Google trains thousands concurrently.

### Myth 2: If we don't do anything, model performance remains the same

* ML systems suffer from "software rot" and perform best immediately after training, degrading over time due to data distribution shifts.

### Myth 3: You won't need to update your models as much

* Because performance decays, models should be updated as fast as possible, adopting DevOps best practices.
* While some companies update monthly or quarterly, advanced companies like Weibo may have iteration cycles as short as 10 minutes.

### Myth 4: Most ML engineers don't need to worry about scale

* Survey data indicates over half of software respondents work at companies with at least 100 employees, suggesting that statistically, most ML engineers will need to work with scalable applications.

## Batch Prediction Versus Online Prediction

A fundamental architectural decision is how predictions are generated and served.

### Online Prediction (Synchronous)

* Predictions are generated and returned as soon as requests arrive (e.g., Google Translate).
* It is optimized for low latency and is necessary when predictions are needed immediately upon data generation (e.g., fraud detection).
* It can use both batch features (precomputed history) and streaming features (real-time data from the last few minutes).
* *Note:* "Online features" are general (any feature used for online prediction, including precomputed embeddings), while "streaming features" specifically refer to those computed from real-time streaming data.

### Batch Prediction (Asynchronous)

* Predictions are generated periodically (e.g., every four hours) or triggered, stored in a database, and retrieved when needed.
* It is optimized for high throughput and is useful when immediate results aren't necessary (e.g., generic recommender systems).
* It allows for processing high volumes efficiently using distributed techniques but makes models less responsive to immediate changes in user preferences.
* Batch is often used as a workaround when online prediction is too slow or expensive.

### Unifying Pipelines

* Using different pipelines for training (batch) and inference (streaming) is a common source of bugs.
* To support online prediction with streaming features, companies are moving toward unified pipelines using stream processors (like Apache Flink) or feature stores to ensure consistency between training and serving data.

## Model Compression

Compression techniques reduce model size, often to fit on edge devices, which usually also reduces inference latency.

### Key Techniques

* **Low-Rank Factorization:** Replaces high-dimensional tensors with lower-dimensional ones.
    * *Example:* MobileNets uses depthwise separable convolution to reduce parameters by 8–9 times compared to standard convolution.
* **Knowledge Distillation:** Trains a small "student" model to mimic a larger "teacher" model or ensemble.
    * *Example:* DistilBERT reduces BERT size by 40% and increases speed by 60% while retaining 97% of capabilities.
    * It works even if teacher and student have different architectures (e.g., Random Forest student, Transformer teacher).
* **Pruning:** Finds parameters least useful to predictions and sets them to 0, making the network sparse.
    * This can reduce nonzero parameter counts by over 90% without compromising accuracy.
* **Quantization:** Reduces the precision used to represent parameters (e.g., from 32-bit floats to 16-bit or 8-bit integers).
    * This reduces memory footprint, increases batch size capability, and speeds up computation.
    * It can be done during training (quantization aware) or post-training.

## ML on the Cloud and on the Edge

Choosing where computation happens affects cost, latency, and capability.

### Cloud Computing

* Easy to deploy via managed services, but ML can be compute-intensive and expensive.
* Reliance on stable internet connections can be a bottleneck due to network latency.
* Centralized storage of user data increases the risk and scale of potential data breaches.

### Edge Computing

* Computation is done on consumer devices (phones, IoT, embedded devices).
* Allows applications to run without reliable internet (e.g., rural areas) and reduces network latency.
* Can handle sensitive data better by keeping it on-device, aiding regulatory compliance (like GDPR).
* Challenges include limited device power, memory, and battery life.

### Compiling and Optimizing for Hardware

* Different hardware backends (CPU, GPU, TPU) have different memory layouts and compute primitives (scalars vs. vectors vs. tensors).
* **Intermediate Representations (IRs):** Act as a "middleman" between ML frameworks and hardware. Frameworks translate to IRs, and hardware vendors support the IR, avoiding the need for $N \times M$ direct integrations.
* **Optimization Techniques:**
    * *Local optimizations:* Vectorization (executing multiple elements at once), Parallelization (independent work chunks), Loop tiling (changing data access order for cache efficiency), and Operator fusion (combining loops to avoid redundant memory access).
    * *Global optimizations:* Optimizing the entire computation graph, such as vertical or horizontal fusion of layers.
* **ML-based Compilers:** Tools like autoTVM use ML to search for optimal paths through a computation graph for specific hardware, outperforming hand-designed heuristics.

### ML in Browsers

* WebAssembly (WASM) is an open standard allowing executable programs to run in browsers, enabling models to run on any device with a browser.
* It is performant and widely supported (93% of devices as of Sept 2021) but still slower than native applications (roughly 45–55% slower).

## Key Takeaways

* **Real-world scale is massive:** Unlike academic projects, production ML involves hundreds or thousands of models, not just one.
* **Models decay rapidly:** Due to data distribution shifts, models must be updated as frequently as possible—treat them like software requiring constant DevOps.
* **Online vs. Batch trade-off:** Batch is easier for high throughput but less responsive; online is preferred for responsiveness but requires low latency.
* **Unify your pipelines:** Maintaining separate batch (training) and streaming (inference) pipelines is a major source of production bugs.
* **Compression is essential for efficiency:** Techniques like Quantization and Pruning drastically reduce model size and increase speed, enabling edge deployment.
* **Edge computing is growing:** Moving inference to the device reduces cloud costs, solves latency issues, and improves data privacy.
* **Optimization requires translation:** To run efficiently on diverse hardware (GPUs, TPUs), models need compilers that use Intermediate Representations (IRs) to "lower" high-level code to hardware-native code.