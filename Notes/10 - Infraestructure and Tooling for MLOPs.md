# Chapter 10 - Infraestructure and Tooling for MLOPs

* Many ML practitioners know *what* to do but are blocked by a lack of proper infrastructure.
* Good infrastructure is essential for complex ML systems. It can automate processes, reduce the need for specialized knowledge, speed up development, and minimize bugs.
* Infrastructure needs vary greatly depending on the company's applications and scale.
* **The Spectrum of Infrastructure Needs:**
    * **No Infra Needed:** Companies doing ad-hoc business analytics (e.g., quarterly projections) or one simple ML app. Basic tools like Jupyter Notebooks, Python, and Pandas are sufficient.
    * **Highly Specialized Infra:** Companies with unique requirements, such as self-driving cars (needing high accuracy and low latency) or Google Search (needing massive scale). These companies must build their own specialized infrastructure.
    * **Generalized Infra:** The majority of companies, which run multiple common applications (e.g., fraud detection, recommender systems) at a "reasonable scale".
* **"Reasonable scale"** typically refers to data in the gigabytes or terabytes per day, not petabytes (like Facebook or Uber).
* This book focuses on the "generalized infra" used by the majority of companies at a reasonable scale.

## The Four Layers of ML Infrastructure

* ML infrastructure can be broken into four "fundamental facilities" or layers.
* **The Layers (from bottom to top):**
    1.  **Storage and Compute Layer:** The foundation. This is where data is stored (e.g., AWS S3, Snowflake) and where ML workloads (like training) are run (e.g., AWS EC2, GCP).
    2.  **Resource Management:** Tools that schedule and orchestrate workloads to make the most of available compute resources (e.g., Airflow, Kubeflow).
    3.  **ML Platform:** Provides tools to aid ML application development, such as model stores, feature stores, and monitoring tools (e.g., SageMaker, MLflow).
    4.  **Development Environment:** Where data scientists write code and run experiments (e.g., IDEs, Git, CI/CD). This is the layer data scientists interact with most.
* The storage/compute layer is the most commoditized, while the development environment is the least abstract to a data scientist.

## Storage and Compute

* The **storage layer** is where data is collected and stored, ranging from a simple hard drive to cloud-based systems like Amazon S3 or Snowflake.
* This layer has been mostly commoditized and moved to the cloud.
* The **compute layer** refers to the compute resources (the "engine") that execute ML jobs.
* A "compute unit" is the building block of this layer. It can be a CPU thread, a GPU core, or a "pod" in Kubernetes.
* Compute units can be short-lived for a specific job (like an AWS Step Function) or more permanent "instances" (like a virtual machine).
* **Key Metrics for a Compute Unit:**
    * **Memory (e.g., GB):** How much data it can hold for processing.
    * **Operation Speed (e.g., FLOPS):** How fast it can run operations.
* **FLOPS** (floating point operations per second) is a contentious metric because vendors measure it differently, and *utilization* (the actual FLOPS a job achieves) is never 100%.
* A more practical way to evaluate compute performance is by using standard benchmarks (like **MLPerf**) or simply by the number of cores and memory (e.g., 4 vCPUs and 8 GB of memory).

## Public Cloud Versus Private Data Centers

* Public cloud providers (like AWS) allow companies to pay for the exact compute they use, rather than building their own expensive data centers.
* This is ideal for ML workloads, which are often "bursty"—high compute is needed during development (experimentation) and steadier, more consistent compute is needed in production.
* Cloud compute is elastic and reduces engineering overhead, as instances can be added or shut down automatically.
* Spending on cloud infrastructure services is rapidly growing, while spending on private data centers is declining.
* **Cloud Repatriation:**
    * While easy to start with, cloud costs can become "exorbitant" as a company grows.
    * Dropbox saved $75 million over two years by moving workloads *from* the public cloud *back* to its own data centers.
    * Moving away from the cloud is difficult, so many large companies adopt a hybrid approach (using both public cloud and private data centers).

## On Multicloud Strategy

* A **multicloud strategy** involves spreading workloads across multiple cloud providers (e.g., AWS, GCP, Azure).
* The main benefit is avoiding "vendor lock-in" and being able to use the best, most cost-effective service from each provider.
* In reality, this is rarely a deliberate choice. It's very difficult to orchestrate workloads across clouds.
* It often *happens* as a result of acquisitions (the acquired team uses a different cloud) or independent teams making different decisions.

## Development Environment

* The dev environment is where ML engineers write code, run experiments, and interact with production.
* This environment is often underrated, but improvements here directly boost engineering productivity.
* **Key Components:**
    * **IDE (Integrated Development Environment):** The editor where code is written.
    * **Versioning:** Essential for ML to track changes in code (Git), data (DVC), experiments (Weights & Biases), and model artifacts (MLflow).
    * **CI/CD:** Tools (like GitHub Actions) that run automated tests before code is pushed to production.

## IDEs and Notebooks

* Data scientists frequently use notebooks (like Jupyter or Google Colab) for exploratory data analysis and analyzing model results.
* Notebooks' key feature is **statefulness**—they retain variables in memory after a cell is run.
* This is a "double-edged sword":
    * **Pro:** If a script fails at step 4, you can fix it and rerun *only* step 4, without reloading data from steps 1-3.
    * **Con:** It allows executing cells out of order, which makes reproducing the notebook's results very difficult.
* Some companies build infrastructure around notebooks, using tools like **Papermill** (to run notebooks with different parameters) and **Commuter** (a hub for sharing notebooks).

## Standardizing Dev Environments

* Dev environments should be standardized (at least team-wide) to prevent "it works on my machine" bugs.
* These bugs arise from differences in package versions, Python versions, or even hardware (e.g., an M1 Mac vs. an Intel chip).
* **Solution: Cloud Dev Environments**
    * This approach standardizes the virtual environment, tools, packages, and the machine type itself by hosting the environment on a cloud instance.
    * Engineers can use a local IDE (like VS Code) and connect to the shared cloud environment via SSH.
    * **Benefits:** Easier IT support, better security (if a laptop is stolen, just revoke access), and convenience for remote work.
    * **Biggest Benefit:** It significantly reduces the gap between the development environment and the production environment.

## From Dev to Prod: Containers

* Production environments are dynamic; services are spread across multiple instances that are automatically scaled up or down based on traffic.
* When a new instance spins up, it is "stateless" and must be set up from scratch.
* **Containers** (like **Docker**) solve this problem by providing a way to re-create an environment consistently.
* **Key Docker Concepts:**
    * **Dockerfile:** A text file with step-by-step instructions to build the environment (e.g., "install pandas," "download model").
    * **Docker Image:** A read-only "mold" or template created by running the Dockerfile.
    * **Docker Container:** A live, running instance of an image.
* **Container Orchestration (Managing many containers):**
    * Production systems often require multiple containers (e.g., one for featurizing, one for training).
    * **Kubernetes (K8s)** is the most popular tool for managing, scaling, and networking containers across a cluster of multiple machines.
    * K8s is ubiquitous in production but is notoriously complex and *not* data-scientist-friendly.

## Resource Management

* This layer focuses on how to use compute resources cost-effectively.
* In the cloud world, engineering time is often more valuable than compute time. Automation is preferred, even if it uses resources less efficiently, because it frees up engineers.
* ML workflows have two key traits: they are **repetitive** (e.g., retrain weekly) and have complex **dependencies** (e.g., step 2 depends on step 1).

## Cron, Schedulers, and Orchestrators

* **Cron:** A simple utility that runs a script at a fixed time. It *cannot* handle dependencies.
* **DAG (Directed Acyclic Graph):** The standard way to represent a workflow with dependencies. It's a graph where each step is a node, and arrows show the order of execution.
* **Schedulers:** Tools (like Slurm) that are "cron with dependencies." They read a DAG and schedule each step, allocating the necessary resources (e.g., "this job needs 8GB memory") and handling retries.
* **Orchestrators:** Tools (like **Kubernetes**) that are concerned with *where* to get resources. They provision new machines/instances and manage the underlying cluster.
* The terms are often blurred because schedulers (like Airflow) typically run *on top of* orchestrators (like K8s).

## Data Science Workflow Management

* These are specialized schedulers that manage ML workflows as DAGs.
* **Tool Comparison:**
    * **Airflow:** An early, popular tool that uses Python to define workflows ("configuration as code").
        * *Drawbacks:* It's monolithic (one container for the whole workflow), and its DAGs are static and not parameterized (making it hard to run the same workflow with different learning rates).
    * **Prefect:** Created to solve Airflow's issues; supports dynamic and parameterized DAGs defined in Python.
    * **Argo:** Designed around containers; every *step* in the workflow runs in its own container.
        * *Drawbacks:* Uses complex **YAML** files to define workflows and only runs on K8s, making local testing hard.
    * **Kubeflow & Metaflow:** Aim to bridge the dev-to-prod gap by abstracting infrastructure.
        * **Kubeflow:** Built on Argo/K8s, but still requires writing boilerplate Dockerfiles and YAML.
        * **Metaflow:** (Author preference) Uses simple Python decorators (e.g., `@conda`, `@batch`) to define requirements (libraries, GPU, memory) for each step. It *automatically* builds the container, allowing a data scientist to run the *same code* locally or on the cloud (like AWS Batch).

## ML Platform

* An ML Platform is a set of shared infrastructure tools (model store, feature store, etc.) that serves multiple ML applications within a company.
* This is a growing trend as ML adoption matures.
* When evaluating a tool, key questions are: Does it work with your cloud provider? Is it open source (self-hosted) or a managed service? 

## Model Deployment

* This is the most mature component of the ML platform.
* It involves tools (like AWS SageMaker, GCP Vertex AI, or Seldon) that package a model and its dependencies and expose it as an endpoint for online or batch predictions.
* When choosing a tool, check if it easily supports *both* online and batch prediction (batch is often harder) and "test in production" methods (like shadow deployment or A/B testing).

## Model Store

* A model store is *not* just blob storage (like S3) for model files.
* It's a system to track all artifacts associated with a model to ensure **reproducibility** and **debuggability**.
* **The Problem:** A model fails in production. Without a model store, it's hard to find the owner, the code that trained it, the data it was trained on, or the correct dependencies, making it impossible to debug.
* **Key Artifacts to Store:**
    1.  **Model definition** (the architecture) and **model parameters** (the weights).
    2.  **Featurize/predict functions** (the code to run the model).
    3.  **Dependencies** (e.g., the container image).
    4.  **Data** (pointers to the training data version, e.g., a DVC commit).
    5.  **Model generation code** (the notebook or script that trained it, with hyperparameters).
    6.  **Experiment artifacts** (e.g., loss curves, test set metrics).
    7.  **Tags** (metadata like "owner" or "task").
* This is still an unsolved problem; these artifacts are often scattered across many services (S3, ECR, Snowflake, W&B).
* Even **MLflow**, the most popular open-source model store, has common issues with artifact storage.

## Feature Store

* A feature store is a system that addresses three main problems: feature management, transformation, and consistency.
* **Three Core Functions:**
    1.  **Feature Management (A "Feature Catalog"):** Helps teams share and discover existing features, preventing re-work (e.g., Uber had 10,000 features). It also manages access control.
    2.  **Feature Computation:** Can compute expensive features *once* and store the results for reuse, similar to a data warehouse.
    3.  **Feature Consistency (The Key Selling Point):** It unifies the logic for batch features (used in training) and streaming features (used in inference). This solves a critical bug where feature logic is written one way in Python (for training) and rewritten differently (and incorrectly) in Java/C (for production serving).
* This is a newer category, and adoption is still growing; a 2022 survey found only ~40% of companies use one, and half of those built their own.

## Build Versus Buy

* This is the critical decision of whether to build infrastructure in-house or buy a managed service from a vendor.
* Most companies are in the middle, using a mix of both.
* **Three Key Factors in the Decision:**
    1.  **Company Stage:** Startups should **buy** to move fast and focus on their core product. As the company scales, vendor costs can become "exorbitant," making it cheaper to **build**.
    2.  **Company Focus:** Non-tech companies (e.g., retail, banking) tend to **buy**, as infra isn't their competitive advantage. Tech companies, whose advantage *is* technology, prefer the control of **building**.
    3.  **Maturity of Available Tools:** Sometimes companies *must* **build** because no mature vendor solution exists for their specific needs. This is why early adopters (big tech) all have different, custom-built infrastructures.
* "Build" is not automatically cheaper than "buy". Building requires significant engineering time for maintenance and can create an "innovation cost," making it harder to adopt new technologies later.

## Key Takeaways

* ML infrastructure is essential; without it, data scientists cannot implement best practices, and systems become complex and buggy.
* Infrastructure needs exist on a spectrum: most companies fall in the "generalized" middle, needing infra for common apps (fraud, recommendations) at a "reasonable" (GB/TB) scale.
* Standardizing the development environment (e.g., using cloud dev environments) is a high-leverage way to boost productivity and reduce bugs.
* Containers (Docker) and orchestrators (Kubernetes) are the foundational technologies for running ML in a modern, scalable, and stateless production environment.
* Data-science-specific workflow tools (like Airflow or Metaflow) are needed to manage the complex dependencies (DAGs) and repetitive nature of ML pipelines.
* A "Model Store" is a critical (but unsolved) problem; it's not just file storage, but a database for *all* artifacts (code, data, params, dependencies) needed for reproducibility.
* A "Feature Store" is an emerging solution to a key ML bug (training-serving skew) by unifying feature logic for both batch training and real-time inference.
* The "Build vs. Buy" decision is a constant tradeoff: "Buy" is faster for startups, but "Build" can be cheaper and more flexible at scale, at the cost of high engineering maintenance.