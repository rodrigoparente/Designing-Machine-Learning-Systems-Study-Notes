# Chapter 03 - Data Engineering Fundamentals

* The rise of machine learning is tightly connected to the rise of big data.
* Large data systems are complex, lack unified industry standards, and often appear different across various tech companies.
* Understanding how to collect, process, store, and retrieve growing amounts of data is essential for building production ML systems.

## Data Sources

* ML systems work with data from various sources, each requiring different processing methods.
* **User input data:** Data explicitly provided by users (text, images, uploads) is prone to errors and malformatting because users often input wrong data.
    * This data requires heavy-duty checking but must be processed fast because users expect immediate results.
* **System-generated data:** Includes logs and system outputs (like predictions) that record system states and significant events.
    * It is generally less malformatted than user input and can often be processed periodically rather than immediately, unless needed for real-time debugging.
    * The volume of logs can grow rapidly, making it hard to find signals in the noise and creating storage challenges.
* **Internal databases:** These manage critical assets like inventory, customer relationships, and users, which ML models often need to access directly (e.g., checking product availability after understanding a search query).
* **Third-party data:** Relates to data not collected directly by your company from your users (first-party data).
    * Privacy regulations and changes, such as Apple making IDFA opt-in, have reduced the availability of third-party data, forcing companies to rely more on first-party data.

## Data Formats

* Choosing a data format affects how you store multimodal data, access speeds, and storage costs.
* **JSON** is ubiquitous, human-readable, and language-independent, but it can be painful to change schemas retrospectively, and as a text format, it takes up significant space.
* **Row-Major vs. Column-Major Formats:**
    * **Row-major** (e.g., CSV) stores consecutive row elements together, making it faster to access or write individual examples.
    * **Column-major** (e.g., Parquet) stores column elements together, which is better for accessing specific features across many examples.
    * *Note:* pandas is built on a columnar format, meaning iterating by row is significantly slower than iterating by column; this often confuses users coming from NumPy, which defaults to row-major.
* **Text vs. Binary Formats:**
    * Text files (CSV, JSON) are human-readable but less compact.
    * Binary files (Parquet) are meant for machine interpretation and are much more compact—converting a CSV to Parquet can reduce file size significantly (e.g., from 14 MB to 6 MB).

## Data Models

* Data models describe how data is represented, which influences what problems your system can easily solve.
* **Relational Model:** Uses relations (tables) and tuples (rows) where the order of rows or columns does not matter.
    * It often uses **normalization** to reduce data redundancy, but this spreads data across multiple tables, making retrieval (joins) more expensive.
    * SQL is a declarative language (specifying *what* outputs you want, not *how* to get them), relying on query optimizers to find the most efficient execution path.
* **NoSQL:** Arose largely from frustration with rigid schema management in relational databases.
    * **Document Model:** Stores data in self-contained documents (JSON, XML, BSON), offering better locality than splitting data across relational tables. It is considered "schemaless," though reading applications still must assume a structure.
    * **Graph Model:** Built on nodes and edges, prioritizing relationships between data items; it is faster for retrieving data based on complex relationships (e.g., social networks).
* **Structured vs. Unstructured Data:**
    * **Structured data** follows a predefined schema, making it easy to analyze but difficult to change later without causing bugs.
    * **Unstructured data** (e.g., text, images) does not adhere to a rigid schema, allowing for flexible storage in **data lakes**, while structured data usually goes into **data warehouses**.

## Data Storage Engines and Processing

* **OLTP (Online Transaction Processing):** Designed for fast, highly available, low-latency transactions (like user orders or tweets).
    * Often associated with **ACID** properties: Atomicity (all steps fail or succeed together), Consistency (follows rules), Isolation (transactions don't interfere), and Durability (committed transactions remain committed).
* **OLAP (Online Analytical Processing):** Designed for complex queries that aggregate data across many rows, looking at data from different viewpoints.
* Recent trends show these paradigms merging, with databases like CockroachDB handling both, and a shift toward **decoupling storage from processing** (e.g., Snowflake, BigQuery).
* **ETL (Extract, Transform, Load):** The standard process for preparing data.
    * *Extract:* Pull data from sources and validate/reject malformatted data.
    * *Transform:* Clean, join, standardizes, and aggregate data.
    * *Load:* Place transformed data into a destination like a data warehouse.
    * *ELT* is an alternative where raw data is loaded into a data lake first and transformed later.

## Modes of Dataflow

* In production, data often must flow between multiple processes that do not share memory.
* **Through Databases:** Processes read and write to a shared database. This is simple but can be too slow for strict latency requirements and requires shared access.
* **Through Services (REST/RPC):** A request-driven, synchronous approach where processes communicate over a network (e.g., microservices).
    * This can create complex webs of dependencies where if one service is down, dependent services may also fail.
* **Through Real-Time Transport:** An event-driven, asynchronous approach using a broker (like **Apache Kafka** for pubsub or **RabbitMQ** for message queues) to coordinate data passing.
    * Services publish "events" to the broker without needing to know who consumers are, making it better for data-heavy systems.

## Batch Processing Versus Stream Processing

* **Batch Processing:** Periodically processes historical data (e.g., daily jobs). It is used to compute **static features** that change infrequently.
* **Stream Processing:** Computes on data as it is generated, offering low latency. It produces **dynamic features** that change quickly (e.g., current driver availability).
    * Its strength is stateful computation, allowing it to update results with new data rather than recomputing everything from scratch.
* Modern streaming engines like Apache Flink are highly scalable, and many argue that batch processing is simply a special case of stream processing.

## Key Takeaways

* **Data engineering is foundational to ML:** Knowing how to collect, store, and retrieve data is essential for building production ML systems.
* **Format matters for performance:** Row-major formats (CSV) are better for writing and accessing individual examples; column-major formats (Parquet) are faster for reading specific features across many examples.
* **Relational vs. NoSQL:** Relational models use rigid schemas and normalization; NoSQL (document/graph) offers flexibility and better locality for specific access patterns but can be harder to join or query broadly.
* **OLTP vs. OLAP:** Databases are typically optimized either for fast, transactional user actions (OLTP) or complex analytical aggregations (OLAP), though these capabilities are converging in modern tools.
* **Decoupling is a trend:** Modern data architecture increasingly decouples storage from compute/processing layers.
* **Modes of Dataflow:** Data moves between processes via shared databases (slowest), synchronous service requests (REST/RPC), or asynchronous real-time transports (Kafka/event-driven).
* **Batch vs. Stream:** Batch processing is used for historical, static features, while stream processing is essential for low-latency, dynamic features.