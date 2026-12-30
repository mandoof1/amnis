# Comprehensive Research Report: AI Memory and RAG Architectures

## Executive Summary

Large Language Models (LLMs) are fundamentally stateless. In their native architecture, every inference call starts from a fresh state with no inherent record of previous interactions. While the industry has trended toward expanding context windows to manage this—sometimes reaching millions of tokens—this creates an "illusion of memory." A larger context window functions like a larger Post-it note: it provides more space for immediate information, but the information is discarded once the session ends. Reliance on context windows alone is limited by linear cost scaling, performance degradation (often occurring at ~130k tokens for a 200k-token model), and a lack of importance-based prioritization.

**Statefulness** is the differentiator that evolves an LLM from a "text-completion tool" into a "long-term agent." It refers to a persistent, evolving infrastructure that allows an agent to store, retrieve, update, and forget information across sessions. By utilizing an external memory layer, agents can adapt to user preferences and retain context over months or years, moving beyond the "memory crisis" of stateless systems.

> **Key Takeaway**
> The industry is shifting from **Stateless RAG**, which focuses on bringing external knowledge to a prompt to help an agent answer better, to **Stateful Agentic Memory**, which enables an agent to learn, adapt, and maintain continuity across its entire lifecycle.

---

## Section 1: The Four Memory Types (CoALA Framework)

The Cognitive Architectures for Language Agents (CoALA) framework, developed by researchers at Princeton (2023), provides a standardized taxonomy for AI memory. This framework maps AI components to biological equivalents to ensure agents possess a structured "mind."

### Comparison of Memory Types

| Memory Type | Human Equivalent | Agent Function | Implementation Approach |
| :--- | :--- | :--- | :--- |
| **Working Memory** | Short-term scratchpad | Current conversation context and intermediate reasoning. | Context windows, FIFO queues, ChatMessage buffers. |
| **Episodic Memory** | Autobiographical experiences | Recalling specific past events, "who/what/when" context. | Timestamped logs, event sequences, interaction nodes. |
| **Semantic Memory** | General facts/World knowledge | Facts, concept knowledge, and user preferences. | Vector stores, knowledge bases, entity-relationship graphs. |
| **Procedural Memory** | Implicit skills and rules | Internal workflows, decision logic, and tool competencies. | System prompts, agent code, prompt templates. |

### Detail Interconnectivity
In a functional cognitive architecture, these memory types are deeply interconnected. A **semantic fact** (e.g., a user's time zone) combined with an **episodic event** (e.g., the last meeting lasted 30 minutes) can trigger a **procedural response** (e.g., booking a new 30-minute slot on the calendar).

Architectural efficiency in navigating these connections is a major technical differentiator. For instance, in Memgraph-based systems, the `SHOW SCHEMA INFO` command returns the graph ontology in constant time. This allows the LLM to understand entity types and relationships instantly, enabling the system to navigate the "multi-hop" connections between memory types that vector-only databases cannot represent.

---

## Section 2: Three Major Architectural Approaches

### 1. The LLM Wiki (Markdown Knowledge Bases)
This approach leverages personal knowledge management (PKM) tools like Obsidian with specialized AI plugins.
*   **Plugins:** Key implementations include *Smart Connections*, *CoPilot*, and *Khoj*. *Khoj* serves as an open-source personal AI assistant for knowledge management, supporting Markdown, PDF, and Notion files.
*   **Mechanism:** These tools create **local embeddings** of notes. *Smart Connections* uses semantic search (Smart Lookup) to measure the "distance" between notes, allowing users to find related ideas without keyword matches.
*   **Pros:** High privacy (data stays on-device), high speed, and zero API costs for local models.
*   **Cons:** Primarily static; while effective for retrieval, it often lacks the automated state management required for autonomous agents.

### 2. Retrieval-Augmented Generation (RAG)
RAG provides the mechanism to ground LLM outputs in authoritative, external data.
*   **Pipeline:** Consists of **Ingestion** (chunking and embedding), **Retrieval** (finding relevant chunks), **Augmentation** (combining query and context), and **Generation**.
*   **The Grounding Case Study (Saturn’s Moons):** A stateless LLM might rely on parametric knowledge and confidently state that Jupiter has the most moons (citing 88). However, a RAG-enabled system retrieves up-to-date data from a source like NASA to correctly identify Saturn as the leader with 146 moons. This demonstrates how RAG prevents hallucinations and provides source-backed evidence.
*   **Search Strategies:** Advanced systems move from simple **Vector Search** to **Hybrid Search**, which combines semantic (dense) and lexical (sparse) search to capture both meaning and specific domain terms like product names.

### 3. Agent Memory (Mem0 / Letta / LlamaIndex)
In "Agentic Memory," the agent actively manages its own state via tool calls (Self-editing memory).
*   **Virtual Context:** Platforms like Letta (formerly MemGPT) treat the LLM context window like RAM and external storage like a disk, paging information between tiers to create a seemingly unlimited context.
*   **LlamaIndex Implementation:** Uses a FIFO queue for short-term memory, flushing older messages into specific "Memory Blocks" (Static, Fact Extraction, or Vector) for long-term persistence.
*   **Implementation Note:** Standardizing the interface is critical. For example, the `langchain-oracledb` package allows for seamless integration of these patterns into production-grade databases:
`pip install langchain-oracledb oracledb langchain-core`

---

## Section 3: Key Research Findings

### Reflection and Synthesis
Stanford (2023) research on "Generative Agents" highlights the use of reflection hierarchies. Agents do not just store raw logs; they synthesize high-level observations from episodic data to reason about abstract patterns.

### The arXiv Episodic Memory Framework (2024)
Research identifies five core properties required for true episodic memory:
1.  **Long-term storage:** Retention throughout an agent's lifetime.
2.  **Explicit reasoning:** The ability to reflect upon and query memory content.
3.  **Single-shot learning:** Rapid encoding of unique experiences from one exposure.
4.  **Instance-specific content:** Capturing unique details of a specific occurrence.
5.  **Contextual relations:** Binding events to "when, where, and why" they happened.

**The Research Roadmap:** The field is currently pursuing a roadmap structured around **Encoding** (segmenting continuous input into episodes), **Retrieval** (selecting relevant episodes for reinstatement), **Consolidation** (merging external memory into parametric weights), and **Benchmarks** (assessing contextualized recall over long delays). This roadmap is governed by **six core Research Questions (RQs)** designed to solve the challenges of constant computational cost and performance stability.

### Advanced Retrieval and Performance
*   **Accuracy:** Contemporary frameworks like Zep/Graphiti have achieved **94.8% accuracy** on the Deep Memory Retrieval benchmark using temporal knowledge graphs.
*   **Techniques:** Reciprocal Rank Fusion (RRF) is used to merge hybrid search results, while heading-aware/entity-aware chunking preserves document hierarchy during ingestion.
*   **Consolidation and Pruning:** Systems use **exponential decay factors** within recency-weighted scoring functions. This ensures that old or unreferenced embeddings lose salience over time, mimicking biological forgetting.

---

## Section 4: From Theory to Practice

### Database Convergence and Enterprise Reality
Production systems are moving toward **converged databases** (e.g., Oracle, Memgraph). These handle vectors, graphs, and relational data within a single engine.
*   **The ACID Requirement:** Converged databases provide **ACID transactions**, ensuring that updating an embedding, modifying a graph relationship, and changing relational metadata either all succeed or all fail. This prevents "inconsistent memory states" that plague stitched-together architectures.
*   **Industry Statistics:** Per LangChain’s 2025 survey, customer service agents represent the most common production use case with a **26.5% deployment rate**.

### GraphRAG vs. Vector RAG
While Vector RAG finds "what feels similar," GraphRAG provides the structure to trace relationships across entities and time.
*   **Bi-temporal Modeling:** This is a critical distinction in high-end systems, tracking **when events happened** in the real world versus **when the system learned about them**.
*   **Multi-hop Reasoning:** Graphs allow agents to link a specific user preference to a specific past meeting and a project code—traversals that similarity-based vector search misses.

### Compliance and Forgetting
Enterprise deployment faces a "tension of mandates." The **GDPR "Right to be Forgotten"** requires the ability to delete specific user data. Conversely, the **EU AI Act (fully applicable August 2026)** requires **10-year audit trails** for high-risk systems. Modern architectures must therefore support sophisticated "invalidating" of facts (removing them from active retrieval) without necessarily discarding them from historical audit logs.

### Production Implementation Patterns
*   **Sleep-time Computation:** Agents reorganize and refine memories during idle time to reduce query-time latency and costs.
*   **Core Memory Operations:** Agents utilize the LLM to decide on four operations: **ADD** (new facts), **UPDATE** (modify existing facts), **DELETE** (remove contradictions), and **SKIP** (ignore irrelevance).

## References
*   Princeton (2023): *Cognitive Architectures for Language Agents (CoALA).*
*   Stanford (2023): *Generative Agents: Interactive Simulacra of Human Behavior.*
*   arXiv (2024): *Episodic Memory is the Missing Piece for Long-Term LLM Agents.*
*   Oracle/Pinecone/Memgraph Technical Documentation (2025/2026).

---

## Section 5: How Amnis Uses This

| Idea | In Amnis |
|---|---|
| Semantic memory (CoALA) | Facts with importance, confidence, and history: `memory/store.py` |
| Episodic memory (CoALA) | Conversation turns with session, outcome, and date: `memory/episodic.py` |
| Procedural memory (CoALA) | Facts of category `procedure`, and wiki pages: `wiki/compiler.py` |
| Working memory (CoALA) | The agent's own context, filled by `context.py`; a scratchpad for library users in `memory/working.py` |
| Hybrid retrieval | Embeddings and BM25 with score fusion: `retrieval.py` |
| Reflection (Generative Agents) | Themes over clusters of related facts, written by a language model if one is configured: `memory/consolidation.py` |
| Forgetting | Confidence decay and archiving, reversible: `memory/pruning.py` |
| Bi-temporal facts | When a fact was recorded, and from when to when it was true; `as_of` queries |
| Self-editing memory | The agent decides what to add, supersede, correct, and forget, helped by a list of similar facts |

Graph-based multi-hop retrieval and scheduled "sleep-time" consolidation are not implemented. A timer that runs
`amnis consolidate` comes close to the latter.

[architecture.md](architecture.md) describes the implementation.

---

*Sections 1 to 4 were generated by NotebookLM from 44 research sources.*
