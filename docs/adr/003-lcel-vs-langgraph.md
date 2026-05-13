# ADR-003: LangChain LCEL over LangGraph

**Status:** Accepted  
**Date:** 2026-05-13

## Context

The pipeline steps are: classify → retrieve few-shot → extract (parallel) → validate → persist. We had a choice between LangChain LCEL (Runnable composition) and LangGraph (state machine with nodes and edges).

## Decision

Use **LangChain LCEL** (`RunnableParallel`, `RunnableLambda`, `RunnablePassthrough`). Do not introduce LangGraph.

## Rationale

LangGraph is designed for stateful, cyclic, or branching workflows where execution can loop back, pause for human input, or take different paths based on accumulated state. Our pipeline has none of these properties:

- **Linear** — each step feeds directly into the next.
- **Stateless per document** — no memory carried between documents.
- **No cycles** — we never re-run an earlier step based on a later result (retry logic lives inside `with_structured_output`, not the graph).
- **No human-in-the-loop at extraction time** — `needs_review` documents are flagged and stored; a human reviews them via the API, not by interrupting the pipeline.

Using LangGraph would add a `StateGraph`, typed `State` dataclass, node functions, `add_edge` boilerplate, and a compile step — for zero behavioral benefit over LCEL.

**Where LangGraph would be the right choice:** an interactive review flow where a human corrects an extracted field and the pipeline re-validates only the affected section. This is in the roadmap but out of scope here.

The previous hands-on experience with LangGraph on production was also a factor: using LCEL here deliberately demonstrates the simpler tool and keeps the portfolio story clear — "I know both, and I chose the right one for the job."

## Consequences

- `src/extraction/chain.py` is ~60 lines of composable Runnables.
- Adding a new extraction step means inserting a `RunnableLambda` in the chain — no graph recompilation.
- If human-in-the-loop is added later, it will live in a separate LangGraph subgraph that wraps the LCEL chain, not replace it.
