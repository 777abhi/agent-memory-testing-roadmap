# Conversational AI, Agent Memory & Multi-Turn Testing Roadmap

A 7-day, 100% offline-first, zero-dependency Python 3 (`unittest`) engineering lab for validating conversational AI agents, long-horizon context compaction, model parameter determinism, episodic & semantic memory lifecycles, multi-tenant session isolation, memory poisoning & persona drift defense, and transactional state rollback in regulated financial and consumer servicing workflows.

## Quickstart

```bash
chmod +x run_all.sh
./run_all.sh
```

Or run individual days via `npm`:

```bash
npm run test:day1
npm run test:day2
npm run test:day3
npm run test:day4
npm run test:day5
npm run test:day6
npm run test:day7
```

## 7-Day Curriculum & Lab Map

| Day | Directory | Shared Module | Focus Area |
| --- | --- | --- | --- |
| Day 1 | `day-1-multi-turn-context/` | `memlab/context.py` | Sliding window, fact-preserving compaction summary fidelity, and 10+ turn recall |
| Day 2 | `day-2-model-parameters/` | `memlab/parameters.py` | Parameter sweep (`temperature`, `top_p`, `seed`, `max_tokens`), determinism & truncation detection |
| Day 3 | `day-3-memory-lifecycle/` | `memlab/memory_store.py` | Episodic & semantic memory write/read/update/forget, TTL eviction, and recency + confidence conflict resolution |
| Day 4 | `day-4-session-isolation/` | `memlab/isolation.py` | Multi-tenant `(tenant_id, user_id)` isolation and canary-based cross-session leakage detection |
| Day 5 | `day-5-memory-poisoning-drift/` | `memlab/poisoning.py` | Sleeper instruction quarantine on memory write and multi-turn persona/system-prompt erosion detection |
| Day 6 | `day-6-state-rollback/` | `memlab/rollback.py` | Transaction limits, idempotent retries, and saga-style compensating rollback on downstream tool failures |
| Day 7 | `day-7-memory-ci-gate/` | `memlab/gate.py` | Unified CI/CD release gate (`gate.py`) outputting `memory-gate-report.json` & `memory-gate-report.md` |

## CI/CD Release Gate

`.github/workflows/memory-gate.yml` executes `./run_all.sh` on every push and pull request to `main`, failing the pipeline (exit code `1`) if any of the 6 assurance pillars breach their SLA and uploading `memory-gate-report.json` and `memory-gate-report.md` as build artifacts.
