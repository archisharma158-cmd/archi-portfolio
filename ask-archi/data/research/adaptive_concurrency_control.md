---
id: research-acc
title: Adaptive Concurrency Control Research
category: research
project: Adaptive Concurrency Control
date: "2026"
source: portfolio:projects-and-resume
role_type: individual
tags: ["research", "distributed systems", "databases", "cockroachdb", "occ", "2pl", "mvcc", "xgboost", "random forest"]
---

# Research: Adaptive Concurrency Control in Distributed Databases

## Research Problem
In distributed databases, different concurrency control protocols — **OCC** (Optimistic Concurrency Control), **2PL** (Two-Phase Locking), and **MVCC** (Multi-Version Concurrency Control) — perform differently depending on workload conditions such as network latency and transaction contention.

## Core Idea / Methodology
Archi's research investigates **when a distributed database should switch its concurrency control protocol**:
- It **forecasts** network latency and transaction contention.
- It uses a **cost-aware switching decision**, changing protocols only when the predicted performance gain outweighs the overhead/cost of switching.

## Verified Technical Stack
- Python
- CockroachDB
- Random Forest
- XGBoost
- Concurrency control protocols studied: OCC, 2PL, MVCC
- Code repository: https://github.com/archisharma158-cmd/adaptive-concurrency-control

## Details Not Yet Documented in Verified KB
Exact benchmark numbers (throughput, p99 latency, dataset size, prediction RMSE/MAE, paper publication status, or faculty advisor name) are **not** included in the current portfolio record. Do not invent numbers; advise users to check the GitHub repository or ask Archi directly.
