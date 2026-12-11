---
id: appinsights-dependency-failures
title: Runbook: spike in failed dependency calls in Application Insights
tags: [application-insights, kql, monitoring, incident]
---
## Symptoms
An alert fires on failed dependency calls, or the Failures blade shows a jump in dependency failures (SQL, HTTP, storage) for a service.

## Triage
1. Find what is failing, grouped by target and result code, in 5-minute bins:
```kusto
dependencies
| where timestamp > ago(2h)
| where success == false
| summarize failures = count() by target, resultCode, bin(timestamp, 5m)
| order by failures desc
```
2. Check whether it started with a deployment: compare the first failing bin with the release history.
3. Look at duration as well: a rising `duration` before failures points to a slow downstream service or connection pool exhaustion.
4. For HTTP targets, 429 means throttling and 5xx means the dependency itself is failing; for SQL, check DTU/vCore usage and blocking.

## Mitigation
Roll back the last deployment if failures started with it; scale or fail over the dependency; enable retries with backoff only for transient errors.

## Verify
The failures query returns near-zero counts for the last 30 minutes and the alert resolves.
