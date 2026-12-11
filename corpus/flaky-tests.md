---
id: flaky-tests
title: Intermittent test failures (flaky tests) block pull requests
tags: [testing, quality, azure-pipelines]
---
## Symptoms
The same commit passes and fails on re-run. Failures cluster in tests that use time, network calls, shared databases or random ports.

## Cause
Tests that depend on timing, ordering or external services are non-deterministic. Re-running hides the problem and wastes agent time.

## Fix
1. Turn on flaky test detection in Project settings > Test management. Tests detected as flaky can be excluded from failing the build while you fix them.
2. As a short-term measure, enable automatic re-run in the VSTest@2 task (`rerunFailedTests: true` with a max attempts limit), and track how often it is needed.
3. Fix the root cause: replace sleeps with explicit waits, isolate test data per test, mock external services, and avoid shared global state.
4. Keep a list of quarantined tests with an owner and a due date, so quarantine does not become permanent.

## Verify
The Tests tab and the Test Analytics report show the pass rate for the affected tests back near 100% across runs.
