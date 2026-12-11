---
id: job-timeout
title: Job cancelled with "The job running on agent ... ran longer than the maximum time"
tags: [azure-pipelines, timeout, yaml]
---
## Symptoms
A long job stops with: `The job running on agent Hosted Agent ran longer than the maximum time of 60 minutes.`

## Cause
Every job has a timeout. If `timeoutInMinutes` is not set, the default is 60 minutes. Microsoft-hosted agents also have a maximum run time that depends on the project (public or private) and on whether you pay for parallel jobs.

## Fix
1. Set a timeout on the job in YAML:
```yaml
jobs:
- job: Build
  timeoutInMinutes: 120
```
2. Make the job faster: cache dependencies with the Cache@2 task, split tests into parallel jobs, and skip steps that are not needed for pull requests.
3. If the job needs more time than Microsoft-hosted agents allow, run it on a self-hosted agent.

## Verify
The run summary shows the job finishing under the configured timeout.
