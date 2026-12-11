---
id: no-hosted-parallelism
title: Pipeline queued forever with "No hosted parallelism has been purchased or granted"
tags: [azure-pipelines, microsoft-hosted, billing]
---
## Symptoms
A new organization or project runs its first pipeline and the job never starts. The run log shows:
`##[error]No hosted parallelism has been purchased or granted. To request a free parallelism grant, please fill out the following form https://aka.ms/azpipelines-parallelism-request`

## Cause
New Azure DevOps organizations do not get a free Microsoft-hosted parallel job automatically. The grant was restricted to reduce abuse of hosted agents.

## Fix
1. Request the free grant using the form linked in the error message (aka.ms/azpipelines-parallelism-request). Approval usually takes a few business days.
2. If you cannot wait, buy a Microsoft-hosted parallel job in Organization settings > Billing (requires an Azure subscription linked to the organization).
3. Alternative: register a self-hosted agent. Self-hosted parallel jobs have their own free allowance, and the job runs on your own machine.

## Verify
Organization settings > Pipelines > Parallel jobs shows at least 1 Microsoft-hosted parallel job for private projects. Re-queue the run.
