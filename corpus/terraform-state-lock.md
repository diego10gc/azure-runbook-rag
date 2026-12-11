---
id: terraform-state-lock
title: Terraform fails with "Error acquiring the state lock" on the azurerm backend
tags: [terraform, iac, storage]
---
## Symptoms
`terraform plan` or `apply` in a pipeline fails with:
`Error: Error acquiring the state lock ... state blob is already locked`

## Cause
The azurerm backend locks state by taking a lease on the state blob in the storage account. If a previous run was cancelled or the agent died mid-apply, the lease is not released. A real concurrent run against the same state also causes it.

## Fix
1. First confirm that no other pipeline run or person is applying to the same state. Breaking a lock during a real apply can corrupt state.
2. Release the lock with the lock ID from the error message: `terraform force-unlock <LOCK_ID>`.
3. Or break the blob lease directly: `az storage blob lease break --container-name <container> --blob-name <key> --account-name <account>`.
4. Prevent repeats: use an exclusive lock check or a single-run concurrency rule on the environment, so two applies never run at once.

## Verify
`terraform plan` runs without the lock error and the blob shows lease state "available" in the portal.
