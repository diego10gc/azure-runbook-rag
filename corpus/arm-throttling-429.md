---
id: arm-throttling-429
title: Azure CLI / ARM calls fail with 429 TooManyRequests in pipelines
tags: [arm, throttling, azure-cli]
---
## Symptoms
Deployment or script steps fail with `(TooManyRequests)` / HTTP 429, often when many parallel jobs call Azure at the same time, or a script loops over many resources.

## Cause
Azure Resource Manager and resource providers apply request limits per subscription, tenant and principal. Bursts of read or write calls hit those limits.

## Fix
1. Honour the `Retry-After` response header: wait that long, then retry with exponential backoff. The Azure SDKs do this automatically; custom REST loops often do not.
2. Reduce calls: query once with `az graph query` (Azure Resource Graph) instead of calling `az resource show` per resource, and cache results within the job.
3. Lower parallelism (fewer concurrent jobs against the same subscription), or spread work across service principals where it makes sense.
4. Check the `x-ms-ratelimit-remaining-*` response headers to see how close you are to the limit.

## Verify
The step completes without 429 errors over several runs; remaining-limit headers stay well above zero.
