---
id: pipeline-resource-authorization
title: Run paused with "This pipeline needs permission to access a resource"
tags: [permissions, service-connection, security]
---
## Symptoms
A run stops before the first job with: "This pipeline needs permission to access a resource before this run can continue", or fails with "The pipeline is not valid ... references service connection ... which could not be found or has not been authorized for use."

## Cause
Protected resources (service connections, agent pools, variable groups, secure files, environments, other repositories) must be authorized for each pipeline that uses them. A new pipeline, or a new resource in an existing pipeline, triggers this check.

## Fix
1. Open the run and select **View** > **Permit** to authorize the resource for this pipeline. You need the Administrator or User role on that resource.
2. Check the name matches exactly: the `azureSubscription` input must be the service connection name, not the subscription name.
3. To manage access centrally, open the resource (for example Project settings > Service connections > <name> > Security) and add the pipeline under Pipeline permissions. Avoid "Grant access to all pipelines" for production connections.

## Verify
Re-run the pipeline; it starts without the permission prompt.
