---
id: bicep-deployment-errors
title: Bicep / ARM deployment fails with DeploymentActive or InvalidTemplateDeployment
tags: [bicep, arm, iac]
---
## Symptoms
- `DeploymentActive`: "Unable to edit or replace deployment '<name>': previous deployment from ... is still active".
- `InvalidTemplateDeployment`: the template failed validation (preflight), often with an inner error such as a quota limit, a policy denial (RequestDisallowedByPolicy) or an invalid property.

## Cause
DeploymentActive happens when two deployments with the same name target the same scope at the same time, which is common when every pipeline run uses a fixed deployment name. InvalidTemplateDeployment means Azure Resource Manager rejected the request before creating anything; the real reason is in the inner error details.

## Fix
1. Give each deployment a unique name, for example `main-$(Build.BuildId)`.
2. Serialize deployments to the same resource group (environment exclusive lock or a single deployment stage).
3. For InvalidTemplateDeployment, read the full inner error: `az deployment group show -g <rg> -n <name> --query properties.error`.
4. Run `az deployment group what-if` in pull requests to catch validation and policy errors before merge.

## Verify
The deployment shows Succeeded under the resource group's Deployments blade.
