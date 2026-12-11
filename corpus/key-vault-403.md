---
id: key-vault-403
title: Pipeline cannot read Key Vault secrets (403 Forbidden)
tags: [key-vault, rbac, networking, secrets]
---
## Symptoms
The AzureKeyVault@2 task, or a variable group linked to Key Vault, fails with `403 Forbidden`. The inner error is one of:
- `ForbiddenByRbac` / "Caller is not authorized to perform action on resource"
- `ForbiddenByPolicy` (vault uses access policies and the identity is missing)
- `ForbiddenByFirewall` / "Client address is not authorized"

## Cause
The service connection's identity has no data-plane permission on the vault, or the vault firewall blocks the agent's IP address.

## Fix
1. Check which permission model the vault uses (Access configuration blade).
2. RBAC model: assign the **Key Vault Secrets User** role on the vault to the service connection's service principal. Access policy model: add an access policy with Get and List secret permissions.
3. Firewall: Microsoft-hosted agents use changing IP ranges, so allow-listing them is fragile. Use a self-hosted agent inside the vault's VNet (private endpoint), or temporarily add the agent IP in the job and remove it at the end.
4. RBAC changes can take a few minutes to apply; wait before re-running.

## Verify
`az keyvault secret show --vault-name <vault> --name <secret>` succeeds when run as the service connection (for example inside an AzureCLI@2 step).
