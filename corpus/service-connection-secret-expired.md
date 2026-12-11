---
id: service-connection-secret-expired
title: Azure service connection fails with AADSTS7000222 (client secret expired)
tags: [service-connection, entra-id, authentication]
---
## Symptoms
AzureCLI@2, AzureResourceManagerTemplateDeployment or AzureWebApp tasks fail during login with:
`AADSTS7000222: The provided client secret keys for app '<app-id>' are expired.`
Pipelines that worked for months fail all at once, typically one or two years after the service connection was created.

## Cause
The Azure Resource Manager service connection uses an app registration (service principal) with a client secret. Secrets have an expiry date. When it passes, Microsoft Entra ID rejects the token request.

## Fix
1. Preferred: convert the service connection to **workload identity federation** (Project settings > Service connections > select the connection > Convert). Federation uses short-lived tokens, so there is no secret to expire or leak.
2. Short term: create a new client secret on the app registration in Entra ID, then edit the service connection and paste the new secret.
3. Record the new expiry date and create an alert or calendar reminder before it.

## Verify
Use "Verify" on the service connection edit page, then re-run the failed stage.
