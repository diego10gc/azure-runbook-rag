# Deploying to Azure Container Apps

Status: the template compiles and the image is smoke-tested in CI. It has **not** been deployed to a
live subscription yet, so expect to iterate on the first run.

| Choice | Why |
|---|---|
| Container Apps, 0 to 1 replicas | No compute charge while idle. The price is a cold start on the first request. |
| Image on GHCR, not Azure Container Registry | The repo is public, so the image can be too, and there is no registry bill. A private service would use ACR with an `AcrPull` role on the same identity. |
| User-assigned identity + Key Vault reference | The API key is never in the template, the workflow or GitHub. The identity can only read this vault. |
| OIDC from GitHub | No Azure client secret to store or rotate. |
| Answers off by default | They cost money. When on, `/ask` needs a key and is capped at 5 answers a minute (`askPerMinute`). |
| Log cap of 0.1 GB a day, max 1 replica | Limits what a demo can cost. |

Container Apps includes a monthly free grant and charges nothing at zero replicas
([pricing](https://azure.microsoft.com/en-us/pricing/details/container-apps/)). Key Vault and Log Analytics
are billed separately by use. Set a budget alert on the resource group anyway.

## One-time setup

You need rights to create app registrations and to assign roles in the subscription.

1. Create the resource group and an identity that only this repo's `production` environment can use:

   ```bash
   REPO=<owner>/azure-runbook-rag; RG=rg-runbook-rag; LOCATION=<region>
   az group create -n $RG -l $LOCATION
   APP_ID=$(az ad app create --display-name github-runbook-rag --query appId -o tsv)
   az ad sp create --id $APP_ID
   az ad app federated-credential create --id $APP_ID --parameters "{
     \"name\": \"github-production\", \"issuer\": \"https://token.actions.githubusercontent.com\",
     \"subject\": \"repo:$REPO:environment:production\", \"audiences\": [\"api://AzureADTokenExchange\"]}"
   SCOPE=$(az group show -n $RG --query id -o tsv)
   # Contributor creates the resources; the second role lets the template grant the app access to the vault.
   for ROLE in "Contributor" "Role Based Access Control Administrator"; do
     az role assignment create --assignee $APP_ID --role "$ROLE" --scope $SCOPE
   done
   for NS in Microsoft.App Microsoft.OperationalInsights Microsoft.KeyVault Microsoft.ManagedIdentity; do
     az provider register -n $NS
   done
   ```

2. In GitHub, create an environment called `production` (add yourself as required reviewer) with the variables
   `AZURE_CLIENT_ID` (`$APP_ID`), `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID` and `AZURE_RESOURCE_GROUP`.
   They are identifiers, not secrets.

3. Run the **deploy** workflow from the Actions tab. The first run pushes the image and then stops, because new
   GHCR packages are private: open the package settings, make it public, and re-run.

## Switching answers on

Give yourself `Key Vault Secrets Officer` on the vault, then store the Anthropic key and a new random key that
callers of `/ask` must send:

```bash
VAULT=<vaultName output>
az keyvault secret set --vault-name $VAULT --name anthropic-api-key --file key.txt  # then delete key.txt
az keyvault secret set --vault-name $VAULT --name ask-api-key --value "$(openssl rand -hex 32)" --output none
```

and run the workflow again with *enable_answers* ticked. The template always requires both secrets, so answers
cannot be switched on without the caller key.

At the default limit a leaked caller key can still trigger up to 7,200 answers a day (5 a minute), and the count
restarts whenever the app scales from zero. Set a spend limit in the Anthropic Console as the hard cap.

## Removing it

`az group delete -n rg-runbook-rag` removes everything. The vault stays recoverable for 7 days.
