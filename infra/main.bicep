// Azure Container Apps deployment for the runbook RAG service.
// Two steps when answers are wanted: deploy with enableAnswers=false (creates the vault and the
// role assignment), store both keys in the vault, then deploy again with enableAnswers=true.
targetScope = 'resourceGroup'

@description('Region for all resources.')
param location string = resourceGroup().location

@description('Prefix for resource names.')
@minLength(3)
@maxLength(16)
param appName string = 'runbook-rag'

@description('Public container image, pinned to a commit tag.')
param image string

@description('Let /ask call the LLM. Needs the anthropic-api-key and ask-api-key secrets in the vault first.')
param enableAnswers bool = false

@description('Answers per minute per replica, over all callers together.')
@minValue(1)
param askPerMinute int = 5

@description('Upper bound on replicas; also caps compute cost.')
@minValue(1)
@maxValue(5)
param maxReplicas int = 1

var suffix = uniqueString(resourceGroup().id)
var secretName = 'anthropic-api-key'
var askKeyName = 'ask-api-key' // callers of /ask must send it; without it in the vault the deployment fails
var keyVaultSecretsUser = '4633458b-17de-408a-b874-0445c86b69e6'

resource identity 'Microsoft.ManagedIdentity/userAssignedIdentities@2023-01-31' = {
  name: '${appName}-id'
  location: location
}

resource vault 'Microsoft.KeyVault/vaults@2023-07-01' = {
  name: 'kv-${suffix}'
  location: location
  properties: {
    tenantId: tenant().tenantId
    sku: { family: 'A', name: 'standard' }
    enableRbacAuthorization: true
    enableSoftDelete: true
    softDeleteRetentionInDays: 7
  }
}

// The app may read secrets from this vault and nothing else.
resource readSecrets 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(vault.id, identity.id, keyVaultSecretsUser)
  scope: vault
  properties: {
    principalId: identity.properties.principalId
    principalType: 'ServicePrincipal'
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', keyVaultSecretsUser)
  }
}

resource logs 'Microsoft.OperationalInsights/workspaces@2023-09-01' = {
  name: '${appName}-logs'
  location: location
  properties: {
    sku: { name: 'PerGB2018' }
    retentionInDays: 30
    workspaceCapping: { dailyQuotaGb: json('0.1') } // a demo should never produce a log bill
  }
}

resource environment 'Microsoft.App/managedEnvironments@2024-03-01' = {
  name: '${appName}-env'
  location: location
  properties: {
    appLogsConfiguration: {
      destination: 'log-analytics'
      logAnalyticsConfiguration: {
        customerId: logs.properties.customerId
        sharedKey: logs.listKeys().primarySharedKey
      }
    }
  }
}

resource app 'Microsoft.App/containerApps@2024-03-01' = {
  name: appName
  location: location
  identity: {
    type: 'UserAssigned'
    userAssignedIdentities: { '${identity.id}': {} }
  }
  properties: {
    managedEnvironmentId: environment.id
    configuration: {
      activeRevisionsMode: 'Single'
      ingress: { external: true, targetPort: 8000, allowInsecure: false }
      secrets: enableAnswers
        ? [
            {
              name: secretName
              keyVaultUrl: '${vault.properties.vaultUri}secrets/${secretName}' // no version: follows rotation
              identity: identity.id
            }
            {
              name: askKeyName
              keyVaultUrl: '${vault.properties.vaultUri}secrets/${askKeyName}'
              identity: identity.id
            }
          ]
        : []
    }
    template: {
      containers: [
        {
          name: 'api'
          image: image
          resources: { cpu: json('0.5'), memory: '1Gi' }
          env: concat(
            [{ name: 'RAG_ANSWERS', value: enableAnswers ? 'on' : 'off' }],
            enableAnswers
              ? [
                  { name: 'ANTHROPIC_API_KEY', secretRef: secretName }
                  { name: 'RAG_ASK_API_KEY', secretRef: askKeyName }
                  { name: 'RAG_ASK_PER_MINUTE', value: string(askPerMinute) }
                ]
              : []
          )
          probes: [
            // Loading the embedding model takes a while, so liveness starts only after startup passes.
            { type: 'Startup', httpGet: { path: '/health', port: 8000 }, periodSeconds: 12, failureThreshold: 10 }
            { type: 'Liveness', httpGet: { path: '/health', port: 8000 }, periodSeconds: 30 }
            { type: 'Readiness', httpGet: { path: '/health', port: 8000 }, periodSeconds: 10 }
          ]
        }
      ]
      scale: {
        minReplicas: 0
        maxReplicas: maxReplicas
        rules: [{ name: 'http', http: { metadata: { concurrentRequests: '10' } } }]
      }
    }
  }
  dependsOn: [readSecrets]
}

output url string = 'https://${app.properties.configuration.ingress.fqdn}'
output vaultName string = vault.name
