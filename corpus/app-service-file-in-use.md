---
id: app-service-file-in-use
title: App Service deployment fails with ERROR_FILE_IN_USE
tags: [app-service, deployment, windows]
---
## Symptoms
The AzureWebApp or AzureRmWebAppDeployment task fails with `ERROR_FILE_IN_USE` or "Web Deploy cannot modify the file ... on the destination because it is locked by an external process".

## Cause
On Windows App Service, the running app holds locks on its DLLs, so Web Deploy cannot overwrite them while the site runs.

## Fix
1. Prefer run-from-package: set the app setting `WEBSITE_RUN_FROM_PACKAGE=1` (the deployment task can do this with the RunFromPackage deployment method). The site mounts the zip read-only, so there is nothing to lock.
2. Or enable "Take App Offline" (`TakeAppOfflineFlag: true`) so an app_offline.htm stops the app during the copy.
3. Best for production: deploy to a staging slot, warm it up, then swap slots. This also gives zero-downtime releases and a quick rollback.

## Verify
The deployment task succeeds and the site's Deployment Center shows the new build.
