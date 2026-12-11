---
id: azure-artifacts-401
title: dotnet restore or npm install fails with 401 against an Azure Artifacts feed
tags: [azure-artifacts, nuget, npm, permissions]
---
## Symptoms
`dotnet restore` fails with `error NU1301: Unable to load the service index for source ... 401 (Unauthorized)`, or npm returns `E401` for a feed in Azure Artifacts.

## Cause
Either the pipeline never authenticated to the feed, or the build identity has no permission on it. Project-scoped feeds only grant access to the project's own build service by default.

## Fix
1. Add the authenticate task before restore: `NuGetAuthenticate@1` for NuGet / dotnet, or `npmAuthenticate@0` (pointing at your `.npmrc`) for npm.
2. In the feed's Settings > Permissions, give the build identity (`<Project> Build Service (<org>)` or `Project Collection Build Service (<org>)`) at least the Feed Reader role, or Feed Publisher to push packages.
3. If the feed has upstream sources, make sure the package exists upstream and the identity may save packages from upstream (Feed and Upstream Reader / Collaborator).

## Verify
Re-run the pipeline; restore completes and the log shows the feed URL being used with credentials.
