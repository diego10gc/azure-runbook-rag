---
id: shallow-fetch-depth
title: GitVersion or git describe fails because the checkout is shallow
tags: [git, checkout, versioning]
---
## Symptoms
Versioning tools fail or produce wrong versions, for example GitVersion reports it cannot find a commit or tag, `git describe` says "No names found", or a diff against main fails because the base commit is missing.

## Cause
New YAML pipelines use a shallow fetch with depth 1 by default, so only the latest commit is downloaded and history and tags are missing.

## Fix
Set the fetch depth on the checkout step. `0` means full history:
```yaml
steps:
- checkout: self
  fetchDepth: 0
  fetchTags: true
```
You can also change it in the pipeline settings UI (Triggers > YAML > Get sources > Shallow fetch). Full history makes checkout slower for large repositories, so use it only in pipelines that need history.

## Verify
`git log --oneline | wc -l` in the job shows more than one commit, and `git tag` lists the tags.
