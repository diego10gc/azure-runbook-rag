---
id: fork-pr-secrets
title: Secret variables are empty in pull request builds from forks
tags: [security, pull-requests, variables]
---
## Symptoms
A pull request from a forked repository builds, but steps that use secret variables fail (empty value, authentication errors), while the same pipeline works on branches in the main repository.

## Cause
By default, Azure Pipelines does not make secrets available to builds of pull requests from forks. This is a security measure: a fork author could otherwise change the pipeline to print or send your secrets.

## Fix
1. Keep secrets out of PR validation: split the pipeline so PR builds only compile and run tests that need no secrets.
2. Run secret-dependent steps after merge, or after a maintainer reviews the change.
3. The setting "Make secrets available to builds of forks" exists in the pipeline's trigger settings, but enabling it exposes secrets to untrusted code. Only consider it for private forks inside your organization.
4. Use "Require a team member's comment before building a pull request" for public projects.

## Verify
PR builds from forks pass without needing secrets; deployments run only after merge.
