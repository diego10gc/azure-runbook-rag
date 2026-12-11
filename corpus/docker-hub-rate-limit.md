---
id: docker-hub-rate-limit
title: Docker build fails with "toomanyrequests: You have reached your pull rate limit"
tags: [docker, acr, registry]
---
## Symptoms
`docker build` or `docker pull` fails with `toomanyrequests: You have reached your pull rate limit.` when pulling base images from Docker Hub.

## Cause
Docker Hub limits anonymous and free-account pulls per IP address over time. Shared build agents share outbound IPs, so they hit the limit quickly.

## Fix
1. Authenticate to Docker Hub before pulling, using a Docker Registry service connection and the Docker@2 `login` command. Authenticated pulls get a higher limit.
2. Better: import or cache the base images in your own Azure Container Registry (`az acr import`, or an ACR cache rule for docker.io) and change the `FROM` lines to point at ACR.
3. Pin base images by tag or digest so the cache is reused.

## Verify
The build pulls base images from `<registry>.azurecr.io` (or with credentials) and no 429 errors appear over several runs.
