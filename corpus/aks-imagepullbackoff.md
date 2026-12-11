---
id: aks-imagepullbackoff
title: AKS pods stuck in ImagePullBackOff when pulling from Azure Container Registry
tags: [aks, acr, kubernetes]
---
## Symptoms
After a deployment, `kubectl get pods` shows `ErrImagePull` or `ImagePullBackOff`. `kubectl describe pod` shows `401 Unauthorized` or `failed to authorize` against `<registry>.azurecr.io`.

## Cause
The AKS cluster's kubelet identity has no pull permission on the registry, or the image tag does not exist (for example the pipeline pushed a different tag than the manifest references).

## Fix
1. Check the tag exists: `az acr repository show-tags -n <registry> --repository <image>`.
2. Grant pull access by attaching the registry: `az aks update -n <cluster> -g <rg> --attach-acr <registry>`. This assigns the AcrPull role to the kubelet identity.
3. Validate from the cluster side: `az aks check-acr -n <cluster> -g <rg> --acr <registry>.azurecr.io`.
4. If the registry has public network access disabled, the cluster needs a private endpoint route and private DNS for the registry.

## Verify
`kubectl rollout status deployment/<name>` completes and pods are Running.
