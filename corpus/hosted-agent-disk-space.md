---
id: hosted-agent-disk-space
title: Build fails with "No space left on device" on a Microsoft-hosted agent
tags: [microsoft-hosted, disk, docker]
---
## Symptoms
A build that produces large artifacts or Docker images fails with `No space left on device` or `System.IO.IOException: There is not enough space on the disk`.

## Cause
Microsoft-hosted agents come with a fixed, limited amount of free disk, and much of the image is taken by preinstalled tools. Large Docker layers, node_modules, or test outputs can fill it.

## Fix
1. Print usage early in the job (`df -h` on Linux) to see how much space is free and where it goes.
2. Remove what the job does not need: `docker system prune -af` before builds, delete intermediate build outputs, and avoid copying the whole repo into artifacts.
3. On Linux images, delete large preinstalled toolsets the job does not use (for example unused SDKs under /usr/share or /opt).
4. If the job genuinely needs more disk, use a self-hosted agent or a Managed DevOps Pool with larger disks.

## Verify
`df -h` at the end of the job shows headroom, and the build succeeds on several consecutive runs.
