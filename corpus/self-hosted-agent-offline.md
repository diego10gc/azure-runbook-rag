---
id: self-hosted-agent-offline
title: Self-hosted agent shows Offline in the agent pool
tags: [self-hosted-agent, agent-pool, networking]
---
## Symptoms
Jobs targeting a self-hosted pool stay queued with "waiting for an available agent". In Organization settings > Agent pools the agent is listed as **Offline**.

## Cause
Common causes, in order of likelihood:
- The agent service is stopped (machine rebooted, service crashed, or it was started interactively with `run.sh` and the session closed).
- The machine lost outbound HTTPS (port 443) access to Azure DevOps (dev.azure.com and the related service URLs), often after a proxy or firewall change.
- The agent version is too old and failed to auto-update.

Note: the personal access token (PAT) is only used to register the agent. An expired PAT does not make an already registered agent go offline.

## Fix
1. Check the service. Linux: `sudo ./svc.sh status` in the agent folder, then `sudo ./svc.sh start`. Windows: start the `vstsagent.*` service in services.msc.
2. Read the newest log in the agent's `_diag` folder for connection or proxy errors.
3. Test connectivity from the machine: `curl -I https://dev.azure.com/<org>`.
4. If the agent is outdated, download the current agent package and re-run `config.sh` / `config.cmd`.

## Verify
The agent shows **Online** and idle in the pool, and a queued job is picked up.
