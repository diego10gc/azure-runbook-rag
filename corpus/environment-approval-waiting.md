---
id: environment-approval-waiting
title: Deployment stage stuck in "Waiting" for approvals and checks
tags: [environments, approvals, release]
---
## Symptoms
A deployment stage shows **Waiting** and "1 check pending" or "Approval needed" and does not continue.

## Cause
The stage targets an environment (or uses a service connection, agent pool or repository) that has approvals and checks configured. The run waits until all checks pass or someone approves. If nobody approves before the check's timeout, the stage fails.

## Fix
1. Open the run and select the pending check to see which approvers are required and which checks (business hours, Azure Monitor query, exclusive lock, required template) are still running.
2. Ask a listed approver to approve. Approvers can be users or groups; the person who queued the run may be blocked from approving their own run if that option is set.
3. If the check is "Exclusive lock", another run is deploying to the same environment; it continues once that run finishes.
4. To change who approves, edit Pipelines > Environments > <env> > Approvals and checks.

## Verify
The stage moves from Waiting to Running, and the environment's deployment history shows the run.
