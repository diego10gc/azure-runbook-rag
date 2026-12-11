---
id: yaml-template-expressions
title: Variable is empty or literal in YAML (template vs runtime vs macro syntax)
tags: [yaml, variables, templates]
---
## Symptoms
A condition never matches, a template parameter is empty, or a value prints literally as `$(myVar)`.

## Cause
Azure Pipelines YAML has three syntaxes that are evaluated at different times:
- `${{ variables.x }}` / `${{ parameters.x }}`: **template expression**, evaluated at compile time, before the run starts. It cannot see variables that are set by scripts during the run.
- `$[ variables.x ]`: **runtime expression**, evaluated when the job or stage starts. Used in conditions and to set variables.
- `$(x)`: **macro syntax**, replaced just before a task runs. If the variable does not exist, the text stays as `$(x)`.

## Fix
1. Use `${{ }}` for parameters, template logic and anything that changes the shape of the pipeline (each/if).
2. Use `$[ ]` in `condition:` and for variables that depend on output of earlier jobs, for example `$[ dependencies.Build.outputs['setVar.version'] ]`.
3. Use `$(x)` inside task inputs and scripts.
4. To pass a value from a script to later steps, write `echo "##vso[task.setvariable variable=x;isOutput=true]value"` and give the step a `name`.

## Verify
Download the expanded YAML from the run (… > Download logs, or "View YAML" on the run) to check how templates were expanded.
