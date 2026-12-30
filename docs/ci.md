# CI and automated PR review

Open a focused pull request targeting `main` and link its issue with `Closes #N`.
Follow the [contribution guide](../CONTRIBUTING.md) for branch names, scope and
review steps; GitHub supplies the repository's PR template when opening a PR.
Every PR runs these required GitHub Actions jobs:

- `check`: locked installation, Ruff lint/format checks, synthetic pytest suite,
  config validation and the offline worked example.
- `package`: build a wheel and source distribution, install each into its own
  fresh environment using locked runtime constraints, and test imports and CLI
  commands from a temporary directory outside the checkout.

Run the same checks locally:

```sh
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run pytest
uv run momentum-breakout validate-config
uv run momentum-breakout worked-example
uv build --no-sources
bash .github/scripts/smoke-packages.sh
```

## Automatic review and fix suggestions

[reviewdog](https://github.com/reviewdog/reviewdog) posts Ruff diagnostics on
changed lines and [inline suggestions](https://github.com/reviewdog/action-suggester)
from Ruff's safe fixes and formatter. It runs when a same-repository PR opens,
is reopened or receives new commits. It uses the workflow's built-in GitHub
token; no paid reviewer subscription or model API key is required.

Suggestions are advisory. Review and apply them in GitHub, or run `uv run ruff
check --fix .` and `uv run ruff format .` locally, then push the resulting commit.
The workflow does not commit changes or enable unsafe fixes. This is static
analysis and formatting review; it does not assess trading logic, research
validity or all possible defects, and is not an AI reviewer. A clean PR may
produce no review comments.

Fork PRs run the required read-only checks. The review job is skipped because
posting review comments requires write access. The workflow does not use
`pull_request_target` to execute fork code with a privileged token.

## Protection of main

Repository settings require a PR, up-to-date passing `check` and `package`
results from the GitHub Actions app, and resolved review conversations. These
rules also apply to administrators; force pushes and branch deletion are blocked.
No human approval count is required for this solo-maintained repository.

The reviewable settings are in
[branch-protection.json](../.github/branch-protection.json). A repository admin
can apply them with:

```sh
gh api --method PUT \
  repos/Harsh-pa-thak/Momentum-Breakout-System/branches/main/protection \
  --input .github/branch-protection.json
```

Changing the JSON in a PR does not itself change repository settings. An admin
must apply it and read back the live protection settings. Workflow updates take
effect on `main` only after their PR is merged.
