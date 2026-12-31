# Contributing

Start with a GitHub issue describing the problem, intended result and acceptance
criteria. Check [project status](docs/project_status.md) and existing issues so
the work builds on what is already implemented.

## Branch and scope

Start each piece of work from an up-to-date `main`:

```sh
git switch main
git pull --ff-only
git switch -c docs/3-contribution-workflow
```

Replace the example branch with the appropriate pattern:

- `feature/<issue>-<slug>` for new behavior.
- `fix/<issue>-<slug>` for bug fixes and CI repairs.
- `docs/<issue>-<slug>` for documentation.

Keep one focused issue per PR. Closely related issues may share a PR when their
scope and acceptance criteria are explicitly linked. Split independent changes
into separate issues and PRs. Preserve unrelated local changes.

## Validate the change

Use Python 3.12 and the committed lockfile. Run the checks relevant to the change
and record the commands and results in the PR:

```sh
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run pytest
uv run momentum-breakout validate-config
uv run momentum-breakout validate-protocol
uv run momentum-breakout worked-example
uv build --no-sources
bash .github/scripts/smoke-packages.sh
```

For documentation-only changes, check local links, commands and the rendered
Markdown. GitHub still runs the required `check` and `package` jobs on every PR.
Add or update behavioral tests when changing financial logic, temporal boundaries,
artifact handling or replay masking; model performance is not a test assertion.

Keep downloaded histories, generated artifacts, credentials and ignored local
planning files out of commits. Use synthetic test data, preserve the reserved
holdout until its planned evaluation, and update tracked methodology/status docs
when behavior changes.

## Open and review the PR

Target `main` and use the PR template. Describe the concrete problem and resulting
behavior, link the issue with `Closes #N`, and include validation evidence and any
remaining limitations. Link related issues explicitly; only use closing references
for work the PR completes. If using the GitHub CLI, prepare the description in a
file and pass it with `gh pr create --base main --body-file <path>`.

Review the complete diff before requesting review. Address applicable reviewdog
diagnostics and safe-fix suggestions, then push the changes and wait for the
latest checks. Resolve review conversations after addressing the feedback. A
clean static review does not verify research validity or accounting correctness.

Merge only when the issue's acceptance criteria are met, the latest `check` and
`package` jobs pass, the branch is up to date and review conversations are resolved.
These rules apply to administrators too. Human approval is optional for this
solo-maintained repo; inspecting the diff before merge is still part of the
workflow. After merging, start the next issue from the updated `main`.

See [CI and automated review](docs/ci.md) for job details, reviewer limitations,
fork behavior and the versioned branch-protection settings.
