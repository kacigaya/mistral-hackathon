# Working agreement

## Conventional Commits

Use `type(scope): summary` for commits and PR titles. The scope is optional. Start the summary with a verb.

- `feat` adds a feature.
- `fix` fixes a bug.
- `docs`, `refactor`, `perf`, `test`, `build`, `ci`, and `chore` describe other changes.

Examples: `feat(search): add result filters` and `docs: explain local setup`.

For breaking changes, add `!` before the colon or add a `BREAKING CHANGE:` footer. Explain what callers need to change.

## Pull requests

1. Create a branch from `main` for each change. Tell the group before you edit a shared area.
2. Review the diff against `main`. Check whether the branch already has a PR.
3. Use the [PR template](.github/pull_request_template.md) from Claude's `$open-pr` skill. In Summary, state the problem and how the change solves it. In Changes, list the main edits.
4. In Checks, give each check its own bullet. Include the command or test, its result, and the count when available. List any check you skipped and why. Remove Screenshots when there are no screenshots.
5. Check the title, description, and attachments for secrets and private details. Apply any matching labels that already exist.
6. Ask one of the other three contributors for review. Resolve review feedback and wait for required checks before merging. Squash merge and use the Conventional Commit PR title for the squash commit.
