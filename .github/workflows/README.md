# GitHub Actions Workflows

## Test Workflow

**File:** `test.yml`

**Purpose:** Runs the complete UnifyWeaver test suite on pull requests, pushes to `main`, and manual runs.

### What it tests:
- ✅ Constraint analyzer (6 tests)
- ✅ Stream compiler
- ✅ Recursive compiler
- ✅ Advanced recursion (24 tests)
- ✅ Constraint integration
- ✅ C# query graph and scan calibration policy/wrapper contracts (unit test + dry-run command shape)
- ✅ Inference test runner generation
- ✅ Generated bash script syntax validation

### Behavior:
- **Non-blocking:** Pushes always succeed, tests run in background
- **Runs on:** Pull requests to any branch, pushes to `main`, and manual runs (Actions → Run workflow). Pushes to other branches without a PR are not tested automatically; add the branch to `on.push.branches` in `test.yml` if it needs that.
- **Replaced runs:** a new push to a pull request cancels that pull request's older run. Runs on `main`, manual runs and re-runs are never cancelled and never cancel another run. The newest commit still has to pass every check.
- **Duration:** ~3-5 minutes
- **Notifications:** Email on failure (can be disabled in GitHub settings)

### How to disable temporarily:
1. Rename `test.yml` to `test.yml.disabled`
2. Commit and push

### How to modify:
Just edit `test.yml` and push. Changes take effect immediately.

### How to add a badge to README:

```markdown
![Tests](https://github.com/s243a/UnifyWeaver/actions/workflows/test.yml/badge.svg)
```

This will show:
- ✅ Green badge when tests pass
- ❌ Red badge when tests fail
- 🟡 Yellow badge when tests are running
