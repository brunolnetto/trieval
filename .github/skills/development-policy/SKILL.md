# Development Policy - trieval

## GitFlow Workflow

- **main**: Production release branch (PR review required)
- **develop**: Integration branch (PR review required)
- **feature/***, **fix/***, **docs/***: Feature branches from `develop`

## Commit Format

Conventional commits enforced by commitlint:

- **Type**: feat, fix, docs, refactor, test, perf, build, ci, chore, revert
- **Scope**: models, metrics, graph, evaluator, tests, ci, docs, deps
- **Format**: `<type>(<scope>): <subject>`

## Quality Gates (Non-Negotiable)

✅ **Test Coverage**: 100% (statement + branch)
✅ **Cyclomatic Complexity**: Average ≤ 10 (Grade B)
✅ **File Sizes**: All ≤ 400 lines
