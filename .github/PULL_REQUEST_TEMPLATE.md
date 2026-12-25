## Summary

<!-- Briefly describe what this PR changes and why. -->

## Type of Change

- [ ] Bug fix
- [ ] New feature / merge method / architecture profile
- [ ] UI / UX improvement
- [ ] Launcher / packaging / Python runtime
- [ ] Documentation update
- [ ] Refactor / tests

## Verification Checklist

- [ ] Backend lint clean: `cd backend && uv run ruff check .` *(or `.\.venv\Scripts\python.exe -m ruff check .`)*
- [ ] Backend tests pass: `cd backend && uv run pytest` *(or `.\.venv\Scripts\python.exe -m pytest`)*
- [ ] Frontend typecheck clean: `cd frontend && npm run typecheck`
- [ ] Frontend lint clean: `cd frontend && npm run lint`
- [ ] Frontend tests pass: `cd frontend && npm run test`
- [ ] Frontend production build passes: `cd frontend && npm run build`
- [ ] Model roots remain strictly read-only and no pickle deserialization was introduced

## Screenshots (if UI changed)

<!-- Attach before/after screenshots for any visual or layout updates. -->
