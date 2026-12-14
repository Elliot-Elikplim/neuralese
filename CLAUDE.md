# Neuralese

A compiled programming language. The compiler is a Python package in `src/neuralese`; the standard library is in
`lib/std`. See `docs/ARCHITECTURE.md` before changing the compiler and `CONTRIBUTING.md` for the workflow.
Run `make test` and `make lint` before every commit. `docs/STATUS.md` says where the work stands and what comes next.

## Mandatory standards

This project follows Elliot's standards (repository `Elliot-Elikplim/standards-mcp`, served by the `standards` MCP server). They are mandatory at every step.

- Read `MANDATORY.md` first (`mandatory_rules`), then call `task_requirements` for each task and report against `CHECKLIST.md` at the end.
- Design the full UI/UX in a design tool the agent can use over MCP (Penpot, Figma, Pencil or another) and get the owner's approval before writing any interface code; design changes go to the design first, then the code.
- Apps: collapsible sidebar on desktop, hamburger drawer on phones. Websites: top nav on desktop, hamburger on phones. No horizontal scroll from 320 px.
- Confirm sign out, every delete, role, permission and important setting changes, bulk sends, publishing and payments; re-authenticate for security changes; Undo for routine actions.
- Server-side authorization and validation, bounded inputs, no secrets in code or bundles, server pagination, error state per section.
- Never commit to `main`: branch, pull request, owner review.
- Do not change established design, structure or architecture unless the owner asks; follow the owner's UI preferences.
- No em dashes and no AI phrasing in any user-facing text or documentation.
