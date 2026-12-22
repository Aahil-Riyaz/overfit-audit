# Security Policy

## Scope

`overfit-audit` is a numerical library with a small command line. It makes no network requests and runs no
shell commands. File access is limited to files you name:

- `overfit_audit.adapters.freqtrade` reads Freqtrade output files, which are parsed as JSON and never executed.
- `overfit-audit audit FILE` reads a CSV file as text and never executes anything in it.
- `overfit-audit example FILE` writes one new file and never replaces an existing one.

## Claude Code plugin skills

The repository is also a Claude Code plugin with three skills (`audit-search`, `check-lookahead`,
`trade-null` in `skills/`). A skill is a Markdown file of instructions for the agent; it contains no
code that runs on install. When you use a skill, the agent follows those instructions in your
session and with your permissions:

- If `overfit_audit` is not importable, the skill tells the agent to run `pip install overfit-audit`,
  which downloads the package from PyPI.
- The agent reads the data files you point it at and runs Python on them.
- `check-lookahead` calls your signal function many times on cut and changed copies of your data,
  so it runs your code. Use it only on code you would run yourself.

Installing the plugin follows this repository's default branch, so read changes to `skills/` before
updating it. A skill that tells the agent to do anything beyond the steps above (network access,
writing outside your project, running commands you did not ask for) is a security issue; report it
as below.

Results are statistical estimates. A wrong or misleading number (for example from a formula error) is a
bug, not a security issue; please report it as a normal issue with a minimal example.

## Supported versions

Only the latest release on PyPI receives fixes.

## Reporting a vulnerability

If you find a security issue, for example a crafted input file that makes the Freqtrade reader do
something other than read it:

- Do **not** open a public issue with exploit details before a fix is available.
- Report it privately through GitHub Security Advisories on this repository ("Security" ->
  "Report a vulnerability"), with minimal reproduction steps and the affected version.
- Expect an initial acknowledgement within 7 days.
