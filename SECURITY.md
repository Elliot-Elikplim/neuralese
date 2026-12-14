# Security policy

## Supported versions

Neuralese has not had a release yet. Security fixes go to `main`.

## Reporting a vulnerability

Report vulnerabilities privately through GitHub: on the repository page, open **Security**, then **Report a
vulnerability**. Do not open a public issue. Include the affected version or commit, a program or request that
shows the problem, and its impact.

Examples of security issues: generated code that reads or writes out of bounds without a panic, a way to make the
`std.http` server crash, hang or exceed its limits from the network, or the compiler running code from a source
file at compile time.
