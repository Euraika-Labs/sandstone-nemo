# Security policy

## Reporting a vulnerability

[Report privately to the maintainers](https://github.com/Euraika-Labs/sandstone-nemo/security/advisories/new) using GitHub private vulnerability reporting. Do not post suspected vulnerabilities in public issues, discussions or pull requests.

Include the affected revision, component, observed impact and a minimal description using synthetic data. Remove credentials, private prompts, internal addresses and personal information. Do not attach model weights or raw logs. Continue the conversation in the private advisory so maintainers can coordinate fixes and disclosure with you.

## Supported versions

This is an experimental source release. Security fixes target the latest `main` branch. No older snapshot has a guaranteed backport or support window. Report issues even if you are unsure which versions are affected.

Keep the server bound to loopback unless you have configured authentication and appropriate network controls. Only use model files you trust and verify their checksums.
