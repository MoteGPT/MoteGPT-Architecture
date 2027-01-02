# Reporting security issues

For a suspected vulnerability, use **Security → Report a vulnerability** on GitHub if available. If this option is missing, open an issue asking for a private reporting channel. Keep technical details, credentials, private corpora and model files out of public issues.

In the private report, include the affected commit, environment, impact and minimal steps using synthetic data. Remove secrets and personal paths from logs. Revoke exposed credentials immediately.

## Local use

- Run code and load checkpoints only from trusted sources. A matching checksum detects changes relative to a manifest; it cannot establish who produced the manifest.
- Keep the chat API on loopback. It has no user authentication. Do not forward its port or expose it through a public proxy.
- Keep private evaluation files and training inputs outside the public file set. Git ignore rules do not protect files already tracked or committed.
