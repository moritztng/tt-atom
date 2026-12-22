# Security Policy

## Reporting a Vulnerability

Please report security vulnerabilities privately rather than opening a public GitHub issue.

- **Contact:** Use GitHub Private Vulnerability Reporting on this repository, or email `[security contact pending org transfer]` (placeholder prior to Tenstorrent org transfer).
- **Response target:** We aim to acknowledge reports within 48 hours and provide an assessment or remediation plan promptly.

## Security Notes

- Pretrained checkpoints loaded through external libraries (such as PyTorch `torch.load` or `Calculator` auto-downloads) should only come from trusted sources.
- Gated model weights (such as `facebook/UMA`) are never bundled here; users authenticate with their own Hugging Face token after accepting the upstream license.
