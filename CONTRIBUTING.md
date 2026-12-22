# Contributing to TT-Atom

Thank you for contributing to TT-Atom.

## Before Opening a Pull Request

1. Keep changes focused and minimal. Do not commit model weights or gated datasets.
2. Run the CPU unit test suite locally:
   ```bash
   pytest -q
   ```
   Device tests require Tenstorrent hardware and should only be run on dedicated cards.
3. Preserve license and SPDX headers in files you modify. Custom TT-Metal kernels under `custom_kernels/` use Apache-2.0 SPDX headers.
4. Do not add third-party code or model weights without verifying license compatibility and updating `NOTICE`.

## License & Contributions

By submitting a pull request, you agree that your contribution is submitted under the license governing the files you modify (see `LICENSE` and `NOTICE`). Org DCO/CLA requirements may apply after repository transfer.
