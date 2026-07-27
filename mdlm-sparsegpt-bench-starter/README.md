# Starter package

This package contains a bootstrap script and an overlay. It intentionally does
not redistribute a complete MDLM checkout.

Run:

```bash
bash bootstrap_from_existing.sh /path/to/mdlm /path/to/sparsegpt /path/to/new-repo
```

The generated repository contains the original MDLM code, audited SparseGPT
reference files, and all newly implemented integration code.
