"""Driver code for the drugbank-in-3d Boltz-2 pipeline.

The Boltz-2 YAML generation and META-Farm orchestration layer lives in the
`drugbank_pipeline.framework` subpackage, vendored from the
`boltz2-parallel-framework` repository at tag v1.1.1. It used to be a git
submodule; it was brought in-tree so that a plain `git clone` yields a
working pipeline and so an archived release contains the whole thing (a
submodule contributes only a commit pointer, not its file contents).
"""
