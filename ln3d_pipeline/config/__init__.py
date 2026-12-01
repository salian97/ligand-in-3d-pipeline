"""
Deployment settings for the Ln3DP pipeline.

Two modules live here, and the distinction between them matters:

* ``cluster_settings`` -- the one file to edit to point this pipeline at a
  different account, resource profile or storage location.
* ``retry_policy`` -- how a failed case is classified, and whether it is
  worth resubmitting.

This is deliberately ``ln3d_pipeline.config`` rather than a top-level
``config`` package. The bare name is far too generic to install into a
shared site-packages, where it would shadow any other project's ``config``
module; nesting it under the distribution's own package makes
``pip install .`` safe.

Not to be confused with ``ln3d_pipeline.framework.config``, which holds the
vendored framework's Boltz run configuration (``BoltzConfig``) and has
nothing to do with cluster deployment.
"""
