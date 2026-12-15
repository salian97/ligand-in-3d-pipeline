"""
Isolate the suite from whoever is running it.

`ln3d_pipeline.config.cluster_settings` resolves every setting through the
environment and a config file, so without this the answers depend on the
machine: a developer with `~/.config/ln3dp/config.toml`, or with
`LN3DP_MEM_PER_TASK` exported for a small run, would get different results
from CI. That is not hypothetical -- see the docstring of
`test_alphafold.AlphaFold2ResourcesTest.test_it_does_not_simply_inherit_boltz_resources`,
which records a test failing exactly that way.

Both halves are needed, because there are two ways in. Clearing the
variables closes the shell; `LN3DP_CONFIG` closes the files, and it closes
them completely because it *replaces* the ambient ones rather than merging
with them. Pointed at a committed empty file, it means the suite sees the
committed defaults and nothing else.

Here rather than in a fixture or a setUp, because the settings are
module-level constants bound at import: whichever test module imports them
first decides for the whole run, so this has to happen before any of them
does. Tests that want to exercise the config layer itself override these
within their own setUp -- see tests/test_config_sources.py.
"""

import os
from pathlib import Path

for _variable in [name for name in os.environ if name.startswith("LN3DP_")]:
    del os.environ[_variable]

os.environ["LN3DP_CONFIG"] = str(
    Path(__file__).resolve().parent / "fixtures" / "no_config.toml"
)
