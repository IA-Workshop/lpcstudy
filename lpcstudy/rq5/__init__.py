"""Hold the shared modules of the RQ5 Central Fair experiments.

RQ5 is the fifth research question of the Central Fair protocol, "Central
Fair Experiments.pdf". The plan of the experiments is
docs/agent/notes/rq5/plan-master.md. The shared modules are:

* ``guard``: refuse every seed that is not a readable development seed.
* ``origins``: build the forecast start points and their noisy histories.
  The CP and PLP forecasters use the same histories.
* ``store``: write and read the records of each cell. The oracle values
  are in a separate file.
* ``spec``: define the experiment specification, the ``run()`` protocol
  and the manifest schema.
"""

import sys

from lpcstudy.phase_j import learner

# The saved RQ5 models (``.joblib``) name ``lpcstudy.phase_j``, the module
# that held ``Setting`` when they were made. The name must stay loadable.
sys.modules.setdefault("lpcstudy.contribution", learner)
