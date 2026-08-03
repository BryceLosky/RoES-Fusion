# Third-party notices

RoES-Fusion includes or adapts components from third-party open-source projects. Their original copyright and license notices remain applicable to those components.

## VMamba

Portions of `models/modules/spectral_vmamba_module/` are based on VMamba:

- Project: <https://github.com/MzeroMiko/VMamba>
- Upstream license: MIT

## Mamba selective scan

The selective-scan CUDA implementation includes code associated with Mamba and retains copyright notices for Tri Dao:

- Project: <https://github.com/state-spaces/mamba>
- Upstream license: Apache License 2.0

## NVIDIA code

`models/modules/spectral_vmamba_module/kernels/selective_scan/csrc/selective_scan/uninitialized_copy.cuh` contains NVIDIA code under the BSD-style terms reproduced in that file. The copyright notice, license conditions, and disclaimer in the source file must be retained.

## Other dependencies

Python and system dependencies listed in `environment.yml` are distributed under their respective upstream licenses. The Mozilla Public License 2.0 for RoES-Fusion does not replace those licenses.
