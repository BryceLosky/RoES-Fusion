import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from ..modules.spectral_vmamba_module.core.vmamba import VSSM
from utils.config_loader import load_config

class Low_Frequency_Branch(nn.Module):
    def __init__(self, config_path='config/Low_Branch.yaml', **kwargs):
        """
        Initialize the low-frequency fusion branch.

        The branch maps the concatenated low-frequency features from the infrared
        and visible streams to a shared 64-channel representation.
        """
        super(Low_Frequency_Branch, self).__init__()

        vssm_config = {
            'in_chans': 128,
            'num_classes': 0,
            'mode': "org_VMAMBA",
            'dims': [64, 64, 64, 64],
            'depths': [2, 2, 2, 2],
        }

        # Load config from file
        file_config = load_config(config_path)
        low_branch_section = file_config.get('Low_Branch', {})
        low_freq_branch_config = low_branch_section.get('Low_Frequency_Branch', {})
        vmamba_config_from_file = low_branch_section.get('VMamba', {})

        # Separate nested vssm_config and top-level params
        file_vssm_params = low_freq_branch_config.get('vssm_config', {})
        other_params = {k: v for k, v in low_freq_branch_config.items() if k != 'vssm_config'}

        # Extract and flatten the nested CrossScan dictionary
        cross_scan_params = vmamba_config_from_file.pop('CrossScan', {})

        # Update with file config (priority: defaults -> VMamba -> CrossScan -> LFB -> vssm_config)
        vssm_config.update(vmamba_config_from_file)
        vssm_config.update(cross_scan_params)
        vssm_config.update(other_params)
        vssm_config.update(file_vssm_params)

        # Update default config with any user-provided kwargs
        vssm_config.update(kwargs)

        # Instantiate the VMamba model
        self.vssm = VSSM(**vssm_config)

    def forward(self, x):
        """
        Forward pass with sequential rotation to minimize memory peak.
        By processing 4 rotations one-by-one instead of in parallel batch,
        we reduce VSSM activation memory by 75%.
        """
        B, C, H, W = x.shape
        rotations = [0, 90, 180, 270]

        processed_outputs = []

        for angle in rotations:
            x_rot = TF.rotate(x, angle)
            y_rot = self.vssm(x_rot)
            y_inv_rot = TF.rotate(y_rot, -angle)
            processed_outputs.append(y_inv_rot)
            del x_rot, y_rot

        out, _ = torch.max(torch.stack(processed_outputs), dim=0)
        del processed_outputs

        if out.shape[-2:] != (H, W):
            out = torch.nn.functional.interpolate(out, size=(H, W), mode='bilinear', align_corners=False)

        return out
