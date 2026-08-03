import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops.layers.torch import Rearrange

   
class CrossScan(nn.Module):

    def __init__(self, csms6s_mode, top_k, knn, alpha, ambiguity, binary, division_rate, device, weights, topk):
        super().__init__()
        self.csms6s_mode = csms6s_mode
        self.top_k = top_k
        self.knn = knn
        self.alpha = alpha
        self.ambiguity = ambiguity
        self.device = device
        self.binary = binary
        self.division_rate = division_rate

        self.weights = weights
        self.topk = topk

    def adjacency(self, feature_vector):
        batch_size, num_nodes, feature_dim = feature_vector.shape
        curr_device = feature_vector.device

        if self.topk == 'yes':
            chunk_size = 1024
            all_values = []
            all_indices = []

            for i in range(0, num_nodes, chunk_size):
                end_idx = min(i + chunk_size, num_nodes)
                dist_chunk = torch.cdist(feature_vector[:, i:end_idx, :], feature_vector, p=2)

                if self.weights == 'old':
                    weight_chunk = torch.exp(-1 * self.alpha * (dist_chunk)**2)
                elif self.weights == 'new':
                    sigma = torch.mean(dist_chunk)
                    dist_chunk.pow_(2).div_(-2 * (sigma ** 2)).exp_()
                    weight_chunk = dist_chunk

                val, idx = torch.topk(weight_chunk, self.knn, dim=2, largest=True)
                all_values.append(val)
                all_indices.append(idx)
                del dist_chunk, weight_chunk

            value = torch.cat(all_values, dim=1)
            indices = torch.cat(all_indices, dim=1)

            row_idx = torch.arange(num_nodes, device=curr_device).view(1, num_nodes, 1).expand(batch_size, num_nodes, self.knn)
            batch_idx = torch.arange(batch_size, device=curr_device).view(batch_size, 1, 1).expand(batch_size, num_nodes, self.knn)

            indices_sparse = torch.stack([batch_idx.flatten(), row_idx.flatten(), indices.flatten()], dim=0)
            indices_sym = torch.stack([batch_idx.flatten(), indices.flatten(), row_idx.flatten()], dim=0)

            all_indices = torch.cat([indices_sparse, indices_sym], dim=1)
            all_values = torch.cat([value.flatten(), value.flatten()], dim=0)

            adjacency_sparse = torch.sparse_coo_tensor(
                all_indices,
                all_values,
                size=(batch_size, num_nodes, num_nodes),
                device=curr_device,
            ).coalesce()

            return adjacency_sparse
        elif self.topk == 'no':
            return torch.cdist(feature_vector, feature_vector, p=2)

    def compute_normalized_adjacency(self, adjacency):
        """Normalize dense or sparse adjacency matrices as A_norm = D^-0.5 * A * D^-0.5."""
        if not adjacency.is_sparse:
            degree = torch.sum(adjacency, dim=2)
            eps = 1e-5
            D_inv_sqrt = torch.pow(degree + eps, -0.5)
            adjacency.mul_(D_inv_sqrt.unsqueeze(-1))
            adjacency.mul_(D_inv_sqrt.unsqueeze(-2))
            return adjacency
        else:
            degree = torch.sparse.sum(adjacency, dim=2).to_dense()
            eps = 1e-5
            D_inv_sqrt = torch.pow(degree + eps, -0.5)

            indices = adjacency.indices()
            values = adjacency.values()

            b_ptr = indices[0]
            row_ptr = indices[1]
            col_ptr = indices[2]

            norm_values = values * D_inv_sqrt[b_ptr, row_ptr] * D_inv_sqrt[b_ptr, col_ptr]

            A_norm = torch.sparse_coo_tensor(
                indices,
                norm_values,
                size=adjacency.size(),
                device=adjacency.device,
            ).coalesce()

            return A_norm

    def topk_eigenvectors(self, eigenvalues, eigenvectors):
        """
        Process eigenvalues and eigenvectors.
        For eigenvalues mu computed from A_norm, the corresponding L_sym eigenvalues
        are lambda = 1 - mu. The target vectors are associated with the largest
        A_norm eigenvalues except the leading mu = 1 term.
        """
        sorted_eigenvalues, indices = torch.sort(eigenvalues, dim=1)
        sorted_eigenvectors = torch.gather(eigenvectors, 2, indices.unsqueeze(1).expand(-1, eigenvectors.shape[1], -1))

        # Select the target vectors by excluding the largest mu = 1 term and
        # keeping the next largest top_k eigenvectors after sorting.
        start_idx = max(0, sorted_eigenvalues.shape[1] - self.top_k - 1)
        end_idx = sorted_eigenvalues.shape[1] - 1
        smallest_eigenvectors = sorted_eigenvectors[:, :, start_idx:end_idx]

        with torch.no_grad():
            mean_vals = torch.mean(smallest_eigenvectors, dim=2)
            signs = mean_vals.sign()
            signs = signs.unsqueeze(2)
            smallest_eigenvectors *= signs

        sorted_smallest_eigenvectors, new_indices = torch.sort(smallest_eigenvectors, dim=1)
        return sorted_smallest_eigenvectors, new_indices

    def forward(self, features):

        if (self.csms6s_mode == "NORMAL"):
            B, D, H, W = features.shape
            features_reshaped = features.view(B, D, -1).transpose(1, 2)

            evals_list, evecs_list = [], []
            k_target = self.top_k + 1

            for b in range(B):
                feat_single = features_reshaped[b:b+1]
                adj_single = self.compute_normalized_adjacency(self.adjacency(feat_single)).select(0, 0)

                with torch.amp.autocast(device_type='cuda', enabled=False):
                    ev, evc = torch.lobpcg(adj_single.float(), k=k_target, largest=True)
                    evals_list.append(ev.unsqueeze(0).to(features.dtype))
                    evecs_list.append(evc.unsqueeze(0).to(features.dtype))

                del adj_single, feat_single

            eigenvalues = torch.cat(evals_list, dim=0)
            eigenvectors = torch.cat(evecs_list, dim=0)
            sorted_smallest_eigenvectors, topk_eigenvector_indexes = self.topk_eigenvectors(eigenvalues, eigenvectors)
            del eigenvalues, eigenvectors

            return sorted_smallest_eigenvectors, topk_eigenvector_indexes

class CrossMerge(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, ys, vec_indices):
        B, K, D, H, W = ys.shape

        argsorted_vec_indices = torch.argsort(vec_indices, 1).permute(0, 2, 1)
        argsorted_vec_indices = argsorted_vec_indices.unsqueeze(2).expand(-1, -1, D, -1)
        ys_partial = ys[:, :int(K/2), :, :].reshape(B, int(K/2), D, -1)

        result = torch.gather(ys_partial, dim=-1, index=argsorted_vec_indices)

        result_flip = ys[:, int(K/2):, :, :].reshape(B, int(K/2), D, -1).flip(-1)
        result_flip = torch.gather(result_flip, dim=-1, index=argsorted_vec_indices)

        ys = result + result_flip

        return ys

# import selective scan ==============================
try:
    import selective_scan_cuda_oflex
except Exception:
    ...

try:
    import selective_scan_cuda_core
except Exception:
    ...

try:
    import selective_scan_cuda
except Exception:
    ...


# fvcore flops =======================================
def flops_selective_scan_fn(B=1, L=256, D=768, N=16, with_D=True, with_Z=False, with_complex=False):
    """
    u: r(B D L)
    delta: r(B D L)
    A: r(D N)
    B: r(B N L)
    C: r(B N L)
    D: r(D)
    z: r(B D L)
    delta_bias: r(D), fp32

    ignores:
        [.float(), +, .softplus, .shape, new_zeros, repeat, stack, to(dtype), silu]
    """
    assert not with_complex
    # https://github.com/state-spaces/mamba/issues/110
    flops = 9 * B * L * D * N
    if with_D:
        flops += B * D * L
    if with_Z:
        flops += B * D * L
    return flops

# cross selective scan ===============================
class SelectiveScanOflex(torch.autograd.Function):
    @staticmethod
    @torch.amp.custom_fwd(device_type='cuda')
    def forward(ctx, u, delta, A, B, C, D=None, delta_bias=None, delta_softplus=False, nrows=1, backnrows=1, oflex=True):
        ctx.delta_softplus = delta_softplus
        out, x, *rest = selective_scan_cuda_oflex.fwd(u, delta, A, B, C, D, delta_bias, delta_softplus, 1, oflex)
        ctx.save_for_backward(u, delta, A, B, C, D, delta_bias, x)
        return out

    @staticmethod
    @torch.amp.custom_bwd(device_type='cuda')
    def backward(ctx, dout, *args):
        u, delta, A, B, C, D, delta_bias, x = ctx.saved_tensors
        if dout.stride(-1) != 1:
            dout = dout.contiguous()
        du, ddelta, dA, dB, dC, dD, ddelta_bias, *rest = selective_scan_cuda_oflex.bwd(
            u, delta, A, B, C, D, delta_bias, dout, x, ctx.delta_softplus, 1
        )
        return (du, ddelta, dA, dB, dC, dD, ddelta_bias, None, None, None, None)


def selective_scan_flop_jit(inputs, outputs, flops_fn=flops_selective_scan_fn, verbose=True):
    # Truncated for brevity
    B, D, L = inputs[0].type().sizes()
    N = inputs[2].type().sizes()[1]
    flops = flops_fn(B=B, L=L, D=D, N=N, with_D=True, with_Z=False)
    return flops




