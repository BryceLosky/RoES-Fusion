import numpy as np
import math
import torch
import torch.nn.functional as F

device_global = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def EN_function(image_tensor):
    histogram = torch.histc(image_tensor, bins=256, min=0, max=255)
    histogram = histogram / histogram.sum()
    entropy = -torch.sum(histogram * torch.log2(histogram + 1e-7))
    return entropy

def CE_function(ir_img_tensor, vi_img_tensor, f_img_tensor):
    ir_img_tensor = torch.sigmoid(ir_img_tensor)
    vi_img_tensor = torch.sigmoid(vi_img_tensor)
    f_img_tensor = torch.sigmoid(f_img_tensor)
    epsilon = 1e-7
    f_img_tensor = torch.clamp(f_img_tensor, epsilon, 1.0 - epsilon)
    true_tensor = (ir_img_tensor + vi_img_tensor) / 2
    true_tensor = torch.clamp(true_tensor, epsilon, 1.0 - epsilon)
    return F.binary_cross_entropy(f_img_tensor, true_tensor)

def SF_function(image_tensor):
    RF = image_tensor[1:, :] - image_tensor[:-1, :]
    CF = image_tensor[:, 1:] - image_tensor[:, :-1]
    RF1 = torch.sqrt(torch.mean(RF ** 2))
    CF1 = torch.sqrt(torch.mean(CF ** 2))
    return torch.sqrt(RF1 ** 2 + CF1 ** 2)

def SD_function(image_tensor):
    m, n = image_tensor.shape
    u = torch.mean(image_tensor)
    return torch.sqrt(torch.sum((image_tensor - u) ** 2) / (m * n))

def AG_function(image_tensor):
    grady, gradx = torch.gradient(image_tensor)
    s = torch.sqrt((gradx ** 2 + grady ** 2) / 2)
    return torch.sum(s) / (image_tensor.shape[0] * image_tensor.shape[1])

def Hab_torch(im1, im2, gray_level):
    im1 = im1.long().flatten()
    im2 = im2.long().flatten()
    idx = im1 * gray_level + im2
    h = torch.bincount(idx, minlength=gray_level**2).view(gray_level, gray_level).float()
    h = h / h.sum()
    im1_marg = h.sum(dim=1)
    im2_marg = h.sum(dim=0)
    H_x = -torch.sum(im1_marg[im1_marg > 0] * torch.log2(im1_marg[im1_marg > 0]))
    H_y = -torch.sum(im2_marg[im2_marg > 0] * torch.log2(im2_marg[im2_marg > 0]))
    H_xy = -torch.sum(h[h > 0] * torch.log2(h[h > 0]))
    return (H_x + H_y - H_xy).item()

def MI_function(A, B, F, gray_level=256):
    MIA = Hab_torch(A, F, gray_level)
    MIB = Hab_torch(B, F, gray_level)
    return MIA + MIB

def fspecial_gaussian_size(size, sigma, device):
    x = torch.linspace(-size[0]//2, size[0]//2, size[0], device=device)
    y = torch.linspace(-size[1]//2, size[1]//2, size[1], device=device)
    x, y = torch.meshgrid(x, y, indexing='ij')
    g = torch.exp(-(x**2 + y**2) / (2 * sigma**2))
    return g / g.sum()

def convolve2d_tensor(input, kernel):
    kernel = kernel.unsqueeze(0).unsqueeze(0).to(input.device)
    return F.conv2d(input.unsqueeze(0).unsqueeze(0), kernel, padding=kernel.shape[2] // 2)[0][0]

def vifp_mscale(ref, dist):
    sigma_nsq = 2
    num = 0
    den = 0
    for scale in range(1, 5):
        N = 2 ** (4 - scale + 1) + 1
        win = fspecial_gaussian_size((N, N), N / 5, ref.device)
        if scale > 1:
            ref = convolve2d_tensor(ref, win)
            dist = convolve2d_tensor(dist, win)
            ref = ref[::2, ::2]
            dist = dist[::2, ::2]
        mu1 = convolve2d_tensor(ref, win)
        mu2 = convolve2d_tensor(dist, win)
        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2
        sigma1_sq = convolve2d_tensor(ref * ref, win) - mu1_sq
        sigma2_sq = convolve2d_tensor(dist * dist, win) - mu2_sq
        sigma12 = convolve2d_tensor(ref * dist, win) - mu1_mu2
        sigma1_sq[sigma1_sq < 0] = 0
        sigma2_sq[sigma2_sq < 0] = 0
        g = sigma12 / (sigma1_sq + 1e-10)
        sv_sq = sigma2_sq - g * sigma12
        g[sigma1_sq < 1e-10] = 0
        sv_sq[sigma1_sq < 1e-10] = sigma2_sq[sigma1_sq < 1e-10]
        sigma1_sq[sigma1_sq < 1e-10] = 0
        g[sigma2_sq < 1e-10] = 0
        sv_sq[sigma2_sq < 1e-10] = 0
        sv_sq[g < 0] = sigma2_sq[g < 0]
        g[g < 0] = 0
        sv_sq[sv_sq <= 1e-10] = 1e-10
        num += torch.sum(torch.log10(1 + g**2 * sigma1_sq / (sv_sq + sigma_nsq)))
        den += torch.sum(torch.log10(1 + sigma1_sq / sigma_nsq))
    return num / den

def VIF_function(A, B, F):
    return vifp_mscale(A, F) + vifp_mscale(B, F)

def corr2(a, b):
    a = a - torch.mean(a)
    b = b - torch.mean(b)
    return torch.sum(a * b) / torch.sqrt(torch.sum(a * a) * torch.sum(b * b))

def SCD_function(A, B, F):
    return corr2(F - B, A) + corr2(F - A, B)

def Qabf_function(pA, pB, pF):
    device = pA.device
    Tg = 0.9994; kg = -15; Dg = 0.5; Ta = 0.9879; ka = -22; Da = 0.8
    h1 = torch.tensor([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=torch.float32, device=device).view(1, 1, 3, 3)
    h3 = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3)
    def getArray(img):
        img = img.unsqueeze(0).unsqueeze(0).float()
        pad_img = F.pad(img, (1, 1, 1, 1), mode='constant', value=0)
        SAx = F.conv2d(pad_img, h3).squeeze()
        SAy = F.conv2d(pad_img, h1).squeeze()
        gA = torch.sqrt(SAx**2 + SAy**2)
        aA = torch.zeros_like(gA)
        zero_mask = (SAx == 0)
        aA[~zero_mask] = torch.atan(SAy[~zero_mask] / SAx[~zero_mask])
        aA[zero_mask] = math.pi / 2
        return gA, aA
    gA, aA = getArray(pA)
    gB, aB = getArray(pB)
    gF, aF = getArray(pF)
    def getQabf(aA, gA, aF, gF):
        mask = (gA > gF)
        eps = 1e-8
        GAF = torch.where(mask, gF / (gA + eps), torch.where(gA == gF, gF, gA / (gF + eps)))
        AAF = 1 - torch.abs(aA - aF) / (math.pi / 2)
        QgAF = Tg / (1 + torch.exp(kg * (GAF - Dg)))
        QaAF = Ta / (1 + torch.exp(ka * (AAF - Da)))
        return QgAF * QaAF
    QAF = getQabf(aA, gA, aF, gF)
    QBF = getQabf(aB, gB, aF, gF)
    deno = torch.sum(gA + gB)
    nume = torch.sum(QAF * gA + QBF * gB)
    return (nume / deno).item()

def gaussian2d(n1, n2, sigma, device):
    x = torch.arange(-15, 16, device=device, dtype=torch.double)
    y = torch.arange(-15, 16, device=device, dtype=torch.double)
    x, y = torch.meshgrid(x, y, indexing='ij')
    G = torch.exp(-(x**2 + y**2) / (2 * sigma**2)) / (2 * torch.pi * sigma**2)
    return G

def contrast(G1, G2, img):
    buff = F.conv2d(img.unsqueeze(0).unsqueeze(0), G1.unsqueeze(0).unsqueeze(0), padding=G1.shape[-1] // 2)
    buff1 = F.conv2d(img.unsqueeze(0).unsqueeze(0), G2.unsqueeze(0).unsqueeze(0), padding=G2.shape[-1] // 2)
    return buff / (buff1 + 1e-10) - 1

def Qcb_function(ir_img_tensor, vi_img_tensor, f_img_tensor):
    device = ir_img_tensor.device
    ir_img_tensor = ir_img_tensor.double()
    vi_img_tensor = vi_img_tensor.double()
    f_img_tensor = f_img_tensor.double()
    ir_img_tensor = (ir_img_tensor - ir_img_tensor.min()) / (ir_img_tensor.max() - ir_img_tensor.min())
    vi_img_tensor = (vi_img_tensor - vi_img_tensor.min()) / (vi_img_tensor.max() - vi_img_tensor.min())
    f_img_tensor = (f_img_tensor - f_img_tensor.min()) / (f_img_tensor.max() - f_img_tensor.min())
    f0 = 15.3870; f1 = 1.3456; a = 0.7622; k = 1; h = 1; p = 3; q = 2; Z = 0.0001
    hang, lie = ir_img_tensor.shape[-2:]
    u, v = torch.meshgrid(torch.fft.fftfreq(hang, device=device), torch.fft.fftfreq(lie, device=device), indexing='ij')
    u = u * (hang / 30)
    v = v * (lie / 30)
    r = torch.sqrt(u**2 + v**2)
    Sd = (torch.exp(-(r / f0)**2) - a * torch.exp(-(r / f1)**2))
    fim1 = torch.fft.ifft2(torch.fft.fft2(ir_img_tensor) * Sd).real
    fim2 = torch.fft.ifft2(torch.fft.fft2(vi_img_tensor) * Sd).real
    ffim = torch.fft.ifft2(torch.fft.fft2(f_img_tensor) * Sd).real
    G1 = gaussian2d(hang, lie, 2, device)
    G2 = gaussian2d(hang, lie, 4, device)
    C1 = contrast(G1, G2, fim1)
    C2 = contrast(G1, G2, fim2)
    Cf = contrast(G1, G2, ffim)
    C1P = (k * (torch.abs(C1)**p)) / (h * (torch.abs(C1)**q) + Z)
    C2P = (k * (torch.abs(C2)**p)) / (h * (torch.abs(C2)**q) + Z)
    CfP = (k * (torch.abs(Cf)**p)) / (h * (torch.abs(Cf)**q) + Z)
    mask1 = (C1P < CfP).double()
    Q1F = (C1P / CfP) * mask1 + (CfP / C1P) * (1 - mask1)
    mask2 = (C2P < CfP).double()
    Q2F = (C2P / CfP) * mask2 + (CfP / C2P) * (1 - mask2)
    ramda1 = (C1P**2) / (C1P**2 + C2P**2 + 1e-10)
    ramda2 = (C2P**2) / (C1P**2 + C2P**2 + 1e-10)
    Q = ramda1 * Q1F + ramda2 * Q2F
    return Q.mean().item()

def ssim_torch(X, Y, data_range=255.0, win_size=11, win_sigma=1.5):
    X = X.unsqueeze(0).unsqueeze(0)
    Y = Y.unsqueeze(0).unsqueeze(0)
    coords = torch.arange(win_size, dtype=torch.float32, device=X.device) - win_size // 2
    g = torch.exp(-(coords ** 2) / (2 * win_sigma ** 2))
    g /= g.sum()
    win1 = g.unsqueeze(0).unsqueeze(0).unsqueeze(-1)
    win2 = g.unsqueeze(0).unsqueeze(0).unsqueeze(0)
    def gaussian_filter(x):
        return F.conv2d(F.conv2d(x, win1, padding=0), win2, padding=0)
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2
    mu1 = gaussian_filter(X)
    mu2 = gaussian_filter(Y)
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2
    sigma1_sq = gaussian_filter(X * X) - mu1_sq
    sigma2_sq = gaussian_filter(Y * Y) - mu2_sq
    sigma12 = gaussian_filter(X * Y) - mu1_mu2
    cs_map = (2 * sigma12 + C2) / (sigma1_sq + sigma2_sq + C2)
    ssim_map = ((2 * mu1_mu2 + C1) / (mu1_sq + mu2_sq + C1)) * cs_map
    return ssim_map.mean().item(), cs_map.mean().item()

def ms_ssim_torch(X, Y, data_range=255.0):
    weights = torch.tensor([0.0448, 0.2856, 0.3001, 0.2363, 0.1333], device=X.device)
    levels = weights.shape[0]
    mcs = []
    X = X.unsqueeze(0).unsqueeze(0)
    Y = Y.unsqueeze(0).unsqueeze(0)
    win_size = 11
    coords = torch.arange(win_size, dtype=torch.float32, device=X.device) - win_size // 2
    g = torch.exp(-(coords ** 2) / (2 * 1.5 ** 2))
    g /= g.sum()
    win1 = g.unsqueeze(0).unsqueeze(0).unsqueeze(-1)
    win2 = g.unsqueeze(0).unsqueeze(0).unsqueeze(0)
    def gaussian_filter(x):
        return F.conv2d(F.conv2d(x, win1, padding=0), win2, padding=0)
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2
    ssim_val = 0
    for i in range(levels):
        mu1 = gaussian_filter(X)
        mu2 = gaussian_filter(Y)
        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2
        sigma1_sq = gaussian_filter(X * X) - mu1_sq
        sigma2_sq = gaussian_filter(Y * Y) - mu2_sq
        sigma12 = gaussian_filter(X * Y) - mu1_mu2
        cs_map = (2 * sigma12 + C2) / (sigma1_sq + sigma2_sq + C2)
        if i == levels - 1:
            ssim_map = ((2 * mu1_mu2 + C1) / (mu1_sq + mu2_sq + C1)) * cs_map
            ssim_val = F.relu(ssim_map).mean()
        mcs.append(F.relu(cs_map).mean())
        if i < levels - 1:
            padding = [s % 2 for s in X.shape[2:]]
            X = F.avg_pool2d(X, kernel_size=2, padding=padding)
            Y = F.avg_pool2d(Y, kernel_size=2, padding=padding)
    mcs = torch.stack(mcs[:-1] + [ssim_val])
    ms_ssim_val = torch.prod(mcs ** weights)
    return ms_ssim_val.item()

def SSIM_function(A, B, F):
    ssim_A, _ = ssim_torch(A, F)
    ssim_B, _ = ssim_torch(B, F)
    return (ssim_A + ssim_B) / 2

def MS_SSIM_function(A, B, F):
    ssim_A = ms_ssim_torch(A, F)
    ssim_B = ms_ssim_torch(B, F)
    return (ssim_A + ssim_B) / 2

def sobel_fn_torch(x):
    vtemp = torch.tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=torch.float32, device=x.device).view(1, 1, 3, 3) / 8.0
    htemp = torch.tensor([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=torch.float32, device=x.device).view(1, 1, 3, 3) / 8.0
    x_ext = F.pad(x, (1, 1, 1, 1), mode='replicate')
    gv = F.conv2d(x_ext, vtemp).squeeze()
    gh = F.conv2d(x_ext, htemp).squeeze()
    return gv, gh

def Nabf_function(I1, I2, f):
    Td = 2; wt_min = 0.001; Lg = 1.5; Nrg = 0.9999; kg = 19; sigmag = 0.5; Nra = 0.9995; ka = 22; sigmaa = 0.5
    x1 = I1.unsqueeze(0).unsqueeze(0).float()
    x2 = I2.unsqueeze(0).unsqueeze(0).float()
    xrcw = f.unsqueeze(0).unsqueeze(0).float()
    gvA, ghA = sobel_fn_torch(x1)
    gA = torch.sqrt(ghA**2 + gvA**2)
    gvB, ghB = sobel_fn_torch(x2)
    gB = torch.sqrt(ghB**2 + gvB**2)
    gvF, ghF = sobel_fn_torch(xrcw)
    gF = torch.sqrt(ghF**2 + gvF**2)
    eps = 1e-8
    maskAF1 = (gA == 0) | (gF == 0)
    gAF = torch.zeros_like(gA)
    gAF[~maskAF1] = torch.where((gA > gF)[~maskAF1], gF[~maskAF1] / (gA[~maskAF1] + eps), gA[~maskAF1] / (gF[~maskAF1] + eps))
    maskBF1 = (gB == 0) | (gF == 0)
    gBF = torch.zeros_like(gB)
    gBF[~maskBF1] = torch.where((gB > gF)[~maskBF1], gF[~maskBF1] / (gB[~maskBF1] + eps), gB[~maskBF1] / (gF[~maskBF1] + eps))
    aA = torch.where((gvA == 0) & (ghA == 0), torch.tensor(0.0, device=I1.device), torch.atan(gvA / (ghA + eps)))
    aB = torch.where((gvB == 0) & (ghB == 0), torch.tensor(0.0, device=I1.device), torch.atan(gvB / (ghB + eps)))
    aF = torch.where((gvF == 0) & (ghF == 0), torch.tensor(0.0, device=I1.device), torch.atan(gvF / (ghF + eps)))
    aAF = torch.abs(torch.abs(aA - aF) - math.pi / 2) * 2 / math.pi
    aBF = torch.abs(torch.abs(aB - aF) - math.pi / 2) * 2 / math.pi
    QgAF = Nrg / (1 + torch.exp(-kg * (gAF - sigmag)))
    QaAF = Nra / (1 + torch.exp(-ka * (aAF - sigmaa)))
    QAF = torch.sqrt(QgAF * QaAF)
    QgBF = Nrg / (1 + torch.exp(-kg * (gBF - sigmag)))
    QaBF = Nra / (1 + torch.exp(-ka * (aBF - sigmaa)))
    QBF = torch.sqrt(QgBF * QaBF)
    wtA = torch.where(gA >= Td, gA ** Lg, torch.full_like(gA, wt_min))
    wtB = torch.where(gB >= Td, gB ** Lg, torch.full_like(gB, wt_min))
    wt_sum = torch.sum(wtA + wtB)
    na = torch.where((gF > gA) & (gF > gB), torch.tensor(1.0, device=I1.device), torch.tensor(0.0, device=I1.device))
    NABF = torch.sum(na * ((1 - QAF) * wtA + (1 - QBF) * wtB)) / wt_sum
    return NABF.item()

def CC_function(A, B, F):
    rAF = torch.sum((A - torch.mean(A)) * (F - torch.mean(F))) / torch.sqrt(torch.sum((A - torch.mean(A)) ** 2) * torch.sum((F - torch.mean(F)) ** 2))
    rBF = torch.sum((B - torch.mean(B)) * (F - torch.mean(F))) / torch.sqrt(torch.sum((B - torch.mean(B)) ** 2) * torch.sum((F - torch.mean(F)) ** 2))
    CC = torch.mean(torch.tensor([rAF, rBF], device=A.device))
    return CC.item()

def PSNR_function(A, B, F):
    A = A.float() / 255.0
    B = B.float() / 255.0
    F = F.float() / 255.0
    MSE_AF = torch.mean((F - A) ** 2)
    MSE_BF = torch.mean((F - B) ** 2)
    MSE = 0.5 * MSE_AF + 0.5 * MSE_BF
    PSNR = 20 * torch.log10(1 / torch.sqrt(MSE))
    return PSNR.item()

def MSE_function(A, B, F):
    A = A.float() / 255.0
    B = B.float() / 255.0
    F = F.float() / 255.0
    MSE_AF = torch.mean((F - A) ** 2)
    MSE_BF = torch.mean((F - B) ** 2)
    MSE = 0.5 * MSE_AF + 0.5 * MSE_BF
    return MSE.item()

def safe_squeeze_tensor(arr):
    if not isinstance(arr, torch.Tensor):
        arr = torch.tensor(arr)
    while arr.ndim > 2 and arr.shape[0] == 1:
        arr = arr.squeeze(0)
    if arr.ndim > 2 and arr.shape[-1] == 1:
        arr = arr.squeeze(-1)
    return arr

def tensor_convert(img):
    img = safe_squeeze_tensor(img)
    return img.float().to(device_global)

def tensor_convert_int(img):
    img = safe_squeeze_tensor(img)
    return img.int().to(device_global)

def fmi_patch_calculate(aSub, fSub, w_size):
    l = aSub.shape[1]
    
    aMax = aSub.max(dim=1, keepdim=True)[0]
    aMin = aSub.min(dim=1, keepdim=True)[0]
    mask_a = (aMax == aMin).squeeze(1)
    aSub = (aSub - aMin) / (aMax - aMin + 1e-8)
    aSub[mask_a] = 1.0

    fMax = fSub.max(dim=1, keepdim=True)[0]
    fMin = fSub.min(dim=1, keepdim=True)[0]
    mask_f = (fMax == fMin).squeeze(1)
    fSub = (fSub - fMin) / (fMax - fMin + 1e-8)
    fSub[mask_f] = 1.0

    aPdf = aSub / (aSub.sum(dim=1, keepdim=True) + 1e-8)
    fPdf = fSub / (fSub.sum(dim=1, keepdim=True) + 1e-8)

    aCdf = torch.cumsum(aPdf, dim=1)
    fCdf = torch.cumsum(fPdf, dim=1)

    aTemp = aPdf - aPdf.mean(dim=1, keepdim=True)
    fTemp = fPdf - fPdf.mean(dim=1, keepdim=True)
    num = torch.sum(aTemp * fTemp, dim=1)
    den = torch.sqrt(torch.sum(aTemp**2, dim=1) * torch.sum(fTemp**2, dim=1))
    c = torch.where(den == 0, torch.zeros_like(num), num / den)

    indices = torch.arange(1, l + 1, device=aSub.device, dtype=aSub.dtype).unsqueeze(0)
    e_aPdf = torch.sum(indices * aPdf, dim=1)
    e2_aPdf = torch.sum((indices**2) * aPdf, dim=1)
    e_fPdf = torch.sum(indices * fPdf, dim=1)
    e2_fPdf = torch.sum((indices**2) * fPdf, dim=1)

    aSd = torch.sqrt(torch.clamp(e2_aPdf - e_aPdf**2, min=0))
    fSd = torch.sqrt(torch.clamp(e2_fPdf - e_fPdf**2, min=0))

    jointEntropy = torch.zeros_like(c)

    mask_pos = c >= 0
    mask_neg = c < 0

    if mask_pos.any():
        c_pos = c[mask_pos]
        aSd_pos = aSd[mask_pos]
        fSd_pos = fSd[mask_pos]
        aCdf_pos = aCdf[mask_pos]
        fCdf_pos = fCdf[mask_pos]
        aPdf_pos = aPdf[mask_pos]
        fPdf_pos = fPdf[mask_pos]

        fCdf_mat = fCdf_pos.unsqueeze(2).expand(-1, l, l)
        aCdf_mat = aCdf_pos.unsqueeze(1).expand(-1, l, l)
        covUp = 0.5 * (fCdf_mat + aCdf_mat - torch.abs(fCdf_mat - aCdf_mat)) - fCdf_mat * aCdf_mat
        covUp = torch.sum(covUp.view(-1, l*l), dim=1)

        corrUp = torch.where(fSd_pos * aSd_pos == 0, torch.zeros_like(covUp), covUp / (fSd_pos * aSd_pos))
        phi = torch.where(corrUp == 0, torch.zeros_like(c_pos), c_pos / corrUp)

        fCdf_curr = fCdf_pos[:, 1:].unsqueeze(2)
        fCdf_prev = fCdf_pos[:, :-1].unsqueeze(2)
        aCdf_curr = aCdf_pos[:, 1:].unsqueeze(1)
        aCdf_prev = aCdf_pos[:, :-1].unsqueeze(1)

        jpdfUp_2d = 0.5 * (fCdf_curr + aCdf_curr - torch.abs(fCdf_curr - aCdf_curr)) -                     0.5 * (fCdf_prev + aCdf_curr - torch.abs(fCdf_prev - aCdf_curr)) -                     0.5 * (fCdf_curr + aCdf_prev - torch.abs(fCdf_curr - aCdf_prev)) +                     0.5 * (fCdf_prev + aCdf_prev - torch.abs(fCdf_prev - aCdf_prev))

        fPdf_grid = fPdf_pos[:, 1:].unsqueeze(2)
        aPdf_grid = aPdf_pos[:, 1:].unsqueeze(1)
        jpdf_2d = phi.unsqueeze(1).unsqueeze(2) * jpdfUp_2d + (1 - phi).unsqueeze(1).unsqueeze(2) * (fPdf_grid * aPdf_grid)

        jpdf_2d = jpdf_2d.flatten(1)
        jpdf_2d[jpdf_2d <= 0] = 1.0  # mask log
        jpdf_sum = torch.sum(-jpdf_2d * torch.log2(jpdf_2d), dim=1)
        
        jpdfUp_orig = 0.5 * (fCdf_pos[:, 0] + aCdf_pos[:, 0] - torch.abs(fCdf_pos[:, 0] - aCdf_pos[:, 0]))
        jpdf_orig = phi * jpdfUp_orig + (1 - phi) * fPdf_pos[:, 0] * aPdf_pos[:, 0]
        mask_orig = jpdf_orig > 0
        jpdf_sum[mask_orig] += -jpdf_orig[mask_orig] * torch.log2(jpdf_orig[mask_orig])
        
        for i in range(1, l):
            jpdfUp_1d_1 = 0.5 * (fCdf_pos[:, i] + aCdf_pos[:, 0] - torch.abs(fCdf_pos[:, i] - aCdf_pos[:, 0])) -                           0.5 * (fCdf_pos[:, i-1] + aCdf_pos[:, 0] - torch.abs(fCdf_pos[:, i-1] - aCdf_pos[:, 0]))
            jpdf_1 = phi * jpdfUp_1d_1 + (1 - phi) * fPdf_pos[:, i] * aPdf_pos[:, 0]
            mask_1 = jpdf_1 > 0
            jpdf_sum[mask_1] += -jpdf_1[mask_1] * torch.log2(jpdf_1[mask_1])
            
            jpdfUp_1d_2 = 0.5 * (fCdf_pos[:, 0] + aCdf_pos[:, i] - torch.abs(fCdf_pos[:, 0] - aCdf_pos[:, i])) -                           0.5 * (fCdf_pos[:, 0] + aCdf_pos[:, i-1] - torch.abs(fCdf_pos[:, 0] - aCdf_pos[:, i-1]))
            jpdf_2 = phi * jpdfUp_1d_2 + (1 - phi) * fPdf_pos[:, 0] * aPdf_pos[:, i]
            mask_2 = jpdf_2 > 0
            jpdf_sum[mask_2] += -jpdf_2[mask_2] * torch.log2(jpdf_2[mask_2])

        jointEntropy[mask_pos] = jpdf_sum

    if mask_neg.any():
        c_neg = c[mask_neg]
        aSd_neg = aSd[mask_neg]
        fSd_neg = fSd[mask_neg]
        aCdf_neg = aCdf[mask_neg]
        fCdf_neg = fCdf[mask_neg]
        aPdf_neg = aPdf[mask_neg]
        fPdf_neg = fPdf[mask_neg]

        fCdf_mat = fCdf_neg.unsqueeze(2).expand(-1, l, l)
        aCdf_mat = aCdf_neg.unsqueeze(1).expand(-1, l, l)
        covLo = 0.5 * (fCdf_mat + aCdf_mat - 1 + torch.abs(fCdf_mat + aCdf_mat - 1)) - fCdf_mat * aCdf_mat
        covLo = torch.sum(covLo.view(-1, l*l), dim=1)

        corrLo = torch.where(fSd_neg * aSd_neg == 0, torch.zeros_like(covLo), covLo / (fSd_neg * aSd_neg))
        theta = torch.where(corrLo == 0, torch.zeros_like(c_neg), c_neg / corrLo)

        fCdf_curr = fCdf_neg[:, 1:].unsqueeze(2)
        fCdf_prev = fCdf_neg[:, :-1].unsqueeze(2)
        aCdf_curr = aCdf_neg[:, 1:].unsqueeze(1)
        aCdf_prev = aCdf_neg[:, :-1].unsqueeze(1)

        jpdfLo_2d = 0.5 * (fCdf_curr + aCdf_curr - 1 + torch.abs(fCdf_curr + aCdf_curr - 1)) -                     0.5 * (fCdf_prev + aCdf_curr - 1 + torch.abs(fCdf_prev + aCdf_curr - 1)) -                     0.5 * (fCdf_curr + aCdf_prev - 1 + torch.abs(fCdf_curr + aCdf_prev - 1)) +                     0.5 * (fCdf_prev + aCdf_prev - 1 + torch.abs(fCdf_prev + aCdf_prev - 1))

        fPdf_grid = fPdf_neg[:, 1:].unsqueeze(2)
        aPdf_grid = aPdf_neg[:, 1:].unsqueeze(1)
        jpdf_2d = theta.unsqueeze(1).unsqueeze(2) * jpdfLo_2d + (1 - theta).unsqueeze(1).unsqueeze(2) * (fPdf_grid * aPdf_grid)

        jpdf_2d = jpdf_2d.flatten(1)
        jpdf_2d[jpdf_2d <= 0] = 1.0  # mask log
        jpdf_sum = torch.sum(-jpdf_2d * torch.log2(jpdf_2d), dim=1)
        
        jpdfLo_orig = 0.5 * (fCdf_neg[:, 0] + aCdf_neg[:, 0] - 1 + torch.abs(fCdf_neg[:, 0] + aCdf_neg[:, 0] - 1))
        jpdf_orig = theta * jpdfLo_orig + (1 - theta) * fPdf_neg[:, 0] * aPdf_neg[:, 0]
        mask_orig = jpdf_orig > 0
        jpdf_sum[mask_orig] += -jpdf_orig[mask_orig] * torch.log2(jpdf_orig[mask_orig])
        
        for i in range(1, l):
            jpdfLo_1d_1 = 0.5 * (fCdf_neg[:, i] + aCdf_neg[:, 0] - 1 + torch.abs(fCdf_neg[:, i] + aCdf_neg[:, 0] - 1)) -                           0.5 * (fCdf_neg[:, i-1] + aCdf_neg[:, 0] - 1 + torch.abs(fCdf_neg[:, i-1] + aCdf_neg[:, 0] - 1))
            jpdf_1 = theta * jpdfLo_1d_1 + (1 - theta) * fPdf_neg[:, i] * aPdf_neg[:, 0]
            mask_1 = jpdf_1 > 0
            jpdf_sum[mask_1] += -jpdf_1[mask_1] * torch.log2(jpdf_1[mask_1])
            
            jpdfLo_1d_2 = 0.5 * (fCdf_neg[:, 0] + aCdf_neg[:, i] - 1 + torch.abs(fCdf_neg[:, 0] + aCdf_neg[:, i] - 1)) -                           0.5 * (fCdf_neg[:, 0] + aCdf_neg[:, i-1] - 1 + torch.abs(fCdf_neg[:, 0] + aCdf_neg[:, i-1] - 1))
            jpdf_2 = theta * jpdfLo_1d_2 + (1 - theta) * fPdf_neg[:, 0] * aPdf_neg[:, i]
            mask_2 = jpdf_2 > 0
            jpdf_sum[mask_2] += -jpdf_2[mask_2] * torch.log2(jpdf_2[mask_2])

        jointEntropy[mask_neg] = jpdf_sum

    aPdf_masked = aPdf.clone()
    aPdf_masked[aPdf_masked <= 0] = 1.0
    aEntropy = torch.sum(-aPdf_masked * torch.log2(aPdf_masked), dim=1)

    fPdf_masked = fPdf.clone()
    fPdf_masked[fPdf_masked <= 0] = 1.0
    fEntropy = torch.sum(-fPdf_masked * torch.log2(fPdf_masked), dim=1)

    mi = aEntropy + fEntropy - jointEntropy
    
    nmi = torch.where(mi == 0, torch.zeros_like(mi), 2.0 * mi / (aEntropy + fEntropy + 1e-8))
    
    mask_equal = torch.all(aSub == fSub, dim=1)
    nmi[mask_equal] = 1.0

    return nmi

def FMI_function(A, B, F):
    w = 3
    hw = w // 2
    device = A.device

    h = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]], device=device).view(1, 1, 3, 3)
    v = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=device).view(1, 1, 3, 3)
    
    def get_edge_feature(img):
        img_pad = torch.nn.functional.pad(img.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode='replicate')
        gh = torch.nn.functional.conv2d(img_pad, h).squeeze(0).squeeze(0)
        gv = torch.nn.functional.conv2d(img_pad, v).squeeze(0).squeeze(0)
        return torch.sqrt(gh**2 + gv**2)

    aFeature = get_edge_feature(A)
    bFeature = get_edge_feature(B)
    fFeature = get_edge_feature(F)

    a_patches = aFeature.unfold(0, w, 1).unfold(1, w, 1).reshape(-1, w*w)
    b_patches = bFeature.unfold(0, w, 1).unfold(1, w, 1).reshape(-1, w*w)
    f_patches = fFeature.unfold(0, w, 1).unfold(1, w, 1).reshape(-1, w*w)

    batch_size = 4096
    total_patches = a_patches.shape[0]
    nmi_af = []
    nmi_bf = []
    
    for i in range(0, total_patches, batch_size):
        a_batch = a_patches[i:i+batch_size]
        b_batch = b_patches[i:i+batch_size]
        f_batch = f_patches[i:i+batch_size]
        
        nmi_af.append(fmi_patch_calculate(a_batch, f_batch, w))
        nmi_bf.append(fmi_patch_calculate(b_batch, f_batch, w))

    nmi_af = torch.cat(nmi_af)
    nmi_bf = torch.cat(nmi_bf)
    
    fmi_map = (nmi_af + nmi_bf) / 2.0
    return fmi_map.mean().item()

def EN(img): return EN_function(tensor_convert(img)).item()
def SD(img): return SD_function(tensor_convert(img)).item()
def SF(img): return SF_function(tensor_convert(img)).item()
def AG(img): return AG_function(tensor_convert(img)).item()
def SCD(ir, vis, fused): return SCD_function(tensor_convert(ir), tensor_convert(vis), tensor_convert(fused)).item()
def MI(ir, vis, fused): return MI_function(tensor_convert_int(ir), tensor_convert_int(vis), tensor_convert_int(fused), gray_level=256)
def VIF(ir, vis, fused): return VIF_function(tensor_convert(ir), tensor_convert(vis), tensor_convert(fused)).item()
def Qabf(ir, vis, fused): return Qabf_function(tensor_convert(ir), tensor_convert(vis), tensor_convert(fused))
def QCB(ir, vis, fused): return Qcb_function(tensor_convert(ir), tensor_convert(vis), tensor_convert(fused))
def PSNR(ir, fused): return PSNR_function(tensor_convert(ir), tensor_convert(ir), tensor_convert(fused))
def SSIM(ir, fused): return SSIM_function(tensor_convert(ir), tensor_convert(ir), tensor_convert(fused))
def MS_SSIM(ir, fused): return MS_SSIM_function(tensor_convert(ir), tensor_convert(ir), tensor_convert(fused))
def CC(ir, fused): return CC_function(tensor_convert(ir), tensor_convert(ir), tensor_convert(fused))
def NABF(img_vis, img_ir, img_fused): return Nabf_function(tensor_convert(img_ir), tensor_convert(img_vis), tensor_convert(img_fused))
def MSE(ir, fused): return MSE_function(tensor_convert(ir), tensor_convert(ir), tensor_convert(fused))
def CE(img1, img2, fused): return CE_function(tensor_convert(img1), tensor_convert(img2), tensor_convert(fused)).item()
def FMI(ir, vis, fused): return FMI_function(tensor_convert(ir), tensor_convert(vis), tensor_convert(fused))
