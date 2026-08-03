import datetime
import glob
import logging
import os
import random
import re
import sys

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import utils.metrics as metrics
from models.RoES_Fusion import RoES_Fusion
from models.losses.Fusion_loss import FusionLoss
from models.losses.RoUP_loss import RoUP_Loss
from utils.config_loader import load_config
from utils.dataset import PairedDataset

LOGGER = logging.getLogger(__name__)
METRIC_NAMES = [
    "EN",
    "SD",
    "SF",
    "AG",
    "VIF",
    "Qabf",
    "SCD",
    "MI",
    "FMI",
    "Qcb",
    "PSNR",
    "SSIM",
    "MS_SSIM",
    "CC",
    "NABF",
    "CE",
    "MSE",
]


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )



def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)



def sanitize_run_name(run_name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", run_name).strip("_")
    return cleaned



def build_run_directory(output_dir: str, run_name: str) -> str:
    sanitized_run_name = sanitize_run_name(run_name)
    if not sanitized_run_name:
        sanitized_run_name = f"run_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    save_dir = os.path.join(output_dir, sanitized_run_name)
    os.makedirs(save_dir, exist_ok=True)
    return save_dir



def find_latest_checkpoint(checkpoint_dir: str) -> str | None:
    patterns = ["**/latest.pth", "**/epoch_*.pth"]
    matches: list[str] = []
    for pattern in patterns:
        matches.extend(glob.glob(os.path.join(checkpoint_dir, pattern), recursive=True))
    matches = [path for path in matches if os.path.isfile(path)]
    if not matches:
        return None
    return max(matches, key=os.path.getmtime)



def resolve_checkpoint_path(reference: str, checkpoint_dir: str) -> str | None:
    if not reference:
        return None
    if reference.lower() == "latest":
        return find_latest_checkpoint(checkpoint_dir)
    if os.path.isabs(reference) or os.path.exists(reference):
        return reference
    candidate = os.path.join(checkpoint_dir, reference)
    if os.path.exists(candidate):
        return candidate
    return reference



def save_checkpoint(save_dir: str, state_dict: dict, epoch: int | None = None) -> None:
    os.makedirs(save_dir, exist_ok=True)
    latest_path = os.path.join(save_dir, "latest.pth")
    torch.save(state_dict, latest_path)
    if epoch is not None:
        epoch_path = os.path.join(save_dir, f"epoch_{epoch:03d}.pth")
        torch.save(state_dict, epoch_path)



def summarize_metrics(metric_dict: dict[str, float]) -> str:
    ordered_keys = ["Composite_Score", "MI", "SCD", "Qcb", "SSIM", "PSNR", "NABF"]
    parts = []
    for key in ordered_keys:
        if key in metric_dict:
            parts.append(f"{key}={metric_dict[key]:.4f}")
    return ", ".join(parts)



def run_evaluation(model, val_loader, device, common_config, fusion_loss_fn, fusion_loss_config):
    model.eval()

    validation_config = common_config["Validation"]
    original_polar_params = {}
    for module in model.modules():
        if module.__class__.__name__ == "PSA":
            original_polar_params["S"] = module.polar_transform.S
            original_polar_params["N_ang"] = module.polar_transform.N_ang
            module.polar_transform.S = validation_config["S"]
            module.polar_transform.N_ang = validation_config["N_ang"]
            break

    total_validation_loss = 0.0
    metrics_dict = {key: [] for key in METRIC_NAMES}

    with torch.inference_mode():
        for batch in tqdm(val_loader, desc="Validation", leave=False):
            ir = batch["ir"].to(device)
            vis_y = batch["vis_y"].to(device)
            vis_cb = batch["vis_cb"].to(device)
            vis_cr = batch["vis_cr"].to(device)

            ir = torch.nn.functional.interpolate(ir, size=(512, 512), mode="bilinear", align_corners=False)
            vis_y = torch.nn.functional.interpolate(vis_y, size=(512, 512), mode="bilinear", align_corners=False)
            vis_cb = torch.nn.functional.interpolate(vis_cb, size=(512, 512), mode="bilinear", align_corners=False)
            vis_cr = torch.nn.functional.interpolate(vis_cr, size=(512, 512), mode="bilinear", align_corners=False)

            with torch.amp.autocast(device_type=device.type, enabled=False):
                fused_y, _, _, _, _, _, _, _ = model(
                    ir.float(),
                    vis_y.float(),
                    vis_cb.float(),
                    vis_cr.float(),
                    return_details=False,
                )

                if fusion_loss_fn is not None and fusion_loss_config is not None:
                    fusion_terms = fusion_loss_fn(fused_y.float(), ir.float(), vis_y.float())
                    lambda_grad = float(fusion_loss_config["lambda_grad"])
                    lambda_ssim = float(fusion_loss_config["lambda_ssim"])
                    lambda_tv = float(fusion_loss_config["lambda_tv"])
                    lambda_vgg = float(fusion_loss_config["lambda_vgg"])
                    fusion_loss = (
                        fusion_terms["l_int"]
                        + lambda_grad * fusion_terms["l_grad"]
                        + lambda_ssim * fusion_terms["l_ssim"]
                        + lambda_tv * fusion_terms["l_tv"]
                        + lambda_vgg * fusion_terms["l_vgg"]
                    )
                    total_validation_loss += fusion_loss.item()

            fused_y = (fused_y - fused_y.min()) / (fused_y.max() - fused_y.min() + 1e-8)

            for index in range(ir.shape[0]):
                img_ir = ir[index:index + 1]
                img_vis = vis_y[index:index + 1]
                img_fused = fused_y[index:index + 1]

                img_ir_uint8 = torch.clamp(img_ir * 255.0, 0, 255).byte()
                img_vis_uint8 = torch.clamp(img_vis * 255.0, 0, 255).byte()
                img_fused_uint8 = torch.clamp(img_fused * 255.0, 0, 255).byte()

                img_ir_float = torch.clamp(img_ir * 255.0, 0, 255).float()
                img_vis_float = torch.clamp(img_vis * 255.0, 0, 255).float()
                img_fused_float = torch.clamp(img_fused * 255.0, 0, 255).float()

                metrics_dict["EN"].append(float(metrics.EN(img_fused_uint8)))
                metrics_dict["SD"].append(float(metrics.SD(img_fused_float)))
                metrics_dict["SF"].append(float(metrics.SF(img_fused_float)))
                metrics_dict["AG"].append(float(metrics.AG(img_fused_float)))
                metrics_dict["VIF"].append(float(metrics.VIF(img_ir_float, img_vis_float, img_fused_float)))
                metrics_dict["Qabf"].append(float(metrics.Qabf(img_ir_float, img_vis_float, img_fused_float)))
                metrics_dict["SCD"].append(float(metrics.SCD(img_ir_float, img_vis_float, img_fused_float)))
                metrics_dict["MI"].append(float(metrics.MI(img_ir_uint8, img_vis_uint8, img_fused_uint8)))
                metrics_dict["FMI"].append(float(metrics.FMI(img_ir_float, img_vis_float, img_fused_float)))
                metrics_dict["Qcb"].append(float(metrics.QCB(img_ir_float, img_vis_float, img_fused_float)))
                metrics_dict["PSNR"].append(
                    float((metrics.PSNR(img_ir_uint8, img_fused_uint8) + metrics.PSNR(img_vis_uint8, img_fused_uint8)) / 2.0)
                )
                metrics_dict["SSIM"].append(
                    float((metrics.SSIM(img_ir_float, img_fused_float) + metrics.SSIM(img_vis_float, img_fused_float)) / 2.0)
                )
                metrics_dict["MS_SSIM"].append(
                    float((metrics.MS_SSIM(img_ir_float, img_fused_float) + metrics.MS_SSIM(img_vis_float, img_fused_float)) / 2.0)
                )
                metrics_dict["CC"].append(
                    float((metrics.CC(img_ir_float, img_fused_float) + metrics.CC(img_vis_float, img_fused_float)) / 2.0)
                )
                metrics_dict["NABF"].append(float(metrics.NABF(img_vis_float, img_ir_float, img_fused_float)))
                metrics_dict["CE"].append(float(metrics.CE(img_ir_float, img_vis_float, img_fused_float)))
                metrics_dict["MSE"].append(
                    float((metrics.MSE(img_ir_float, img_fused_float) + metrics.MSE(img_vis_float, img_fused_float)) / 2.0)
                )

            if device.type == "cuda":
                torch.cuda.empty_cache()

    average_validation_loss = total_validation_loss / len(val_loader) if len(val_loader) > 0 else 0.0
    average_metrics = {key: float(np.mean(values)) for key, values in metrics_dict.items() if values}
    average_metrics["Composite_Score"] = (
        average_metrics["MI"] * 3.0
        + average_metrics["SCD"] * 6.0
        + average_metrics["SD"] * 0.3
        + average_metrics["Qabf"] * 20.0
        + average_metrics["VIF"] * 25.0
        + average_metrics["Qcb"] * 25.0
        + average_metrics["SSIM"] * 15.0
        + average_metrics["PSNR"] * 0.8
        - average_metrics["NABF"] * 100.0
    )

    if original_polar_params:
        for module in model.modules():
            if module.__class__.__name__ == "PSA":
                module.polar_transform.S = original_polar_params["S"]
                module.polar_transform.N_ang = original_polar_params["N_ang"]
                break

    return average_validation_loss, average_metrics



def train() -> None:
    common_config = load_config("config/Common.yaml")
    loss_config_root = load_config("config/Loss.yaml")

    loss_config = loss_config_root["Loss"]
    training_root = common_config["Training"]
    train_config = training_root["Main"]
    data_config = common_config["Data"]
    validation_config = common_config["Validation"]

    device = torch.device(training_root["Device"])
    set_random_seed(int(training_root["Seed"]))

    output_dir = train_config["Output_Dir"]
    resume_training = bool(train_config["Resume"])
    resume_reference = train_config["Resume_Checkpoint"]

    checkpoint_path = None
    if resume_training:
        checkpoint_path = resolve_checkpoint_path(resume_reference, output_dir)
        if checkpoint_path is None or not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint file not found: {resume_reference}")
        save_dir = os.path.dirname(checkpoint_path)
    else:
        save_dir = build_run_directory(output_dir, train_config.get("Run_Name", ""))

    LOGGER.info("Training directory: %s", save_dir)

    img_size = tuple(data_config["img_size"])
    train_transform = transforms.Compose([transforms.Resize(img_size), transforms.ToTensor()])
    val_transform = transforms.Compose([transforms.ToTensor()])

    train_dataset = PairedDataset(
        ir_root_dir=data_config["train_ir_path"],
        vis_root_dir=data_config["train_vis_path"],
        img_size=img_size,
        transform=train_transform,
    )
    val_dataset = PairedDataset(
        ir_root_dir=data_config["val_ir_path"],
        vis_root_dir=data_config["val_vis_path"],
        transform=val_transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_config["Batch_Size"],
        shuffle=True,
        num_workers=training_root["Workers"],
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=validation_config.get("Batch_Size", 1),
        shuffle=False,
        num_workers=training_root["Workers"],
    )

    model = RoES_Fusion().to(device)
    roup_loss_fn = RoUP_Loss().to(device)
    fusion_loss_fn = FusionLoss(device=device)

    fusion_loss_config = loss_config["FusionLoss"]
    roup_loss_config = loss_config["RoUP_Loss"]
    lambda_roup = float(train_config["Loss_Weights"]["lambda_RoUP"])

    parameters = [parameter for parameter in list(model.parameters()) + list(roup_loss_fn.parameters()) if parameter.requires_grad]
    optimizer = optim.AdamW(
        parameters,
        lr=train_config["Learning_Rate"],
        weight_decay=train_config["Weight_Decay"],
    )

    amp_enabled = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled)
    accumulation_steps = train_config["Gradient_Accumulation_Steps"]
    validation_interval = train_config["Validation_Interval"]
    enable_rotation_augmentation = bool(train_config["Enable_Rotation_Augmentation"])
    total_epochs = train_config["Epochs"]

    start_epoch = 0
    if checkpoint_path is not None:
        LOGGER.info("Resuming from checkpoint: %s", checkpoint_path)
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"], strict=False)
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = int(checkpoint.get("epoch", 0))

    for epoch in range(start_epoch, total_epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{total_epochs}")

        for batch_index, batch in enumerate(progress_bar):
            ir = batch["ir"].to(device)
            vis_y = batch["vis_y"].to(device)
            vis_cb = batch["vis_cb"].to(device)
            vis_cr = batch["vis_cr"].to(device)

            if enable_rotation_augmentation:
                angle = random.choice([0, 90, 180, 270])
                if angle:
                    rotation_count = angle // 90
                    ir = torch.rot90(ir, rotation_count, [2, 3])
                    vis_y = torch.rot90(vis_y, rotation_count, [2, 3])
                    vis_cb = torch.rot90(vis_cb, rotation_count, [2, 3])
                    vis_cr = torch.rot90(vis_cr, rotation_count, [2, 3])

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                fused_y, _, feat_ir, feat_vis, high_freq, low_freq, low_dir_ir, low_dir_vis = model(ir, vis_y, vis_cb, vis_cr)

                with torch.autocast(device_type=device.type, enabled=False):
                    roup_terms = roup_loss_fn(
                        feat_ir.float(),
                        feat_vis.float(),
                        high_freq.float(),
                        low_freq.float(),
                        model.roup,
                        low_dir_ir,
                        low_dir_vis,
                    )
                    lambda_str = float(roup_loss_config["lambda_str"])
                    lambda_low = float(roup_loss_config["lambda_low"])
                    lambda_high = float(roup_loss_config["lambda_high"])
                    rec_loss = roup_terms["rec_l1"] + lambda_str * roup_terms["rec_ssim"]
                    roup_loss = lambda_roup * (
                        rec_loss
                        + lambda_low * roup_terms["low_loss"]
                        + lambda_high * roup_terms["high_loss"]
                    )

                    fusion_terms = fusion_loss_fn(fused_y.float(), ir.float(), vis_y.float())
                    lambda_grad = float(fusion_loss_config["lambda_grad"])
                    lambda_ssim = float(fusion_loss_config["lambda_ssim"])
                    lambda_tv = float(fusion_loss_config["lambda_tv"])
                    lambda_vgg = float(fusion_loss_config["lambda_vgg"])
                    fusion_loss = (
                        fusion_terms["l_int"]
                        + lambda_grad * fusion_terms["l_grad"]
                        + lambda_ssim * fusion_terms["l_ssim"]
                        + lambda_tv * fusion_terms["l_tv"]
                        + lambda_vgg * fusion_terms["l_vgg"]
                    )

                total_loss = (fusion_loss + roup_loss) / accumulation_steps

            if torch.isnan(total_loss) or torch.isinf(total_loss):
                LOGGER.warning("Skipping batch %s because the loss is not finite.", batch_index)
                optimizer.zero_grad(set_to_none=True)
                continue

            scaler.scale(total_loss).backward()

            if (batch_index + 1) % accumulation_steps == 0 or (batch_index + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

                progress_bar.set_postfix(
                    loss=f"{total_loss.item() * accumulation_steps:.4f}",
                    roup=f"{roup_loss.item():.4f}",
                    fusion=f"{fusion_loss.item():.4f}",
                )

        state_dict = {
            "epoch": epoch + 1,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        }
        save_checkpoint(save_dir, state_dict)

        if (epoch + 1) % validation_interval == 0 or (epoch + 1) == total_epochs:
            average_validation_loss, average_metrics = run_evaluation(
                model,
                val_loader,
                device,
                common_config,
                fusion_loss_fn,
                fusion_loss_config,
            )
            save_checkpoint(save_dir, state_dict, epoch=epoch + 1)
            LOGGER.info(
                "Epoch %d validation loss: %.6f | %s",
                epoch + 1,
                average_validation_loss,
                summarize_metrics(average_metrics),
            )

    LOGGER.info("Training finished.")


if __name__ == "__main__":
    configure_logging()
    train()
