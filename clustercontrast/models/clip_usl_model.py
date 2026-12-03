import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from timm.models.layers import trunc_normal_
except ImportError:
    from torch.nn.init import trunc_normal_

from .clip import clip


def weights_init_kaiming(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_out')
        nn.init.constant_(m.bias, 0.0)
    elif classname.find('Conv') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_in')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)
    elif classname.find('BatchNorm') != -1:
        if m.affine:
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.0)


class Normalize(nn.Module):
    def __init__(self, power=2):
        super(Normalize, self).__init__()
        self.power = power

    def forward(self, x):
        norm = x.pow(self.power).sum(1, keepdim=True).pow(1.0 / self.power)
        return x.div(norm)


def load_clip_to_cpu(backbone_name, h_resolution, w_resolution, vision_stride_size):
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)

    try:
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None
    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")

    # Note: h_resolution and w_resolution represent the patch grid size (e.g., 16x8).
    model = clip.build_model(
        state_dict or model.state_dict(), h_resolution, w_resolution, vision_stride_size
    )
    return model


class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.token_embedding = clip_model.token_embedding
        self.positional_embedding = clip_model.positional_embedding
        self.transformer = clip_model.transformer
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, text):
        x = self.token_embedding(text).type(self.dtype)
        x = x + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)
        x = self.transformer(x)
        x = x.permute(1, 0, 2)
        x = self.ln_final(x).type(self.dtype)

        # Extract features from the EOT token
        x = x[torch.arange(x.shape[0]), text.argmax(dim=-1)] @ self.text_projection
        return x

    def forward_from_emb(self, emb, eot_indices):
        x = emb + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)
        x = self.transformer(x)
        x = x.permute(1, 0, 2)
        x = self.ln_final(x).type(self.dtype)
        x = x[torch.arange(x.shape[0]), eot_indices] @ self.text_projection
        return x


class CLIP_USL_Model(nn.Module):
    def __init__(
        self,
        num_classes=0,
        model_name='ViT-B-16',
        h_resolution=256,
        w_resolution=128,
        stride_size=(16, 16),
        common_prompt_num=1,
        modal_prompt_num=5,
        cam_prompt_num=5,
        camera_num=0,
        use_common=False,
        use_modal=True,
        use_cam=False,
    ):
        super(CLIP_USL_Model, self).__init__()

        self.model_name = model_name
        self.h_resolution = h_resolution
        self.w_resolution = w_resolution
        self.vision_stride_size = stride_size[0]

        self.common_prompt_num = common_prompt_num
        self.modal_prompt_num = modal_prompt_num
        self.cam_prompt_num = cam_prompt_num
        self.camera_num = camera_num
        self.use_common = use_common
        self.use_modal = use_modal
        self.use_cam = use_cam

        # Compute patch grid size
        patch_size = 16
        self.grid_h = (self.h_resolution - patch_size) // self.vision_stride_size + 1
        self.grid_w = (self.w_resolution - patch_size) // self.vision_stride_size + 1

        # Load CLIP backbone
        clip_model = load_clip_to_cpu(
            self.model_name, self.grid_h, self.grid_w, self.vision_stride_size
        )
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)

        # Freeze text encoder
        for p in self.text_encoder.parameters():
            p.requires_grad = False

        # Learnable text anchors initialized from semantic templates
        txt_shared = "A photo of a person"
        txt_rgb = "Visible modality style"
        txt_ir = "Infrared modality style"
        with torch.no_grad():
            emb_shared = self.text_encoder(clip.tokenize(txt_shared))
            emb_rgb = self.text_encoder(clip.tokenize(txt_rgb))
            emb_ir = self.text_encoder(clip.tokenize(txt_ir))

        self.anchor_shared = nn.Parameter(emb_shared.float())
        self.anchor_rgb = nn.Parameter(emb_rgb.float())
        self.anchor_ir = nn.Parameter(emb_ir.float())

        if self.model_name == 'ViT-B-16':
            self.in_planes = 768
        elif self.model_name == 'RN50':
            self.in_planes = 2048
        self.num_features = self.in_planes

        # Precompute fixed semantic attribute embeddings
        self.attr_list = [
            "backpack", "bag", "handbag",
            "short hair", "long hair",
            "male", "female",
            "hat", "dress", "pants",
            "black clothes", "white clothes",
            "red clothes", "gray clothes",
        ]
        self.attr_prompts = [f"A photo of a person with {attr}" for attr in self.attr_list]
        with torch.no_grad():
            attr_tokens = clip.tokenize(self.attr_prompts)
            attr_emb = self.text_encoder(attr_tokens)
        self.register_buffer("attr_embeddings", attr_emb.float())

        # Decoupled visual prompts: common, modality-specific, and camera-specific
        if self.use_common and self.common_prompt_num > 0:
            self.prompt_common = nn.Parameter(
                torch.zeros(1, self.common_prompt_num, self.in_planes)
            )
            trunc_normal_(self.prompt_common, std=0.02)

        if self.use_modal and self.modal_prompt_num > 0:
            self.prompt_rgb = nn.Parameter(
                torch.zeros(1, self.modal_prompt_num, self.in_planes)
            )
            self.prompt_ir = nn.Parameter(
                torch.zeros(1, self.modal_prompt_num, self.in_planes)
            )
            trunc_normal_(self.prompt_rgb, std=0.001)
            trunc_normal_(self.prompt_ir, std=0.001)

        if self.use_cam and self.camera_num > 0 and self.cam_prompt_num > 0:
            self.prompt_cam = nn.Parameter(
                torch.zeros(self.camera_num, self.cam_prompt_num, self.in_planes)
            )
            trunc_normal_(self.prompt_cam, std=0.02)

        # BNNeck layers
        self.bottleneck = nn.BatchNorm1d(self.in_planes)
        self.bottleneck.bias.requires_grad_(False)
        self.bottleneck.apply(weights_init_kaiming)

        if self.use_common:
            self.bottleneck_common = nn.BatchNorm1d(self.in_planes)
            self.bottleneck_common.bias.requires_grad_(False)
            self.bottleneck_common.apply(weights_init_kaiming)

        self.l2norm = Normalize(2)

        # Visual-to-text (V2T) projection bridge (in_planes -> 512)
        self.vis_to_text = nn.Linear(self.in_planes, 512)
        trunc_normal_(self.vis_to_text.weight, std=0.02)

        ctx_text = "A photo of a person"
        self.register_buffer("ctx_tokens_buf", clip.tokenize(ctx_text))

    def generate_v2t_features(self, visual_centers):
        """Generate dynamic text features by injecting projected visual centers."""
        vis_tokens = self.vis_to_text(visual_centers)
        ctx_emb = self.text_encoder.token_embedding(self.ctx_tokens_buf).type(
            self.text_encoder.dtype
        )
        batch_ctx_emb = ctx_emb.expand(visual_centers.size(0), -1, -1).clone()

        # Insert projected visual token right after SOS
        batch_ctx_emb[:, 1, :] = vis_tokens.type(self.text_encoder.dtype)
        eot_indices = self.ctx_tokens_buf.argmax(dim=-1).expand(visual_centers.size(0))
        return self.text_encoder.forward_from_emb(batch_ctx_emb, eot_indices)

    def _encode_and_extract(self, images, mod_prompt_emb, cam_ids):
        batch_size = images.shape[0]
        active_prompts = []

        if self.use_common:
            active_prompts.append(self.prompt_common.expand(batch_size, -1, -1))

        if self.use_modal and mod_prompt_emb is not None:
            active_prompts.append(mod_prompt_emb.expand(batch_size, -1, -1))

        if self.use_cam and self.camera_num > 0 and cam_ids is not None:
            cam_ids = cam_ids.long()
            if cam_ids.max() >= self.camera_num and cam_ids.min() >= 1:
                cam_ids = cam_ids - 1
            cam_ids = torch.clamp(cam_ids, min=0, max=self.camera_num - 1)
            active_prompts.append(self.prompt_cam[cam_ids])

        final_prompt = torch.cat(active_prompts, dim=1) if active_prompts else None

        _, image_features, image_features_proj = self.image_encoder(
            images, cv_emb=None, prompt=final_prompt
        )

        # Primary Re-ID feature (768-d) and CLIP-projected feature (512-d)
        feat_cls_768 = image_features[:, 0]
        feat_cls_512 = image_features_proj[:, 0]

        feat_common = None
        if self.use_common:
            common_tokens = image_features[:, 1 : 1 + self.common_prompt_num]
            feat_common = common_tokens.mean(dim=1)

        return feat_cls_768, feat_cls_512, feat_common

    def forward(
        self,
        x1,
        x2=None,
        modal=0,
        label_1=None,
        label_2=None,
        cam1=None,
        cam2=None,
        center_1=None,
        center_2=None,
    ):
        v2t_feat_1, v2t_feat_2 = None, None
        if self.training:
            if center_1 is not None:
                v2t_feat_1 = self.generate_v2t_features(center_1)
            if center_2 is not None and center_2.size(0) > 0:
                v2t_feat_2 = self.generate_v2t_features(center_2)

            feat_rgb_512 = feat_ir_512 = None
            feat_common_bn = None

            if modal == 0:
                feat_rgb_768, feat_rgb_512, common_rgb = self._encode_and_extract(
                    x1, self.prompt_rgb if self.use_modal else None, cam1
                )
                feat_ir_768, feat_ir_512, common_ir = self._encode_and_extract(
                    x2, self.prompt_ir if self.use_modal else None, cam2
                )
                feat_768 = torch.cat((feat_rgb_768, feat_ir_768), dim=0)
                if self.use_common:
                    feat_common_bn = torch.cat((common_rgb, common_ir), dim=0)
            elif modal == 1:
                feat_rgb_768, feat_rgb_512, common_rgb = self._encode_and_extract(
                    x1, self.prompt_rgb if self.use_modal else None, cam1
                )
                feat_768 = feat_rgb_768
                feat_common_bn = common_rgb
            elif modal == 2:
                feat_ir_768, feat_ir_512, common_ir = self._encode_and_extract(
                    x1, self.prompt_ir if self.use_modal else None, cam1
                )
                feat_768 = feat_ir_768
                feat_common_bn = common_ir

            feat_bn_768 = self.bottleneck(feat_768)

            if self.use_common and feat_common_bn is not None:
                feat_common_bn = self.bottleneck_common(feat_common_bn)
                feat_common_norm = self.l2norm(feat_common_bn)
            else:
                feat_common_norm = None

            # Normalized text anchors [1, 512]
            a_shared = F.normalize(self.anchor_shared, dim=1)
            a_rgb = F.normalize(self.anchor_rgb, dim=1)
            a_ir = F.normalize(self.anchor_ir, dim=1)

            # Semantic attribute logits [B, N_attr]
            feat_rgb_512 = self.l2norm(feat_rgb_512)
            feat_ir_512 = self.l2norm(feat_ir_512)
            attr_emb_norm = F.normalize(self.attr_embeddings, dim=1)
            logits_attr_rgb = torch.matmul(feat_rgb_512, attr_emb_norm.t()) * 10.0
            logits_attr_ir = torch.matmul(feat_ir_512, attr_emb_norm.t()) * 10.0

            single_size = x1.size(0)
            return (
                feat_bn_768,
                feat_bn_768[:single_size],
                feat_bn_768[single_size:],
                label_1,
                label_2,
                feat_768[:single_size],
                feat_768[single_size:],
                feat_common_norm,
                feat_rgb_512,
                feat_ir_512,
                a_shared,
                a_rgb,
                a_ir,
                logits_attr_rgb,
                logits_attr_ir,
                v2t_feat_1,
                v2t_feat_2,
            )

        # Inference branch
        if modal == 1:
            f_768, f_512, _ = self._encode_and_extract(
                x1, self.prompt_rgb if self.use_modal else None, cam1
            )
        elif modal == 2:
            f_768, f_512, _ = self._encode_and_extract(
                x1, self.prompt_ir if self.use_modal else None, cam1
            )
        else:
            f_768, f_512, _ = self._encode_and_extract(x1, None, cam1)

        f_bn_768 = self.bottleneck(f_768)
        f_out_768 = self.l2norm(f_bn_768)

        f_512 = self.l2norm(f_512)
        attr_emb_norm = F.normalize(self.attr_embeddings, dim=1)
        logits_attr = torch.matmul(f_512, attr_emb_norm.t()) * 10.0

        return f_out_768, logits_attr