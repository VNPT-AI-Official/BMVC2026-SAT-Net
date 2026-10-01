import math
import torch
import transformers
from .build import register_model
from utils.prompt_engineering import (
    prompt_engineering_polyp,
    get_prompt_templates_polyp,
    prompt_engineering,
    get_prompt_templates,
    prompt_engineering_thyroid,
    get_prompt_templates_thyroid,
)
from peft import LoraConfig, get_peft_model, TaskType
from ..utils import configurable
from torch import nn
import traceback
import logging

logger = logging.getLogger(__name__)


class AdapterLanguageEncoder(nn.Module):
    @configurable
    def __init__(
        self,
        tokenizer,
        lang_encoder,
        is_thyroid,
        is_polyp,
        adapter,
        freeze_logit_scale: bool = False,
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.lang_encoder = lang_encoder
        self.is_thyroid = is_thyroid
        self.is_polyp = is_polyp
        self.adapter = adapter
        # CLIP-standard temperature init: log(1/0.07) ≈ 2.66 → exp ≈ 14.3.
        # If FREEZE_LOGIT_SCALE is set, hold this value constant — class
        # discrimination then must come entirely from embedding geometry,
        # not from optimizer-discovered temperature growth. argmax over
        # classes is temperature-invariant, so freezing does not affect
        # per-pixel classification semantics; it only affects gradient
        # magnitude in softmax-based losses (loss_grounding_ce, loss_labels)
        # and confidence calibration at the 0.5 threshold.
        self._frozen_logit_scale_value = math.log(1 / 0.07)
        self.logit_scale = nn.Parameter(torch.tensor(self._frozen_logit_scale_value))
        self.freeze_logit_scale = bool(freeze_logit_scale)
        if self.freeze_logit_scale:
            self.logit_scale.requires_grad_(False)
            # `requires_grad_(False)` does NOT prevent `load_state_dict` from
            # overwriting `.data` — checkpoint loading bypasses autograd. So
            # we also register a post-load hook that snaps the parameter back
            # to the desired value after any state-dict load. Without this,
            # resuming from a checkpoint with logit_scale=4.12 (e.g.
            # seem_focall_v1.pt) would leave the "frozen" value at 4.12
            # instead of the CLIP-standard 2.66.
            self.register_load_state_dict_post_hook(
                self._reset_frozen_logit_scale_hook
            )
            logger.info(
                f"[AdapterLanguageEncoder] logit_scale FROZEN at "
                f"{self.logit_scale.item():.4f} "
                f"(exp = {self.logit_scale.exp().item():.4f}); "
                "post-load hook will re-snap it if a checkpoint overwrites it."
            )
        print(f"ADAPTERLANGUAGEENCODER: is_thyroid: {self.is_thyroid} is_polyp: {self.is_polyp}")

    def _reset_frozen_logit_scale_hook(self, module, incompatible_keys):
        """Post-load hook: after any state_dict load (e.g. resuming from a
        pretrained SEEM checkpoint with logit_scale ≈ 4.12), reset the
        parameter back to the frozen init value so the freeze is honoured
        against the *intended* temperature, not the checkpoint's converged one.
        """
        with torch.no_grad():
            self.logit_scale.data.fill_(self._frozen_logit_scale_value)
        self.logit_scale.requires_grad_(False)
        logger.info(
            f"[AdapterLanguageEncoder] post-load: re-snapped logit_scale to "
            f"{self.logit_scale.item():.4f} "
            f"(exp = {self.logit_scale.exp().item():.4f})"
        )

    @classmethod
    def from_config(cls, cfg):
        print(
            f"Intialize adapter language encoder with config: {cfg['MODEL']['TEXT']['HF_TAG']}"
        )
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            cfg["MODEL"]["TEXT"]["HF_TAG"]
        )
        lang_encoder = transformers.AutoModel.from_pretrained(
            cfg["MODEL"]["TEXT"]["HF_TAG"]
        )
        is_thyroid = cfg["MODEL"].get("IS_THYROID", False)
        is_polyp = cfg['MODEL'].get("IS_POLYP", False)
        adapter = nn.Linear(
            lang_encoder.config.hidden_size, cfg["MODEL"]["TEXT"]["WIDTH"]
        )
        freeze = cfg["MODEL"]["TEXT"].get("FREEZE", False)
        if freeze:
            print(f"Freezing language encoder parameters")
            for param in lang_encoder.parameters():
                param.requires_grad = False

        use_lora = cfg["MODEL"]["TEXT"].get("LORA", False)
        if use_lora:
            lora_cfg = cfg["MODEL"]["TEXT"].get("LORA_CONFIG", {})
            lora_config = {
                "task_type": lora_cfg.get(
                    "TASK_TYPE", TaskType.FEATURE_EXTRACTION
                ),
                "inference_mode": False,
                "r": lora_cfg.get("RANK", 8),
                "lora_alpha": lora_cfg.get("ALPHA", 32),
                "lora_dropout": lora_cfg.get("DROPOUT", 0.1),
            }
            try:
                lang_encoder = get_peft_model(
                    lang_encoder, LoraConfig(**lora_config)
                )
            except Exception as e:
                logger.error(
                    f"Error initializing lora: {e}, {traceback.format_exc()}"
                )
                raise e

        freeze_logit_scale = cfg["MODEL"]["TEXT"].get("FREEZE_LOGIT_SCALE", False)
        return {
            "tokenizer": tokenizer,
            "lang_encoder": lang_encoder,
            "is_thyroid": is_thyroid,
            "is_polyp": is_polyp,
            "adapter": adapter,
            "freeze_logit_scale": freeze_logit_scale,
        }

    def get_text_embeddings(
        self,
        class_names,
        name="default",
        is_eval=False,
        add_bgd=False,
        prompt=True,
        norm=True,
        store_buffer=None,
    ):
        if "background" in class_names:
            self.has_background = True
        else:
            self.has_background = False
        if not is_eval:
            if prompt:  # whether to use prompt engineering
                # randomly sample one template
                if self.is_thyroid:  # use thyroid prompt engineering
                    arbitary_concepts = [
                        prompt_engineering_thyroid(
                            class_names[label]
                            .replace("-other", "")
                            .replace("-merged", "")
                            .replace("-stuff", ""),
                            topk=10000,
                            suffix=".",
                        )
                        for label in range(len(class_names))
                    ]
                    # arbitary_concepts = [
                    #     prompt_engineering(
                    #         class_names[label]
                    #         .replace("-other", "")
                    #         .replace("-merged", "")
                    #         .replace("-stuff", ""),
                    #         topk=10000,
                    #         suffix=".",
                    #     )
                    #     for label in range(len(class_names))
                    # ]
                elif self.is_polyp:
                    actual_class_names = [n for n in class_names if n != 'background']
                    arbitary_concepts = [
                        prompt_engineering_polyp(
                            class_names[label]
                            .replace("-other", "")
                            .replace("-merged", "")
                            .replace("-stuff", ""),
                            topk=10000,
                            suffix=".",
                        ) for label in range(len(actual_class_names))
                    ]
                    if self.has_background:
                        arbitary_concepts.append("A background.")
                    # print("HERREEEEEE: ", arbitary_concepts)
                else:
                    arbitary_concepts = [
                        prompt_engineering(
                            class_names[label]
                            .replace("-other", "")
                            .replace("-merged", "")
                            .replace("-stuff", ""),
                            topk=10000,
                            suffix=".",
                        )
                        for label in range(len(class_names))
                    ]
                if add_bgd:
                    arbitary_concepts.append("A background in coco.")
                
                # logger.info(f"Arbitrary concepts: \n{arbitary_concepts}")
            else:
                arbitary_concepts = class_names

            input_ids = []
            attention_masks = []
            for txt in arbitary_concepts:
                tokens = self.tokenizer(
                    txt,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt",
                )
                tokens["input_ids"].squeeze_()
                tokens["attention_mask"].squeeze_()
                input_ids.append(tokens["input_ids"])
                attention_masks.append(tokens["attention_mask"])

            arbitary_tokens = torch.stack(input_ids)
            arbitary_attention_masks = torch.stack(attention_masks)
            text_emb = self.forward_language(
                (arbitary_tokens.cuda(), arbitary_attention_masks.cuda()),
                norm=norm,
            )
            setattr(self, "{}_text_embeddings".format(name), text_emb)
        else:
            with torch.no_grad():

                def extract_mean_emb(txts):
                    tokens = self.tokenizer(
                        txts,
                        padding="max_length",
                        truncation=True,
                        return_tensors="pt",
                    )
                    text_emb = self.forward_language(
                        (
                            tokens["input_ids"].cuda(),
                            tokens["attention_mask"].cuda(),
                        ),
                        norm=norm,
                    )
                    text_emb = text_emb.mean(dim=0)
                    text_emb = text_emb / text_emb.norm()
                    return text_emb

                # if not self.is_thyroid:
                #     templates = get_prompt_templates()
                if self.is_thyroid:
                    templates = get_prompt_templates_thyroid(
                        include_postfix=True
                    )  # so that we can add postfix to the templates
                elif self.is_polyp: # can only be thyroid, or polyp, or general coco
                    templates = get_prompt_templates_polyp(
                        include_postfix=True
                    )
                else:
                    templates = get_prompt_templates()

                clss_embeddings = []
                if prompt:
                    for clss in class_names:
                        if clss == "background":
                            clss_embeddings.append(
                                extract_mean_emb(["A background."])
                            )
                        else:
                            txts = [
                                template.format(
                                    clss.replace("-other", "")
                                    .replace("-merged", "")
                                    .replace("-stuff", "")
                                )
                                for template in templates
                            ]
                            logger.info(f"Embedding text for classes: \n{txts}")
                            clss_embeddings.append(extract_mean_emb(txts))
                else:
                    for clss in class_names:
                        clss_embeddings.append(extract_mean_emb([clss]))

                if add_bgd:
                    txts = ["A background in coco."]
                    clss_embeddings.append(extract_mean_emb(txts))
                print(f"clss_embeddings: {len(clss_embeddings)}")
                text_emb = torch.stack(clss_embeddings, dim=0)
                setattr(self, "{}_text_embeddings".format(name), text_emb)

    def reset_text_embeddings(self, name="default"):
        pass

    def get_text_token_embeddings(
        self, txts, name="default", token=False, norm=False
    ):
        if not token:
            tokens = self.tokenizer(
                txts,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            tokens = {key: value.cuda() for key, value in tokens.items()}
        else:
            tokens = txts
        token_emb, class_emb = self.forward_language_token(
            (tokens["input_ids"], tokens["attention_mask"]), norm=norm
        )
        ret = {
            "tokens": tokens,
            "token_emb": token_emb,
            "class_emb": class_emb,
        }
        setattr(self, "{}_token_embeddings".format(name), ret)
        return ret

    def forward_language(self, texts, norm=True):
        x = self.lang_encoder(*texts)
        x = x["last_hidden_state"][:, 0]  # get the cls token
        x = self.adapter(x)
        if norm:
            x = x / (x.norm(dim=-1, keepdim=True) + 1e-7)
        return x

    def forward_language_token(self, texts, norm=False):
        x = self.lang_encoder(*texts)
        token_x = x["last_hidden_state"]
        class_x = token_x[:, 0]
        class_x = self.adapter(class_x)
        token_x = self.adapter(token_x)
        if norm:
            class_x = class_x / (class_x.norm(dim=-1, keepdim=True) + 1e-7)
            token_x = token_x / (token_x.norm(dim=-1, keepdim=True) + 1e-7)
        return token_x, class_x

    def compute_similarity(self, v_emb, name="default", fake=False):
        # v_emb shape B x n_queries x 512
        if fake:
            return None
        v_emb = v_emb / (v_emb.norm(dim=-1, keepdim=True) + 1e-7)
        t_emb = getattr(
            self, "{}_text_embeddings".format(name)
        )  # shape n_classes x 512 for default_text_embeddings
        output = (
            self.logit_scale.exp() * v_emb @ t_emb.unsqueeze(0).transpose(1, 2)
        )
        return output


@register_model
def get_adapter_language_encoder(cfg, **kwargs):
    return AdapterLanguageEncoder(cfg)
