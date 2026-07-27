"""Single-image inference utilities for motto."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageDraw, ImageFont
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor

from motto.modeling_qwen3 import Qwen3VLGroundingPrompt


DEFAULT_QUESTION_TEMPLATE = "Look at the reference images and find the TARGET in the last image."


@dataclass
class InferenceConfig:
    checkpoint_path: str
    image_path: str
    phrase: str = "object"
    processor_path: str | None = None
    question: str | None = None
    output_path: str = "vis_auto_trigger.jpg"
    device: str = "auto"
    dtype: str = "auto"
    max_new_tokens: int = 256
    score_threshold: float = 0.5
    nms_iou_threshold: float = 0.3
    topk: int = 50
    num_det_tokens: int = 9
    num_img_tokens: int = 10
    num_evi_tokens: int = 25
    num_vis_tokens: int = 9
    num_queries: int = 300
    max_p_tokens: int = 4
    max_r_tokens: int = 6


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def resolve_dtype(dtype: str, device: torch.device) -> torch.dtype:
    if dtype == "auto":
        return torch.bfloat16 if device.type == "cuda" else torch.float32
    dtype_map = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
    }
    if dtype not in dtype_map:
        raise ValueError(f"Unsupported dtype: {dtype}")
    return dtype_map[dtype]


def register_grounding_tokens(processor: Any, config: InferenceConfig) -> dict[str, Any]:
    tokenizer = processor.tokenizer

    det_tokens = [f"<DET_{i}>" for i in range(config.num_det_tokens)]
    img_tokens = [f"<IMG_{i}>" for i in range(config.num_img_tokens)]
    evi_tokens = [f"<EVI_{i}>" for i in range(config.num_evi_tokens)]
    vis_tokens = [f"<VIS_{i}>" for i in range(config.num_vis_tokens)]
    extra_tokens = ["<AGG>", "<VIS_START>", "<VIS_END>"]

    tokenizer.add_special_tokens(
        {"additional_special_tokens": det_tokens + img_tokens + evi_tokens + vis_tokens + extra_tokens}
    )

    return {
        "det_token_ids": tokenizer.convert_tokens_to_ids(det_tokens),
        "img_token_ids": tokenizer.convert_tokens_to_ids(img_tokens),
        "evi_token_ids": tokenizer.convert_tokens_to_ids(evi_tokens),
        "agg_token_id": tokenizer.convert_tokens_to_ids("<AGG>"),
        "vis_placeholder_ids": tokenizer.convert_tokens_to_ids(vis_tokens),
        "vis_start_id": tokenizer.convert_tokens_to_ids("<VIS_START>"),
        "vis_end_id": tokenizer.convert_tokens_to_ids("<VIS_END>"),
    }


def load_processor(config: InferenceConfig) -> Any:
    processor_path = config.processor_path or config.checkpoint_path
    return AutoProcessor.from_pretrained(processor_path, trust_remote_code=True)


def load_model(
    config: InferenceConfig,
    token_ids: dict[str, Any],
    device: torch.device,
    dtype: torch.dtype,
) -> Qwen3VLGroundingPrompt:
    model = Qwen3VLGroundingPrompt.from_pretrained(
        config.checkpoint_path,
        dtype=dtype,
        trust_remote_code=True,
        ignore_mismatched_sizes=True,
        det_token_ids=token_ids["det_token_ids"],
        img_token_ids=token_ids["img_token_ids"],
        evi_token_ids=token_ids["evi_token_ids"],
        vis_placeholder_ids=token_ids["vis_placeholder_ids"],
        vis_start_id=token_ids["vis_start_id"],
        vis_end_id=token_ids["vis_end_id"],
        num_queries=config.num_queries,
        max_p_tokens=config.max_p_tokens,
        max_r_tokens=config.max_r_tokens,
    )
    model.det_token_ids = token_ids["det_token_ids"]
    model.img_token_ids = token_ids["img_token_ids"]
    model.evi_token_ids = token_ids["evi_token_ids"]
    model.agg_token_id = token_ids["agg_token_id"]
    return model.to(device).eval()


def set_trigger_token(processor: Any, model: Qwen3VLGroundingPrompt) -> None:
    model.trigger_token_ids = processor.tokenizer.convert_tokens_to_ids(["."])


def build_question(phrase: str, question: str | None = None) -> str:
    if question:
        return question
    return DEFAULT_QUESTION_TEMPLATE.replace("TARGET", phrase)


def build_messages(image_path: str, question: str) -> list[dict[str, Any]]:
    return [
        {
            "role": "system",
            "content": [{"type": "text", "text": "You are a helpful assistant"}],
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path, "max_pixels": 1024 * 32 * 32},
                {"type": "text", "text": question},
            ],
        },
    ]


def prepare_inputs(processor: Any, messages: list[dict[str, Any]], device: torch.device, dtype: torch.dtype) -> Any:
    text_input = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text_input],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(device)

    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].to(dtype)
    return inputs


@torch.no_grad()
def nms_cxcywh(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    iou_threshold: float,
    score_threshold: float,
    topk: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    keep = scores >= score_threshold
    if keep.sum() == 0:
        return boxes[:0], scores[:0], torch.empty(0, dtype=torch.long, device=boxes.device)

    original_idx = torch.nonzero(keep, as_tuple=False).squeeze(1)
    boxes = boxes[keep].float()
    scores = scores[keep].float()
    xyxy = cxcywh_to_xyxy(boxes).clamp(0.0, 1.0)

    valid = (xyxy[:, 2] > xyxy[:, 0]) & (xyxy[:, 3] > xyxy[:, 1])
    if valid.sum() == 0:
        return boxes[:0], scores[:0], torch.empty(0, dtype=torch.long, device=boxes.device)

    boxes = boxes[valid]
    scores = scores[valid]
    xyxy = xyxy[valid]
    original_idx = original_idx[valid]

    order = scores.argsort(descending=True)
    kept: list[torch.Tensor] = []
    while order.numel() > 0 and len(kept) < topk:
        current = order[0]
        kept.append(current)
        if order.numel() == 1:
            break
        ious = box_iou_one_to_many(xyxy[current], xyxy[order[1:]])
        order = order[1:][ious <= iou_threshold]

    keep_idx = torch.stack(kept) if kept else torch.empty(0, dtype=torch.long, device=boxes.device)
    return boxes[keep_idx], scores[keep_idx], original_idx[keep_idx]


def cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    cx, cy, width, height = boxes.unbind(-1)
    half_w = width / 2
    half_h = height / 2
    return torch.stack((cx - half_w, cy - half_h, cx + half_w, cy + half_h), dim=-1)


def box_iou_one_to_many(box: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    inter_x1 = torch.maximum(box[0], boxes[:, 0])
    inter_y1 = torch.maximum(box[1], boxes[:, 1])
    inter_x2 = torch.minimum(box[2], boxes[:, 2])
    inter_y2 = torch.minimum(box[3], boxes[:, 3])
    inter_area = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)

    box_area = (box[2] - box[0]).clamp(min=0) * (box[3] - box[1]).clamp(min=0)
    boxes_area = (boxes[:, 2] - boxes[:, 0]).clamp(min=0) * (boxes[:, 3] - boxes[:, 1]).clamp(min=0)
    union = box_area + boxes_area - inter_area
    return inter_area / union.clamp(min=1e-6)


def draw_boxes(
    image_path: str,
    boxes: torch.Tensor,
    scores: torch.Tensor,
    output_path: str,
    fallback_top1: bool = True,
) -> None:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    width, height = image.size

    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except OSError:
        font = ImageFont.load_default()

    if boxes.numel() == 0 and not fallback_top1:
        image.save(output_path)
        return

    for box, score in zip(boxes.cpu(), scores.cpu()):
        cx, cy, bw, bh = box.tolist()
        x1 = (cx - bw / 2) * width
        y1 = (cy - bh / 2) * height
        x2 = (cx + bw / 2) * width
        y2 = (cy + bh / 2) * height
        draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
        label = f"{score.item():.2f}"
        label_box = draw.textbbox((x1, y1), label, font=font)
        draw.rectangle(label_box, fill="red")
        draw.text((x1, y1), label, fill="white", font=font)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


@torch.no_grad()
def run_single_image_inference(config: InferenceConfig) -> dict[str, Any]:
    device = resolve_device(config.device)
    dtype = resolve_dtype(config.dtype, device)
    processor = load_processor(config)
    token_ids = register_grounding_tokens(processor, config)
    model = load_model(config, token_ids, device, dtype)
    set_trigger_token(processor, model)

    question = build_question(config.phrase, config.question)
    messages = build_messages(config.image_path, question)
    inputs = prepare_inputs(processor, messages, device, dtype)

    generated = model.generate_with_boxes(
        input_ids=inputs.input_ids,
        pixel_values=inputs.pixel_values,
        image_grid_thw=inputs.image_grid_thw,
        attention_mask=inputs.attention_mask,
        max_new_tokens=config.max_new_tokens,
        use_cache=False,
    )

    input_len = inputs.input_ids.shape[1]
    generated_ids = generated["sequences"][:, input_len:]
    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]

    det_outputs = generated["det_outputs"]
    pred_boxes = det_outputs["pred_boxes"][0]
    pred_logits = det_outputs["pred_logits"][0]
    scores = torch.sigmoid(pred_logits).squeeze(-1)

    boxes, scores, keep_idx = nms_cxcywh(
        pred_boxes,
        scores,
        iou_threshold=config.nms_iou_threshold,
        score_threshold=config.score_threshold,
        topk=config.topk,
    )
    draw_boxes(config.image_path, boxes, scores, config.output_path)

    return {
        "text": generated_text,
        "boxes": boxes.detach().cpu(),
        "scores": scores.detach().cpu(),
        "keep_indices": keep_idx.detach().cpu(),
        "det_mask": det_outputs["mask"][0].detach().cpu().item(),
        "output_path": config.output_path,
        "question": question,
    }
