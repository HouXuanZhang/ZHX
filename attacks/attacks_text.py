#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: attacks/attacks_text.py

功能 / Purpose:
    阶段5 步骤20 & 21: 实现简单的文本对抗攻击/扰动函数，用于在 token 级别模拟删词与“近似替换”（随机 token 替换，而非真正语义同义词）。

说明:
    - 为了避免引入额外依赖（如 WordNet、TextAttack），这里在 **token id 层面** 实现近似的删除与替换操作。
    - delete_words: 将一部分有效 token 位置置为 pad_token_id，并将对应 attention_mask 置 0。
    - random_token_replace: 将一部分 token 随机替换为词表中其它非特殊 token（避开特殊符号），模拟 token-level 扰动。

输入 / Input:
    - input_ids: (B, L) 或 (L,) 的 token id 张量
    - attention_mask: (B, L) 或 (L,) 的 mask 张量（1 表示有效 token）
    - ratio: 扰动比例，例如 0.2 表示约 20% 的 token 位置被删/替换
    - pad_token_id: pad 的 token id
    - tokenizer: HuggingFace tokenizer，用于获取 vocab_size 和特殊 token id

输出 / Output:
    - (new_input_ids, new_attention_mask): 扰动后的 token id 与 mask

主要步骤 / Main Steps:
    1. 定位有效 token 位置（mask==1 且非 pad/special token）
    2. 按给定比例随机选择部分位置
    3. delete_words: 将这些位置替换为 pad_token_id，并将 mask 置 0
    4. random_token_replace: 将这些位置替换为其它随机 token id

运行方式 / Usage:
    在 evaluate.py 中调用，例如：
        from attacks.attacks_text import delete_words, synonym_replace
        ids_adv, mask_adv = delete_words(ids, mask, ratio, pad_token_id)
"""

from typing import Tuple, Sequence

import torch

Tensor = torch.Tensor


def _as_batch(x: Tensor) -> Tensor:
    """确保输入为 (B, L) 形式；若为 (L,) 则增加 batch 维。"""
    if x.dim() == 1:
        return x.unsqueeze(0)
    return x


def delete_words(
    input_ids: Tensor,
    attention_mask: Tensor,
    ratio: float,
    pad_token_id: int,
) -> Tuple[Tensor, Tensor]:
    """在 token 级别执行“删词”操作：随机将一定比例的 token 置为 pad。

    参数:
        input_ids: (B, L) 或 (L,) 的 token id；
        attention_mask: (B, L) 或 (L,)；
        ratio: 删除比例 (0~1)；
        pad_token_id: pad 的 id。
    返回:
        (new_input_ids, new_attention_mask) 与输入形状一致。
    """
    ids = _as_batch(input_ids).clone()
    mask = _as_batch(attention_mask).clone()
    B, L = ids.shape
    if ratio <= 0:
        return ids.view_as(input_ids), mask.view_as(attention_mask)

    for b in range(B):
        valid_positions = ((mask[b] == 1) & (ids[b] != pad_token_id)).nonzero(as_tuple=False).view(-1)
        if valid_positions.numel() == 0:
            continue
        k = max(1, int(valid_positions.numel() * ratio))
        perm = torch.randperm(valid_positions.numel(), device=ids.device)
        chosen = valid_positions[perm[:k]]
        ids[b, chosen] = pad_token_id
        mask[b, chosen] = 0

    return ids.view_as(input_ids), mask.view_as(attention_mask)


def random_token_replace(
    input_ids: Tensor,
    attention_mask: Tensor,
    ratio: float,
    tokenizer,
) -> Tuple[Tensor, Tensor]:
    """在 token 级别执行简单的“随机 token 替换”攻击: 随机将部分 token 换成词表中其它 token（近似 synonym）。

    参数:
        input_ids: (B, L) 或 (L,)；
        attention_mask: (B, L) 或 (L,)；
        ratio: 替换比例 (0~1)；
        tokenizer: HuggingFace tokenizer，用于获取 vocab_size 与特殊 token id。
    返回:
        (new_input_ids, new_attention_mask)。mask 结构保持不变。
    """
    ids = _as_batch(input_ids).clone()
    mask = _as_batch(attention_mask).clone()
    B, L = ids.shape
    if ratio <= 0:
        return ids.view_as(input_ids), mask.view_as(attention_mask)

    vocab_size = int(getattr(tokenizer, "vocab_size", 0) or 0)
    if vocab_size <= 0:
        # 若无法获取词表大小，则直接返回原序列
        return ids.view_as(input_ids), mask.view_as(attention_mask)

    special_ids = set()
    for attr in ["pad_token_id", "cls_token_id", "sep_token_id", "bos_token_id", "eos_token_id"]:
        val = getattr(tokenizer, attr, None)
        if val is not None:
            special_ids.add(int(val))

    for b in range(B):
        if not special_ids:
            is_special = torch.zeros_like(ids[b], dtype=torch.bool)
        else:
            special_tensor = torch.tensor(list(special_ids), device=ids.device)
            is_special = (ids[b].unsqueeze(-1) == special_tensor).any(dim=-1)
        valid_positions = ((mask[b] == 1) & (~is_special)).nonzero(as_tuple=False).view(-1)
        if valid_positions.numel() == 0:
            continue
        k = max(1, int(valid_positions.numel() * ratio))
        perm = torch.randperm(valid_positions.numel(), device=ids.device)
        chosen = valid_positions[perm[:k]]
        for pos in chosen:
            orig = int(ids[b, pos].item())
            # 采样一个不同于原 token 且不在 special_ids 中的随机 token id
            for _ in range(10):
                new_id = int(torch.randint(0, vocab_size, (1,), device=ids.device).item())
                if new_id != orig and new_id not in special_ids:
                    ids[b, pos] = new_id
                    break

    return ids.view_as(input_ids), mask.view_as(attention_mask)



# 保留旧接口名 synonym_replace 作为对 random_token_replace 的别名，便于兼容已有调用。
def synonym_replace(input_ids, attention_mask, ratio, tokenizer):
    """兼容别名: 调用 random_token_replace。"""
    return random_token_replace(input_ids, attention_mask, ratio, tokenizer)
