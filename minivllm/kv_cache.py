"""Paged KV cache, the core idea of vLLM's PagedAttention, in plain PyTorch.

Why a KV cache: to generate token N+1 the model needs the keys and values of
tokens 1..N at every layer. Recomputing them each step makes generation
O(N^2). Instead we store them once and only compute K/V for the new token.

Why paged: reserving room for max_len tokens per request wastes most of the
memory, because most requests stop early. So the cache is one big pool of
fixed-size blocks (16 tokens each). A sequence owns a list of blocks, its
"block table", and gets a new block only when the previous one is full,
exactly like virtual memory pages. Memory waste is at most one partly-filled
block per sequence.

Layout of the pool (per layer): [num_blocks * block_size, n_kv_heads, head_dim].
A token's "slot" is block_id * block_size + offset_in_block.
Block 0 is never handed out: padding tokens write into it and are masked out.

Prefix caching (optional): a full block is identified by a hash of its 16
tokens and of every token before it. When a new request starts with the same
tokens as an earlier one (the same system prompt, the same pasted document,
the conversation so far), it reuses those blocks instead of recomputing and
storing them again. Blocks have a reference count. A block nobody uses any
more keeps its contents and stays findable until its memory is needed, then
the least recently used one is recycled. Only full blocks are shared and a
sequence only ever writes into its own last block, so a shared block is never
written again (no copy-on-write needed).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import torch

NULL_BLOCK = 0


class OutOfBlocks(Exception):
    pass


class BlockAllocator:
    """Reference-counted blocks. Block 0 is reserved for padding.

    A block is in one of three states: in use (refcount > 0), cached (refcount
    0 but still holding a known prefix, may be reused or recycled) or free.
    Cached blocks count as free: allocate() recycles the least recently
    released one when the free list is empty.
    """

    def __init__(self, num_blocks: int):
        if num_blocks < 2:
            raise ValueError("need at least 2 blocks")
        self.num_blocks = num_blocks
        self._free = list(range(num_blocks - 1, 0, -1))  # pop() hands out 1, 2, 3, ...
        self.refs = [0] * num_blocks
        self.hash_of: dict[int, int] = {}  # block -> prefix hash, for cached/shareable blocks
        self.block_of: dict[int, int] = {}  # prefix hash -> block
        self._cached: OrderedDict[int, None] = OrderedDict()  # refcount-0 blocks with a hash, LRU first

    @property
    def num_free(self) -> int:
        return len(self._free) + len(self._cached)

    @property
    def num_used(self) -> int:
        return self.num_blocks - 1 - self.num_free

    @property
    def num_cached(self) -> int:
        return len(self._cached)

    def allocate(self) -> int:
        if self._free:
            block = self._free.pop()
        elif self._cached:
            block, _ = self._cached.popitem(last=False)  # recycle the least recently used
            del self.block_of[self.hash_of.pop(block)]
        else:
            raise OutOfBlocks
        self.refs[block] = 1
        return block

    def share(self, block: int) -> None:
        """One more sequence uses this (cached or in-use) block."""
        if self.refs[block] == 0:
            del self._cached[block]
        self.refs[block] += 1

    def free(self, blocks: list[int]) -> None:
        # Reversed, so a sequence's last blocks are recycled before its first
        # ones: the start of a prompt is the part most likely to be shared.
        for block in reversed(blocks):
            self.refs[block] -= 1
            if self.refs[block] > 0:
                continue
            if block in self.hash_of:
                self._cached[block] = None
            else:
                self._free.append(block)

    def register(self, block: int, h: int) -> None:
        if h not in self.block_of and block not in self.hash_of:
            self.block_of[h] = block
            self.hash_of[block] = h


@dataclass
class BatchLayout:
    """Everything one forward pass needs to know about where tokens live.

    B rows (sequences), T new tokens per row (right-padded), L cached tokens per row (padded).
    """

    input_ids: torch.Tensor  # [B, T] new tokens
    positions: torch.Tensor  # [B, T] absolute position of each new token (0 for padding)
    slot_mapping: torch.Tensor  # [B, T] cache slot each new token's K/V is written to
    token_slots: torch.Tensor  # [B, L] cache slot of every token of the row, in order
    attn_mask: torch.Tensor  # [B, 1, T, L] True where query t may attend key l
    last_index: torch.Tensor  # [B] index (in T) of each row's last real new token


class PagedKVCache:
    def __init__(
        self,
        num_layers: int,
        n_kv_heads: int,
        head_dim: int,
        num_blocks: int,
        block_size: int,
        device: str | torch.device,
        dtype: torch.dtype,
        prefix_caching: bool = False,
    ):
        self.block_size = block_size
        self.prefix_caching = prefix_caching
        self.device = torch.device(device)
        self.allocator = BlockAllocator(num_blocks)
        shape = (num_layers, num_blocks * block_size, n_kv_heads, head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)

    @classmethod
    def for_model(cls, cfg, num_blocks: int, block_size: int, device, dtype, prefix_caching=False) -> PagedKVCache:
        return cls(
            cfg.num_hidden_layers,
            cfg.num_key_value_heads,
            cfg.head_dim,
            num_blocks,
            block_size,
            device,
            dtype,
            prefix_caching,
        )

    @staticmethod
    def bytes_per_token(cfg, dtype: torch.dtype) -> int:
        itemsize = torch.empty((), dtype=dtype).element_size()
        return 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * cfg.head_dim * itemsize

    # ---- block bookkeeping -------------------------------------------------

    def blocks_needed(self, num_tokens: int) -> int:
        return -(-num_tokens // self.block_size)  # ceil division

    def can_fit(self, extra_blocks: int) -> bool:
        return self.allocator.num_free >= extra_blocks

    def ensure_capacity(self, block_table: list[int], num_tokens: int) -> None:
        """Grow block_table in place until it can hold num_tokens tokens."""
        while len(block_table) < self.blocks_needed(num_tokens):
            block_table.append(self.allocator.allocate())

    def release(self, block_table: list[int]) -> None:
        self.allocator.free(block_table)
        block_table.clear()

    # ---- prefix caching ----------------------------------------------------

    def _hash(self, parent: int | None, tokens: list[int]) -> int:
        return hash((parent, *tokens))

    def match_prefix(self, token_ids: list[int]) -> list[int]:
        """Cached blocks that hold the start of token_ids, in order.

        At least one token is always left to compute: the model needs the last
        token's output to sample the next one.
        """
        if not self.prefix_caching:
            return []
        bs, blocks, parent = self.block_size, [], None
        for i in range((len(token_ids) - 1) // bs):
            parent = self._hash(parent, token_ids[i * bs : (i + 1) * bs])
            block = self.allocator.block_of.get(parent)
            if block is None:
                break
            blocks.append(block)
        return blocks

    def num_reclaimable(self, blocks: list[int]) -> int:
        """How many of these blocks currently count as free (cached, refcount 0)."""
        return sum(1 for b in blocks if self.allocator.refs[b] == 0)

    def take_prefix(self, block_table: list[int], block_hashes: list[int], blocks: list[int]) -> None:
        assert not block_table
        for b in blocks:
            self.allocator.share(b)
            block_table.append(b)
            block_hashes.append(self.allocator.hash_of[b])

    def register_full_blocks(self, block_table: list[int], block_hashes: list[int], token_ids, num_computed: int):
        """Make the sequence's newly completed blocks findable by later requests."""
        if not self.prefix_caching:
            return
        bs = self.block_size
        for i in range(len(block_hashes), num_computed // bs):
            parent = block_hashes[-1] if block_hashes else None
            h = self._hash(parent, token_ids[i * bs : (i + 1) * bs])
            block_hashes.append(h)
            self.allocator.register(block_table[i], h)

    # ---- used inside the model's forward pass ------------------------------

    def write(self, layer: int, layout: BatchLayout, k: torch.Tensor, v: torch.Tensor) -> None:
        slots = layout.slot_mapping.reshape(-1)
        self.k[layer].index_copy_(0, slots, k.reshape(slots.numel(), *k.shape[2:]))
        self.v[layer].index_copy_(0, slots, v.reshape(slots.numel(), *v.shape[2:]))

    def read(self, layer: int, layout: BatchLayout) -> tuple[torch.Tensor, torch.Tensor]:
        # index_select on a flat index is ~5x faster on MPS than k[layer][token_slots].
        B, L = layout.token_slots.shape
        flat = layout.token_slots.reshape(-1)
        k = self.k[layer].index_select(0, flat).view(B, L, *self.k.shape[2:])
        v = self.v[layer].index_select(0, flat).view(B, L, *self.v.shape[2:])
        return k, v

    # ---- building the layout for one step -----------------------------------

    def build_layout(
        self, new_tokens: list[list[int]], start_positions: list[int], block_tables: list[list[int]]
    ) -> BatchLayout:
        """new_tokens[i] are appended to row i, which already has start_positions[i] cached tokens."""
        bs = self.block_size
        B = len(new_tokens)
        T = max(len(t) for t in new_tokens)
        n_blocks = max(len(bt) for bt in block_tables)
        L = n_blocks * bs

        input_ids = torch.zeros(B, T, dtype=torch.long)
        positions = torch.zeros(B, T, dtype=torch.long)
        slot_mapping = torch.zeros(B, T, dtype=torch.long)  # padding -> slot 0 (null block)
        tables = torch.full((B, n_blocks), NULL_BLOCK, dtype=torch.long)
        last_index = torch.zeros(B, dtype=torch.long)

        for i, (toks, start, bt) in enumerate(zip(new_tokens, start_positions, block_tables)):
            n = len(toks)
            pos = torch.arange(start, start + n)
            input_ids[i, :n] = torch.tensor(toks)
            positions[i, :n] = pos
            table = torch.tensor(bt, dtype=torch.long)
            tables[i, : len(bt)] = table
            slot_mapping[i, :n] = table[pos // bs] * bs + pos % bs
            last_index[i] = n - 1

        token_slots = (tables[:, :, None] * bs + torch.arange(bs)).reshape(B, L)
        # Query at position p sees keys at positions 0..p (causal). Keys past the
        # end of a row are never <= p, so they are masked too. Padding queries
        # have position 0 and only see key 0, which keeps softmax finite.
        attn_mask = torch.arange(L)[None, None, :] <= positions[:, :, None]

        d = self.device
        return BatchLayout(
            input_ids=input_ids.to(d),
            positions=positions.to(d),
            slot_mapping=slot_mapping.to(d),
            token_slots=token_slots.to(d),
            attn_mask=attn_mask[:, None].to(d),
            last_index=last_index.to(d),
        )
