"""SM103 (Blackwell B300) Token-Level SparseEngine package for RBA-MAGI-2."""

from .engine import PRESETS, SM103TokenConfig, SM103TokenEngine, load_config, sm103_token_overlay
from .fa4_tok_sm103 import (
    fa4_block_sparse_attend,
    kkt_pack_fa4_blocks_sm103,
    merge_tail_sm103,
    score_tok_to_blk_sm103,
)
from .gather_sm103 import bivar_tn_bias_sm103_, gather_kv_extra_sm103, reference_gather_kv_extra_magi2
from .select_sm103 import (
    kkt_threshold_sm103,
    reference_select_tokens_subq,
    score_subq_bitmask_sm103,
    unpack_bits_sm103,
)

TOKEN_SPARSE_MODES = tuple(sorted(PRESETS.keys()))

__all__ = [
    "PRESETS",
    "SM103TokenConfig",
    "SM103TokenEngine",
    "TOKEN_SPARSE_MODES",
    "bivar_tn_bias_sm103_",
    "fa4_block_sparse_attend",
    "gather_kv_extra_sm103",
    "kkt_pack_fa4_blocks_sm103",
    "kkt_threshold_sm103",
    "load_config",
    "merge_tail_sm103",
    "reference_gather_kv_extra_magi2",
    "reference_select_tokens_subq",
    "score_subq_bitmask_sm103",
    "score_tok_to_blk_sm103",
    "sm103_token_overlay",
    "unpack_bits_sm103",
]
