"""FNV-1a hashing for all ZeroCLIP variants.

Combines hash functions from all four plans into a single module.
All functions are pure and deterministic.
"""

import math
import struct

FNV_PRIME = 1099511628211
FNV_OFFSET = 14695981039346656037
MASK64 = 0xFFFFFFFFFFFFFFFF


def fnv64(data: bytes) -> int:
    """FNV-1a 64-bit hash."""
    h = FNV_OFFSET
    for byte in data:
        h ^= byte
        h = (h * FNV_PRIME) & MASK64
    return h


def pack_seed(concept_id: int, style_id: int, mood_salt: int, world_seed: int) -> bytes:
    """Pack 4-tuple seed into 16 bytes. Used by A, B, D."""
    return struct.pack(
        '<HHHxxxxxq',
        concept_id & 0xFFFF,
        style_id & 0xFFFF,
        mood_salt & 0xFFFF,
        world_seed & MASK64,
    )


def pack_seed_c(seed: int) -> bytes:
    """Pack single u64 seed into 8 bytes. Used by C."""
    return struct.pack('<Q', seed & MASK64)


def child_hash(parent: int, salt: int) -> int:
    """Derive a child hash from parent + salt."""
    return fnv64(struct.pack('<QI', parent, salt & 0xFFFFFFFF))


def hash_to_float(h: int) -> float:
    """Lower 32 bits of hash to float in [0, 1)."""
    return (h & 0xFFFFFFFF) / 0x100000000


def hash_to_normal(h: int, salt: int = 0) -> float:
    """Box-Muller normal sample from hash. Used by C."""
    h1 = child_hash(h, salt)
    h2 = child_hash(h, salt + 1)
    u1 = max(hash_to_float(h1), 1e-10)
    u2 = hash_to_float(h2)
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
