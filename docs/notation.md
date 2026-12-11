# Tensor notation

Tensor names carry a shape suffix backed by shape `assert`s. A name whose suffix
encodes its shape needs no extra comment. Lower-case letters mark base
dimensions (below). Upper-case letters mark a relation of them (offset, multiple
or concatenation).

| Letter | Dimension | Typical |
|---|---|---|
| `b` | `batch` | varies |
| `s` | `sequence` length | varies |
| `d` | `d_model` | 768, 1024 |
| `h` | `nheads` | varies |
| `p` | `per_head_dim` | 64, 128 |
| `r` | `state_rank` | 64, 128, 256 |
| `g` | `ngroups` | 1 … `nheads` |
| `l` | `chunk_len` | 64 … 256 |
| `n` | `nchunks` | varies |
