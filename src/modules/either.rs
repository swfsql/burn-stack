//! # Either blocks
//!
//! An [`EitherBlock`] holds one block of one of two block types. Its variant
//! selects the type:
//!
//! - `Left(A)` holds a block of type `A`,
//! - `Right(B)` holds a block of type `B`.
//!
//! So a `Layers<EitherBlock<A, B>>` holds real layers of two block types. The
//! layer schedule can run them in any order. Three or more block types nest,
//! for example `EitherBlock<EitherBlock<A, B>, C>`.
//!
//! **The options.** The options of an either block are the pair
//! `(A::Options, B::Options)`. A `Left` block reads `options.0`, and a `Right`
//! block reads `options.1`. So one value serves each layer of a stack, and no
//! block reads the options of the other block type.
//!
//! **The cache.** An [`EitherCache`] has the variant of the block that made
//! it. Each call of a block takes a cache, and an origin in a packed forward,
//! of the variant of the block. A cache or an origin of the other variant
//! panics. Two caches of different variants do not zip
//! ([`CacheTensors::zip_tensors`]).
//!
//! A layer stack starts each virtual layer from the fresh cache of its own
//! real layer ([`Layers::fresh_caches`](crate::modules::Layers::fresh_caches)).
//! So each cache of a stack has the variant of its block.
//!
//! **The path segment.** `#[derive(Module)]` on an enum enters each variant by
//! its name. So each parameter path of the block holds `Left` or `Right`, for
//! example `real_layers.2.block.Right.in_proj.weight`. A record of one variant
//! does not load into a block of the other variant.
//!
//! **The reset alignment.** One either block holds one variant, so
//! [`CausalBlock::reset_align`] gives the value of the block of that variant.
//! The layer stack combines the values of its real layers
//! ([`Layers::reset_align`](crate::modules::Layers::reset_align)).

use crate::modules::TensorZip;
use crate::prelude::*;
use crate::utils::UntiedParam;
use burn::config::Config;
use burn::prelude::*;

/// The panic message of a block that gets a cache or an origin of the other
/// variant.
const WRONG_VARIANT: &str = "the cache variant does not match the variant of the block";

/// A block that holds one block of one of two block types. Its variant selects
/// the type. Each call goes to the block of the variant. See the
/// [module docs](self).
#[allow(clippy::large_enum_variant)]
#[derive(Module, Debug)]
pub enum EitherBlock<A: Module, B: Module> {
    /// A block of type `A`. It reads the first half of the options.
    Left(A),
    /// A block of type `B`. It reads the second half of the options.
    Right(B),
}

/// The cache of an [`EitherBlock`]: the cache of the block of its variant.
///
/// This is run-time state, and not a `Module`. Its traversal visits the cache
/// of its variant.
#[derive(Clone, Debug)]
pub enum EitherCache<CA, CB> {
    /// The cache of a `Left` block.
    Left(CA),
    /// The cache of a `Right` block.
    Right(CB),
}

/// Zips `Left` with `Left` and `Right` with `Right`. Two caches of different
/// variants panic.
impl<CA: CacheTensors, CB: CacheTensors> CacheTensors for EitherCache<CA, CB> {
    fn zip_tensors(self, other: Self, z: &mut impl TensorZip) -> Self {
        match (self, other) {
            (Self::Left(a), Self::Left(b)) => Self::Left(a.zip_tensors(b, z)),
            (Self::Right(a), Self::Right(b)) => Self::Right(a.zip_tensors(b, z)),
            _ => panic!("the two caches differ in variant"),
        }
    }
}

/// Each method calls the method of the block of the variant. A `Left` block
/// reads `options.0`, and a `Right` block reads `options.1`. A cache of the
/// other variant panics.
impl<A: Block, B: Block> Block for EitherBlock<A, B> {
    type Cache = EitherCache<A::Cache, B::Cache>;
    /// The options of a `Left` block, then those of a `Right` block. Each
    /// block reads its own half.
    type Options = (A::Options, B::Options);

    fn block_forward(
        &self,
        x_bsd: Tensor<3>,
        cache: Self::Cache,
        options: Self::Options,
        pad: Option<Tensor<2, Bool>>,
    ) -> (Tensor<3>, Self::Cache) {
        match (self, cache) {
            (Self::Left(block), EitherCache::Left(cache)) => {
                let (y_bsd, cache) = block.block_forward(x_bsd, cache, options.0, pad);
                (y_bsd, EitherCache::Left(cache))
            }
            (Self::Right(block), EitherCache::Right(cache)) => {
                let (y_bsd, cache) = block.block_forward(x_bsd, cache, options.1, pad);
                (y_bsd, EitherCache::Right(cache))
            }
            _ => panic!("{WRONG_VARIANT}"),
        }
    }

    /// The fresh cache of the block of the variant, with that variant.
    fn fresh_cache(&self, batch: usize, device: &Device) -> Self::Cache {
        match self {
            Self::Left(block) => EitherCache::Left(block.fresh_cache(batch, device)),
            Self::Right(block) => EitherCache::Right(block.fresh_cache(batch, device)),
        }
    }

    /// The untied parameters of the block of the variant.
    fn untied_params(&self) -> Vec<UntiedParam> {
        match self {
            Self::Left(block) => block.untied_params(),
            Self::Right(block) => block.untied_params(),
        }
    }

    /// The answer of the block of the variant. A stack with one block that
    /// gives `false` takes no gradient horizon.
    fn takes_grad_horizon(&self) -> bool {
        match self {
            Self::Left(block) => block.takes_grad_horizon(),
            Self::Right(block) => block.takes_grad_horizon(),
        }
    }
}

/// Each method calls the method of the block of the variant. The cache and the
/// origin must both have the variant of the block, or the call panics.
impl<A: CausalBlock, B: CausalBlock> CausalBlock for EitherBlock<A, B> {
    fn block_step(&self, x_bd: Tensor<2>, cache: Self::Cache) -> (Tensor<2>, Self::Cache) {
        match (self, cache) {
            (Self::Left(block), EitherCache::Left(cache)) => {
                let (y_bd, cache) = block.block_step(x_bd, cache);
                (y_bd, EitherCache::Left(cache))
            }
            (Self::Right(block), EitherCache::Right(cache)) => {
                let (y_bd, cache) = block.block_step(x_bd, cache);
                (y_bd, EitherCache::Right(cache))
            }
            _ => panic!("{WRONG_VARIANT}"),
        }
    }

    fn block_forward_packed(
        &self,
        x_bsd: Tensor<3>,
        cache: Self::Cache,
        origin: Self::Cache,
        options: Self::Options,
        reset_bs: Tensor<2, Bool>,
    ) -> (Tensor<3>, Self::Cache) {
        match (self, cache, origin) {
            (Self::Left(block), EitherCache::Left(cache), EitherCache::Left(origin)) => {
                let (y_bsd, cache) = block.block_forward_packed(x_bsd, cache, origin, options.0, reset_bs);
                (y_bsd, EitherCache::Left(cache))
            }
            (Self::Right(block), EitherCache::Right(cache), EitherCache::Right(origin)) => {
                let (y_bsd, cache) = block.block_forward_packed(x_bsd, cache, origin, options.1, reset_bs);
                (y_bsd, EitherCache::Right(cache))
            }
            _ => panic!("{WRONG_VARIANT}"),
        }
    }

    /// The reset alignment of the block of the variant, for its half of
    /// `options`. One block has one variant, so this block combines no
    /// values. [`Layers::reset_align`](crate::modules::Layers::reset_align)
    /// combines the values of the real layers of a stack.
    fn reset_align(&self, options: &Self::Options) -> Option<usize> {
        match self {
            Self::Left(block) => block.reset_align(&options.0),
            Self::Right(block) => block.reset_align(&options.1),
        }
    }
}

/// Config for [`EitherBlock`]: the config of the block of one variant.
///
/// The `#[derive(Config)]` of Burn takes no generics today. So this enum
/// derives the serde traits, and this file writes the other parts by hand, as
/// the derive writes them: the empty [`Config`] impl and
/// [`Display`](core::fmt::Display). The derive writes no `new` for an enum, so
/// this type has none. When the derive takes generics, it replaces them.
///
/// The JSON is externally tagged, for example `{"Left": {...}}`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub enum EitherBlockConfig<CA, CB> {
    /// Build an [`EitherBlock::Left`] from this config.
    Left(CA),
    /// Build an [`EitherBlock::Right`] from this config.
    Right(CB),
}

// The part of `#[derive(Config)]`, written by hand (see `EitherBlockConfig`).
impl<CA: BlockConfig, CB: BlockConfig> Config for EitherBlockConfig<CA, CB> {}

// The part of `#[derive(Config)]`, written by hand (see `EitherBlockConfig`).
impl<CA: BlockConfig, CB: BlockConfig> core::fmt::Display for EitherBlockConfig<CA, CB> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&burn::config::config_to_json(self))
    }
}

/// Each method calls the config of the variant.
impl<CA: BlockConfig, CB: BlockConfig> BlockConfig for EitherBlockConfig<CA, CB> {
    type Block = EitherBlock<CA::Block, CB::Block>;

    fn d_model(&self) -> usize {
        match self {
            Self::Left(config) => config.d_model(),
            Self::Right(config) => config.d_model(),
        }
    }

    /// The block of the config of the variant, in that variant.
    fn init_block(&self, device: &Device) -> Self::Block {
        match self {
            Self::Left(config) => EitherBlock::Left(config.init_block(device)),
            Self::Right(config) => EitherBlock::Right(config.init_block(device)),
        }
    }

    /// The specs of the config of the variant, with no more scope. A scope of
    /// the variant (`.Left.`) cannot separate two `Left` configs of different
    /// sizes. Under nesting, a scope `.Right.` also matches `.Left.Right.`.
    #[cfg(feature = "optim")]
    fn muon_projections(&self) -> Vec<crate::optim::ProjSpec> {
        match self {
            Self::Left(config) => config.muon_projections(),
            Self::Right(config) => config.muon_projections(),
        }
    }
}
