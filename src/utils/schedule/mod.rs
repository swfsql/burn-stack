//! # Layer schedules: virtual layer → real layer
//!
//! A [`Layers`](crate::modules::Layers) stack can run `n_virtual_layers`
//! virtual layers over only `n_real_layers` real layers (e.g. 48 virtual
//! layers over 12 real layers). Each virtual layer keeps its own cache, and
//! shares the tied parameters of its real layer. A layer schedule
//! ([`Schedule`]) maps the index of a virtual layer to the index of the real
//! layer that it runs. A bidirectional stack uses the same layer schedule:
//! each virtual layer runs both passes of its bidirectional block.
//!
//! Each variant has a worked example of its virtual→real map.
//!
//! A [`GradHorizon`] sits on top of that map. It says which of the virtual
//! layers back-propagate. It counts them **for each real layer**, so that no
//! real layer stays untrained, however a layer schedule spreads it.
//!
//! [`Applications`] reads the map the other way (which application of its
//! real layer each virtual layer is), for the parameters that a layer unties.

/// The layer schedule of a layer stack: the map from the index of each
/// virtual layer to the index of its real layer.
#[derive(Default, Debug, Clone, serde::Serialize, serde::Deserialize)]
pub enum Schedule {
    /// Runs the real layers in order, and starts again at real layer 0 after
    /// the last one.
    ///
    /// # Example
    /// - virtual len = 8, real len = 3:\
    ///   `  →    →    →      →    →    →      →    →       `\
    ///   `(0⇒0, 1⇒1, 2⇒2), (3⇒0, 4⇒1, 5⇒2), (6⇒0, 7⇒1, ...)`
    #[default]
    Cyclic,
    /// Stretches the real layers over the virtual layers: each group of
    /// consecutive virtual layers runs one real layer, in order.
    ///
    /// # Example
    /// - virtual len = 8, real len = 3:\
    ///   `  →    →    →      →    →    →      →    →       `\
    ///   `(0⇒0, 1⇒0, 2⇒0), (3⇒1, 4⇒1, 5⇒1), (6⇒2, 7⇒2, ...)`
    Stretched,
    /// Takes the real layer of each virtual layer from the index vector.
    ///
    /// The vector holds one index for each virtual layer, and each index is
    /// less than the real layer count. The build of a stack
    /// ([`LayersBuilder::init`](crate::modules::LayersBuilder::init)) panics
    /// if not.
    ///
    /// A real layer that the vector does not reach stays legal. The build
    /// still makes it, once. No virtual layer runs it, so its weights get no
    /// gradient. It still counts in
    /// [`Layers::reset_align`](crate::modules::Layers::reset_align), so a block
    /// that takes no packed rows refuses them for the whole stack.
    ///
    /// # Example
    /// - virtual len = 8, real len = 3, custom = `[0, 1, 2, 2, 1, 0, 0, 0]`:\
    ///   `  →    →    →    →    →    →    →    →       `\
    ///   `(0⇒0, 1⇒1, 2⇒2, 3⇒2, 4⇒1, 5⇒0, 6⇒0, 7⇒0, ...)`
    Custom(Vec<usize>),
}

impl Schedule {
    /// Map `virtual_idx` (in `0..virtual_len`) to a real layer index in
    /// `0..real_len` according to this layer schedule.
    pub fn real_idx(&self, virtual_idx: usize, virtual_len: usize, real_len: usize) -> usize {
        match self {
            Schedule::Cyclic => virtual_idx % real_len,
            Schedule::Stretched => (virtual_idx * real_len) / virtual_len,
            Schedule::Custom(map) => *map.get(virtual_idx).unwrap(),
        }
    }

    /// Panic unless this layer schedule fits a stack of `virtual_len` virtual
    /// layers over `real_len` real layers. A [`Self::Custom`] vector needs one
    /// index for each virtual layer, and each index must be less than
    /// `real_len`. The other variants fit each stack.
    pub(crate) fn assert_fits(&self, virtual_len: usize, real_len: usize) {
        let Schedule::Custom(map) = self else {
            return;
        };
        assert_eq!(
            map.len(),
            virtual_len,
            "Schedule::Custom has {} entries, but the stack has {virtual_len} virtual layers. \
             Give one real layer index for each virtual layer.",
            map.len(),
        );
        if let Some((virtual_idx, real)) = map.iter().enumerate().find(|(_, real)| **real >= real_len) {
            panic!(
                "Schedule::Custom maps virtual layer {virtual_idx} to real layer {real}, but the stack \
                 has {real_len} real layers. Each index must be less than {real_len}.",
            );
        }
    }

    /// The [`Applications`] of this layer schedule over `virtual_len` virtual
    /// layers.
    pub fn applications(&self, virtual_len: usize, real_len: usize) -> Applications {
        Applications::new(
            (0..virtual_len).map(|i| self.real_idx(i, virtual_len, real_len)),
            real_len,
        )
    }
}

/// Which **application** of its real layer each virtual layer is. This is the
/// virtual→real map read the other way: it counts how often the virtual
/// layers below already ran the same real layer. It indexes an untied
/// parameter (see [`crate::utils::untied`]). [`GradHorizon::Depth`] counts
/// the same thing from the top.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Applications {
    /// Per virtual layer: how many virtual layers below it share its real layer.
    pub index: Vec<usize>,
    /// Per real layer: its number of applications. At least one, because a
    /// real layer that the layer schedule never reaches is still built.
    pub count: Vec<usize>,
}

impl Applications {
    /// From the real index of each virtual layer, bottom-up.
    pub fn new(real_of: impl IntoIterator<Item = usize>, real_len: usize) -> Self {
        let mut count = vec![0; real_len];
        let index = real_of
            .into_iter()
            .map(|real| {
                count[real] += 1;
                count[real] - 1
            })
            .collect();
        for c in &mut count {
            *c = (*c).max(1);
        }
        Self { index, count }
    }
}

/// Which (virtual) layers of a stack build an autodiff graph: the type of
/// [`Layers::grad_horizon`](crate::modules::Layers::grad_horizon).
///
/// The other layers run on the inner (non-autodiff) backend, and retain no
/// activation. A horizon is a **mask**, not one cut. The stack runs each
/// untracked span of the mask on the inner backend, and lifts back at the cut
/// that ends it. A mask can hold any number of untracked spans.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum GradHorizon {
    /// Back-propagate the last `K` applications of **every real layer**.
    ///
    /// `K` counts for each *real layer*, not for the stack. So every real
    /// layer keeps a tracked application, whatever the layer schedule does
    /// with it. This is the point: a plain suffix of `K` virtual layers
    /// reaches every real layer only under [`Schedule::Cyclic`]. It would
    /// leave every [`Schedule::Stretched`] real layer except the topmost with
    /// no gradient.
    ///
    /// # Example
    /// - virtual len = 8, real len = 3, `Depth(1)` (`T` = tracked):
    ///   - [`Schedule::Cyclic`] (`0 1 2 0 1 2 0 1`): `. . . . . T T T`, a
    ///     single cut, at `virtual_len - K·real_len` on an even stack.
    ///   - [`Schedule::Stretched`] (`0 0 0 1 1 1 2 2`): `. . T . . T . T`, one
    ///     cut **for each real layer**, at the tail of each run.
    ///
    /// A stack **without** virtual layers applies each real layer once, so
    /// any `K >= 1` tracks all of it. [`Self::last`] states the suffix mask
    /// for that case. [`Schedule::Custom`] has no canonical run to take a tail
    /// of, so it takes a [`Self::Mask`] instead (`Depth` panics on it).
    Depth(usize),
    /// Explicit mask with one flag for each virtual layer, `true` =
    /// back-propagated. Its length must be the virtual-layer count of the
    /// stack.
    Mask(Vec<bool>),
}

impl GradHorizon {
    /// A [`Self::Mask`] that tracks the **last `k`** of `virtual_len` layers:
    /// the single-cut suffix horizon, written out. It is what [`Self::Depth`]
    /// gives under [`Schedule::Cyclic`] with `k = K·real_len`. It is also the
    /// natural horizon to cut a stack without virtual layers (`Depth` cannot
    /// cut it).
    pub fn last(k: usize, virtual_len: usize) -> Self {
        GradHorizon::Mask((0..virtual_len).map(|i| i + k >= virtual_len).collect())
    }

    /// Resolve to one `tracked` flag per virtual layer. `schedule` is the
    /// layer schedule of the stack, `None` when it runs no virtual layers
    /// (each real layer applied once, `virtual_len == real_len`).
    ///
    /// # Panics
    /// A [`Self::Mask`] of the wrong length, or a [`Self::Depth`] against a
    /// [`Schedule::Custom`].
    pub fn tracked(
        &self,
        schedule: Option<&Schedule>,
        virtual_len: usize,
        real_len: usize,
    ) -> Vec<bool> {
        match self {
            GradHorizon::Mask(mask) => {
                assert_eq!(
                    mask.len(),
                    virtual_len,
                    "GradHorizon::Mask needs one flag per virtual layer",
                );
                mask.clone()
            }
            GradHorizon::Depth(k) => {
                assert!(
                    !matches!(schedule, Some(Schedule::Custom(_))),
                    "GradHorizon::Depth is undefined for Schedule::Custom: a hand-written \
                     virtual→real map has no canonical run to take the last K applications \
                     of. State the cuts with GradHorizon::Mask.",
                );
                // Walk the stack downwards, and keep the `k` topmost
                // applications of each real layer: one contiguous suffix under
                // `Cyclic`, one tail per run under `Stretched`.
                let mut tracked = vec![false; virtual_len];
                let mut kept = vec![0usize; real_len];
                for i in (0..virtual_len).rev() {
                    let real = schedule.map_or(i, |s| s.real_idx(i, virtual_len, real_len));
                    if kept[real] < *k {
                        kept[real] += 1;
                        tracked[i] = true;
                    }
                }
                tracked
            }
        }
    }
}

#[cfg(test)]
mod tests;
