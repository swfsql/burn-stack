# burn-stack

Block-agnostic containers for sequence models on Burn: layers, layer stacks,
networks and caches, with the training helpers around them.

A source can use another word for a term here, or use one of our words with another
meaning. These docs map the words of the sources to our terms:

- The H-Net and Multi-Gate Residuals papers:
  [`docs/source-terms.md`](docs/source-terms.md).
- The Mamba papers, the Mamba blog, the official code and mamba3-minimal:
  [`../burn-mamba/docs/source-terms.md`](../burn-mamba/docs/source-terms.md).

## Language

### Sequences

**Sequence**:
An ordered list of tokens that a model takes as one input. The length of a
sequence is a count of tokens.

**Token**:
One element of a sequence.

**Position**:
One place on the time axis of a row. A position holds a token or padding.
_Avoid_: row (for a place on the time axis)

**Chunk**:
A contiguous part of a sequence that a block or an H-Net takes as one unit. A
chunked scan uses chunks of one fixed length. The router of an H-Net sets the
length of each chunk.

**Chunk start**:
The first position of a chunk.
_Avoid_: chunk boundary, boundary

**Chunk end**:
The last position of a chunk.
_Avoid_: chunk boundary, boundary

**Group**:
A set of positions that an H-Net pools into one token for its inner H-Net.
The positions of a group need not be contiguous.
_Avoid_: chunk (for a non-contiguous set of positions)

### Blocks and layers

**Block**:
The part of a layer that mixes information across the tokens of a sequence.
_Avoid_: mixer, mixer core, SSM core, core block

**Family**:
One implementation of a block, with its config and its caches.
_Avoid_: variant, version, generation, mixer

**Family crate**:
A crate that gives one or more families to burn-stack. burn-mamba is one.
_Avoid_: sibling, consumer (for a crate that gives families)

**Softmax attention**:
A family whose block mixes the positions of a sequence by a softmax over
query-key scores. Linear attention and sparse attention are other families.
At each position, it reads a set of positions all at once, with no order among
them. So it has no direction (it is omni-directional), whatever its mask.
_Avoid_: attention (alone), MHA, transformer block

**Causal block**:
A block whose output at a position reads only that position and the positions
before it. It has a step.
_Avoid_: unidirectional block, autoregressive block

**Block contract**:
A property that a block must have, so that each container applies to it
unchanged. A causal block has more block contracts than a block. For example,
the forward of a causal block gives the same outputs as the step unrolled.
_Avoid_: what a family owes, trait contract

**Layer**:
A Pre-LN norm around one block, with an optional feed-forward part. The layer
stack combines its output with its input.

**Feed-forward**:
The optional second part of a layer, after its block: a gated MLP with its own
Pre-LN and its own residual.
_Avoid_: MLP block, SwiGLU block

**Real layer**:
One set of layer weights.
_Avoid_: weight set

**Virtual layer**:
One pass of a layer stack. Each virtual layer runs one real layer.

**Application**:
One run of a real layer, counted for each real layer. A real layer has one
application for each virtual layer that runs it.

**Layer stack**:
The virtual layers of a network, in order, over a set of real layers.

**Layer schedule**:
The map from each virtual layer of a layer stack to the real layer that it
runs.
_Avoid_: schedule (alone)

**Tied parameter**:
A parameter that all applications of its real layer share.

**Untied parameter**:
A parameter that a real layer holds once for each of its applications.
_Avoid_: unshared parameter, per-layer parameter

**Network**:
A layer stack with an input map in front and an output map behind. A vocab
network maps token ids. A latent network maps vectors.

**Cache**:
Everything that a block keeps for one row from one call to the next. The KV
cache of a softmax attention block is one part of its cache.
_Avoid_: memory

**Fresh cache**:
The cache of a block at the start of a sequence. It holds nothing that a call
accumulated. It can hold fixed values, for example the rotary table of a softmax
attention block.
_Avoid_: zero cache

**Cache traversal**:
The pairwise visit of the tensors of two caches of the same structure, for one
block or for a layer stack. It is the only list of the tensors of its cache
type.
_Avoid_: field list, visitor

### Calls

**Forward**:
The parallel call that processes many tokens of each row.

**Step**:
The recurrent call that processes one token of each row.
_Avoid_: step (alone, for one recurrence step or for one training step)

**Prime**:
A step with no user token. It emits the class markers that wait for the next
token.

**Prefill**:
A forward that only fills the cache from a prompt.

**Decode**:
Generation by repeated steps.

**Window**:
The part of a sequence that one forward takes. The cache carries the state
from one window to the next.
_Avoid_: chunk (for a window)

**Training step**:
The forward, the backward and the optimizer update of one batch (one window,
in an LM run).
_Avoid_: optimizer step

**Extra loss**:
A loss of the forward of a training step that the backward adds to the main
loss. The metrics do not report it. Example: the ratio loss of an H-Net.
_Avoid_: auxiliary loss

**Extra pass**:
A forward and a backward on a batch of its own, after the backward of a
training step. Its gradients add to the gradients of that training step.
Example: the contrast of `tiny-stories`.
_Avoid_: auxiliary loss, second backward

**Captured step**:
A call of a fixed shape that the backend records once and then replays as one
dispatch. The call is a step, a forward or a training step.
_Avoid_: graph (alone), CUDA graph

**Replay**:
One run of a captured step.

**Recording**:
What the backend records for a captured step. Each replay runs the recording.
_Avoid_: graph (alone)

### Custom backward

**Recompute node**:
One autodiff node that covers both outputs of an op with a custom backward. It
holds the inputs of the op, not the intermediates of its forward.
_Avoid_: combined grad

### Class markers

**Class marker**:
A learnable embedding that the containers insert into a sequence.
_Avoid_: CLS, special token, register token

**Class token**:
A class marker that a network inserts. It is a point in the raw input space of
the network.

**Class latent**:
A class marker that a layer stack inserts. It is a point in the `d_model`
space.

**Marker level**:
A container that inserts class markers: a network or a layer stack. Each marker
level has its own cursor.

**Cursor**:
The count of the output positions of a marker level that the earlier calls
already emitted.

**Length hint**:
The length of the whole sequence that a call is part of. The `Middle` and
`End` markers need it.

### Batches

**Row**:
One sequence of a batch (one index of the batch axis).
_Avoid_: slot

**Padding**:
The positions at the end of a row that hold no token.
_Avoid_: padded row, real row, pad row (for a position)

**Slot**:
One entry of a buffer that has a fixed size. Examples: a token position that a
packed row reserves for a class latent, or one entry of a FIFO in a cache.
_Avoid_: row (for one sequence of a batch), bucket

**Bucket**:
One batch length of a length-bucketed dataloader. All batches of a bucket have
the same shape.
_Avoid_: slot

### Packing

**Packed row**:
A row that holds several sequences, one after another.

**Segment**:
One sequence in a packed row.
_Avoid_: document, story, episode

**Reset**:
The mark on the first token of a segment.
_Avoid_: restart

**Origin**:
The cache that each segment of a packed call starts from. A container gives the
fresh cache when the caller gives none.
_Avoid_: initial cache

**Reset alignment**:
The spacing, in tokens, of the positions where a block accepts a reset.

### Residuals

**Residual scheme**:
How a layer stack combines the output of each layer with its input: the
standard additive skip, or Multi-Gate Residuals.

**Residual stream**:
A vector at each position that a layer stack passes from one layer to the
next. A standard stack has one. Multi-Gate Residuals keep several.
_Avoid_: lane, depth-stream

**Residual join**:
The rule of a residual scheme at one layer. From the residual streams and the
output of the layer, it gives the new residual streams and the input of the
next layer.
_Avoid_: transition

**Carry path**:
The part of a residual join that passes each residual stream to the next
layer. In the standard scheme, it is the skip. Under Multi-Gate Residuals, it
is the `1 − β` share of each stream.

**Multi-Gate Residuals (MGR)**:
The residual scheme that keeps several residual streams between layers and
mixes them with gates.

**β gate**:
The gate of one residual stream in Multi-Gate Residuals. It sets how far that
stream moves towards the output of a layer.
_Avoid_: mixer

### Bidirectional blocks

**Bidirectional block**:
A block that runs the blocks of one family over the same sequence in two
passes, a straight pass and a reversed pass. It merges their outputs. It is
not a causal block.
_Avoid_: bidirectional pair, bidirectional layer

**Either block**:
A block that holds one block of one of two block types. Its variant selects
the type.

**Inner block**:
A block that a bidirectional block runs in a pass. Each pass has its own inner
block, or both passes share one.

**Bidirectional stack**:
A layer stack of bidirectional blocks.

**Straight pass**:
The pass of a bidirectional block that reads the sequence in order.
_Avoid_: forward (for a direction)

**Reversed pass**:
The pass of a bidirectional block that reads the sequence in reverse order.
_Avoid_: backward (for a direction)

### Gradient horizon

**Gradient horizon**:
The virtual layers of a layer stack that back-propagate.
_Avoid_: truncated BPTT

**Tracked layer**:
A virtual layer inside the gradient horizon.

**Untracked layer**:
A virtual layer outside the gradient horizon. It runs with no gradient.

**Untracked span**:
A run of consecutive untracked layers.
_Avoid_: segment, untracked segment

**Cut**:
The place where an untracked span ends and the graph starts again.
_Avoid_: boundary

**Backend hop**:
The move of the tensors that cross either end of an untracked span to the
other backend. They move to the inner backend where the span starts, and to
the autodiff backend at its cut.
_Avoid_: horizon hop

**Straight-through carry**:
What enters an untracked span, added back at its cut. It has the value zero
and the gradient of the carry path of the residual scheme.
_Avoid_: carry (alone)

### Optimizer

**Fused projection**:
One linear weight that holds several independent linear maps side by side.
_Avoid_: fused weight

**Sub-projection**:
One of the independent linear maps in a fused projection.
_Avoid_: segment, column block

**Muon plan**:
The allowlist of the weights and sub-projections that Muon updates.

**Fallback optimizer**:
The optimizer of each parameter that the Muon plan does not name: AdamW or
plain SGD.

**Optimizer update**:
The part of a training step that applies the gradients to the weights.

**LR schedule**:
The map from the count of training steps to the learning rate.
_Avoid_: schedule (alone)

**I/O weight**:
A weight at the input or the output of a network. Examples: the embedding, the
LM head, the input and output projections, and the class marker tables.
_Avoid_: boundary weight

### H-Net

**H-Net**:
A model that runs layer stacks at several resolutions. Each stage passes one
token to its inner H-Net for each chunk or group.

**Stage**:
An encoder, a router and an optional decoder around an inner H-Net.
_Avoid_: level

**Encoder**:
The layer stack of a stage before its inner H-Net.
_Avoid_: encoder network

**Decoder**:
The layer stack of a stage after its inner H-Net.
_Avoid_: decoder network

**Router**:
The part of a stage that decides each chunk start, each chunk end or each
group.

**Kept position**:
The position of a chunk whose encoder output enters the inner H-Net.
_Avoid_: kept byte, selected token

**Main stack**:
The innermost layer stack of an H-Net. It runs on the most compressed
sequence.
_Avoid_: main network

**Inner H-Net**:
What a stage runs on its chunks: the later stages and the main stack. An H-Net
with no stage is its main stack alone.
_Avoid_: inner network

**Start embedding**:
A learnable embedding that a vocab network over an H-Net puts in front of a
new sequence. It is not a class marker: it only opens a sequence, and the
output at the last start embedding predicts the first token.
_Avoid_: start row, start token
