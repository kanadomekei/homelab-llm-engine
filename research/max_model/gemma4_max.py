"""Gemma 4 as MAX's own model library defines it, with some of its parts replaced by ours.

The layers, norms and router are MAX's (Apache 2.0, max.pipelines.architectures.gemma4_modulev3). Ours are the experts (the cache),
the large matrices (the 4-bit product) and the word table. With own_attention (the default) the attention and the memory it reads
are ours too. Same interface as engine.models.gemma4.Gemma4, so the same tests run on both.
"""

import os
from types import SimpleNamespace

import numpy as np
from max import functional as F
from max import tree
from max.driver import Buffer
from max.dtype import DType
from max.graph import BufferType, BufferValue, DeviceRef, TensorType, TensorValue
from max.nn import Module
from max.nn.common_layers.kv_cache import PagedCacheValues, kv_input_values
from max.nn.kv_cache import MultiKVCacheParams
from max.nn.kv_cache.cache_params import BatchCharacteristics, KVCacheAssignments, MHAKVCacheParams
from max.nn.outputs import ReturnHiddenStates, ReturnLogits
from max.pipelines.architectures.gemma4_modulev3.gemma4 import Gemma4TextModel
from max.pipelines.architectures.gemma4_modulev3.layers.attention import Gemma4Attention
from max.pipelines.architectures.gemma4_modulev3.layers.rotary_embedding import ProportionalScalingParams
from max.tensor import Tensor, default_device, default_dtype
from max.tensor.sharding import DeviceMapping, DeviceMesh

from engine.bf16 import round_to_bf16
from engine.cache import WIDTH
from engine.layers import BF, F32, GPU, KERNELS, U8, linear_4, moe_while_copying, positions
from engine.models.gemma4 import Gemma4, attention_core, expert_shapes, kv_shape, layer_matrices, packed

U32, I64 = DType.uint32, DType.int64
PAGE = 128  # tokens in a page of MAX's memory
NEAR, FAR = "sliding_attention", "full_attention"  # MAX's names of the two kinds of layers

# A layer's small weights: MAX's name -> the file's
SMALL = {
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "post_attention_norm.weight",
    "pre_feedforward_layernorm.weight": "ffn_norm.weight",
    "post_feedforward_layernorm_1.weight": "post_ffw_norm_1.weight",
    "moe_block.pre_expert_norm.weight": "pre_ffw_norm_2.weight",
    "post_feedforward_layernorm_2.weight": "post_ffw_norm_2.weight",
    "post_feedforward_layernorm.weight": "post_ffw_norm.weight",
    "moe_block.gate.scale": "ffn_gate_inp.scale",
    "moe_block.gate.gate_score.weight": "ffn_gate_inp.weight",
    "moe_block.gate.per_expert_scale": "ffn_down_exps.scale",
    "layer_scalar": "layer_output_scale.weight",
    "self_attn.q_norm.weight": "attn_q_norm.weight",
    "self_attn.k_norm.weight": "attn_k_norm.weight",
}
# A layer's 4-bit matrices: MAX's name, as replaced below -> ours
LARGE = {
    "self_attn.qkv.weight": "qkv",
    "self_attn.o_proj.weight": "o",
    "mlp.gate_up.weight": "gate_up",
    "mlp.down.weight": "down",
}


# Our operations, as MAX's modules call them. `out` is the type the next part works in.


@F.functional
def product(x: TensorValue, matrix: TensorValue, out):
    return linear_4(x.cast(BF), matrix).cast(out)


@F.functional
def cached_experts(
    x: TensorValue,
    weight: TensorValue,
    index: TensorValue,
    state: BufferValue,
    pool_a: BufferValue,
    pool_b: BufferValue,
    host_a: TensorValue,
    host_b: TensorValue,
    one: TensorValue,
    l,
    c,
    out,
):
    pools, hosts, index = [pool_a, pool_b], [host_a, host_b], index.cast(DType.int32)
    y = moe_while_copying(
        x.cast(BF), weight.cast(F32), index, l, state, pools, hosts, [one] * 2, c, gelu=True
    )
    return y.cast(out)


@F.functional
def own_attention_core(
    qkv: TensorValue, q_norm: TensorValue, k_norm: TensorValue, kv: BufferValue, start: TensorValue, l, c
):
    pos, start = positions(start, qkv.shape[0])
    return attention_core(qkv, q_norm.cast(F32), k_norm.cast(F32), kv, start, pos, c, l)


# The parts put into MAX's model


class Rows(Module):
    """Replaces the word table: the CPU has looked the words up already."""

    def forward(self, x):
        return x


class Linear4(Module):
    """Replaces a Linear: the weight stays in 4 bits."""

    def __init__(self, rows, columns, out):
        super().__init__()
        self.weight = Tensor.zeros(packed(rows, columns), dtype=U8)
        self.out = out

    def forward(self, x):
        return product(x, self.weight, self.out)


class Dense4(Module):
    """Replaces MLP."""

    def __init__(self, old, c, out):
        super().__init__()
        self.gate_up = Linear4(2 * c.dense, c.dim, out)
        self.down = Linear4(c.dim, c.dense, out)
        self.act, self.half = old.activation_function, c.dense

    def forward(self, x):
        gate, up = self.gate_up(x).split([self.half] * 2, axis=-1)
        return self.down(self.act(gate) * up)


class OwnMemory:
    """Our memory of the conversation: every layer's, and where the new tokens start."""

    def __init__(self, layers, start):
        self.layers, self.start = layers, start


class Attention4(Gemma4Attention):
    """MAX's attention with our matrices; given an `OwnMemory`, all of it is ours. Made from a finished Gemma4Attention."""

    def replace(self, l, c, out, own):
        self.l, self.c = l, c
        self.parts = [self.q_weight_dim] + [self.kv_weight_dim] * (2 if self._has_v_proj else 1)
        self.qkv = Linear4(sum(self.parts), c.dim, BF)
        self.o_proj = Linear4(c.dim, self.q_weight_dim, out)
        del self.q_proj, self.k_proj
        if self._has_v_proj:
            del self.v_proj
        if not own:  # MAX's attention works in bfloat16
            self.q_norm.weight = Tensor.ones([self.head_dim], dtype=BF)
            self.k_norm.weight = Tensor.ones([self.head_dim], dtype=BF)

    def forward(self, x, kv, *, input_row_offsets):
        if not isinstance(kv, OwnMemory):
            return super().forward(x.cast(BF), kv, input_row_offsets=input_row_offsets)
        norms = self.q_norm.weight, self.k_norm.weight
        return self.o_proj(
            own_attention_core(self.qkv(x), *norms, kv.layers[self.l], kv.start, self.l, self.c)
        )

    def _project_qkv(self, x):
        parts = self.qkv(x).split(self.parts, axis=-1)
        return parts[0], parts[1], parts[-1]


class Experts(Module):
    """Replaces Gemma4MoE: its router and norm, our cache."""

    def __init__(self, old, l, c, places, out):
        """`places[l]` is this layer's cache in the graph; Whole fills it in before the layers run."""
        super().__init__()
        self.gate, self.pre_expert_norm = old.gate, old.pre_expert_norm
        self.place = lambda: places[l]
        self.l, self.c, self.out = l, c, out

    def forward(self, x):
        index, weight = self.gate(x)
        return cached_experts(self.pre_expert_norm(x), weight, index, *self.place(), self.l, self.c, self.out)


class Whole(Module):
    """MAX's model with every memory it needs as an input. Returns the logits and the likeliest token."""

    def __init__(self, model, kv, mesh, places, between):
        super().__init__()
        self.model, self.between = model, between
        self.outside = lambda: (
            kv,
            mesh,
            places,
        )  # hidden from Module, which looks for weights in its attributes

    def memories(self, rest):
        """Takes the memory of the conversation from the front of the inputs: (near layers', far layers'), the other inputs."""
        kv, mesh, _ = self.outside()
        if kv is None:
            n = 1 + len(self.model.layers)
            return [OwnMemory(rest[1:n], rest[0])] * 2, rest[n:]
        n = len(kv.flattened_kv_inputs())
        children = kv.unflatten_basic_kv_tree(iter(kv_input_values(rest[:n])))
        return [PagedCacheValues.from_upstream(k, DeviceMapping.replicated(mesh)) for k in children], rest[n:]

    def forward(self, rows, offsets, *rest):
        caches, (state, one, *rest) = self.memories(rest)
        *_, places = self.outside()
        for l in range(len(self.model.layers)):
            places[l] = state, *rest[4 * l : 4 * l + 4], one
        (logits,) = self.model(rows.cast(self.between), *caches, None, offsets, None, None)
        return logits, F.argmax(logits, axis=-1).reshape([1])


def memory_shape(c):
    """How MAX keeps the conversation: one part for each kind of layer."""

    def part(near):
        l = c.near.index(near)
        return MHAKVCacheParams(
            dtype=BF,
            head_dim=c.head_dim[l],
            num_layers=c.near[: c.layers].count(near),
            devices=[GPU],
            n_kv_heads=c.kv_heads[l],
            page_size=PAGE,
            window_size=c.window if near else None,
        )

    return MultiKVCacheParams.from_params({NEAR: part(True), FAR: part(False)})


def max_config(c, max_len, kv):
    """The sizes from the GGUF file under the names MAX's model reads."""
    near, far = c.near.index(True), c.near.index(False)
    text = SimpleNamespace(
        quant_config=None,
        hidden_size=c.dim,
        num_attention_heads=c.heads,
        sliding_window_rope_theta=c.theta[True],
        global_rope_theta=c.theta[False],
        max_position_embeddings=max_len,
        head_dim=c.head_dim[near],
        global_head_dim=c.head_dim[far],
        global_rope_scaling=ProportionalScalingParams(0.25),
        vocab_size=c.vocab,
        rms_norm_eps=c.eps,
        final_logit_softcapping=c.cap,
        num_hidden_layers=c.layers,
        layer_types=[NEAR if s else FAR for s in c.near[: c.layers]],
        enable_moe_block=True,
        num_experts=c.experts,
        top_k_experts=c.k,
        moe_intermediate_size=c.ffn,
        hidden_activation="gelu_tanh",
        intermediate_size=c.dense,
        num_key_value_heads=c.kv_heads[near],
        num_global_key_value_heads=c.kv_heads[far],
        attention_k_eq_v=True,
        sliding_window=c.window,
        return_logits=ReturnLogits.LAST_TOKEN,
        return_hidden_states=ReturnHiddenStates.NONE,
    )
    return SimpleNamespace(
        text_config=text, dtype=BF, unquantized_dtype=BF, tie_word_embeddings=False, kv_params=kv
    )


def max_model(c, max_len, dev, kv, own_attention, between):
    """MAX's model with the parts replaced. `between` is the type of the values that go from layer to layer."""
    mesh, places = DeviceMesh((dev,), (1,), ("tp",)), {}
    with F.lazy(), default_dtype(between), default_device(mesh):
        m = Gemma4TextModel(max_config(c, max_len, kv), mesh)
        m.embed_tokens, m.lm_head = Rows(), Linear4(c.vocab, c.dim, F32)
        for l, layer in enumerate(m.layers):
            layer.self_attn.__class__ = Attention4
            layer.self_attn.replace(l, c, between, own_attention)
            layer.mlp = Dense4(layer.mlp, c, between)
            layer.moe_block = Experts(layer.moe_block, l, c, places, between)
        return Whole(m, None if own_attention else kv, mesh, places, between)


class Gemma4Max(Gemma4):
    def __init__(self, *args, own_attention=os.environ.get("ATTENTION") != "max", between=F32, **more):
        """As Gemma4. `between`: the type of the values that go from layer to layer, bfloat16 or float32."""
        self.own, self.between = own_attention, between
        self.records = {}  # the length a recording allows for -> its buffers and outputs
        super().__init__(*args, **more)

    def compile(self, trace):
        assert not trace, "only our own graph can trace"
        self.kv = memory_shape(self.c)
        whole = max_model(self.c, self.max_len, self.dev, self.kv, self.own, self.between)
        weights, wanted = self.weights(), {n: p.dtype for n, p in whole.parameters}
        assert not wanted.keys() ^ weights.keys(), sorted(wanted.keys() ^ weights.keys())[:20]
        weights = {
            k: Buffer.from_numpy(round_to_bf16(v)).view(BF, v.shape)
            if wanted[k] == BF
            else Buffer.from_numpy(np.ascontiguousarray(v))
            for k, v in weights.items()
        }
        compiled = whole.compile(
            *self.types(), weights=weights, session=self.session, custom_extensions=KERNELS
        )
        self.model = compiled.engine_model

    def types(self):
        """The graph's inputs, in the order Whole takes them."""
        c = self.c
        if self.own:
            kvs = (BufferType(BF, kv_shape(c, l, self.max_len), GPU) for l in range(c.layers))
            memory = [TensorType(I64, [1], GPU), *kvs]
        else:
            memory = self.kv.flattened_kv_inputs()
        experts = [
            *(BufferType(U8, [self.slots, *s], GPU) for s in expert_shapes(c)),
            *(TensorType(U8, [c.experts, *s], DeviceRef.CPU()) for s in expert_shapes(c)),
        ]
        return [
            TensorType(F32, ["tokens", c.dim], GPU),
            TensorType(U32, [2], GPU),
            *memory,
            BufferType(DType.int32, [c.layers, WIDTH], GPU),
            TensorType(F32, [1, 1], GPU),
            *experts * c.layers,
        ]

    def weights(self):
        """Everything but the experts and the word table, under MAX's names."""
        f = self.file
        out = {
            "model.norm.weight": f.floats("output_norm.weight"),
            "model.lm_head.weight": self.matrix("token_embd.weight"),
        }
        for l in range(self.c.layers):
            name, matrices = f"model.layers.{l}.", layer_matrices(self.c, l)
            out |= {name + k: f.floats(f"blk.{l}.{n}") for k, n in SMALL.items()}
            out |= {name + k: self.matrix(*matrices[n]) for k, n in LARGE.items()}
        return out

    def load_weights(self, hosts):
        """The other weights are in the compiled model already."""
        self.inputs, self.pools = [self.state, self.put(np.ones((1, 1), np.float32))], []
        for l in range(self.c.layers):
            pool, host = self.experts(l, hosts)
            self.inputs += [*pool, *host]
        if self.own:
            self.inputs = [*(self.new_kv(l) for l in range(self.c.layers)), *self.inputs]
        else:
            pages = self.max_len // PAGE
            self.pages = {k: p.allocate_buffers(pages)[0] for k, p in self.kv.children.items()}
            self.table = self.put(np.arange(pages, dtype=np.uint32)[None])

    def position(self, start, n, bound):
        """The inputs that say where the `n` new tokens start: the one that changes from token to token, and all of them.

        `bound` is the most tokens that recorded work must allow for. MAX's attention needs it, ours does not.
        """
        if self.own:
            at = self.put(np.array([start], np.int64))
            return at, [at]
        at = self.put(np.array([start], np.uint32))
        cpu = lambda v: Buffer.from_numpy(np.array(v, np.uint32))
        inputs = []
        for k, part in self.kv.children.items():
            pages, batch = self.pages[k], BatchCharacteristics(1, n, bound)
            a = KVCacheAssignments(
                [at], [{pages.leaf_id: self.table}], cpu([n]), cpu([bound]), batch, cpu([0] * 7)
            )
            inputs.append(part.build_runtime_inputs([a], [pages]))
        return at, tree.leaves(inputs)  # a list: a dictionary's leaves come in another order

    def step(self, ids, start):
        """Our attention reads the position in GPU memory, so one recording fits every length. MAX's work depends on the length, so it is recorded again every 256 tokens."""
        n = len(ids)
        assert 0 < n <= self.chunk and start + n <= self.max_len
        rows, offsets = self.feed(ids), self.put(np.array([0, n], np.uint32))
        if n > 1 or not self.replays:
            _, where = self.position(start, n, start + n)
            return self.model.execute(rows.to(self.dev), offsets, *where, *self.inputs)
        bound = self.max_len if self.own else min(self.max_len, -(-(start + 1) // 256) * 256)
        if bound in self.records:
            mine, at, _ = self.records[bound]
            mine[0].inplace_copy_from(rows)
            at.inplace_copy_from(Buffer.from_numpy(np.array([start], np.int64 if self.own else np.uint32)))
        else:
            at, where = self.position(start, 1, bound)
            mine = [rows.to(self.dev), offsets, *where]
            self.records[bound] = mine, at, self.model.capture(bound, *mine, *self.inputs)
        self.model.replay(bound, *mine, *self.inputs)
        return self.records[bound][2]
