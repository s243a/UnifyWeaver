"""layers_spec.pl in JAX: two stacked routing blocks. See that file."""
import jax
import jax.numpy as jnp
from jax.scipy.special import erf

from model import gram_margin, query_kl

ROUTE_TEMPERATURE = 0.1
RMS_EPS, LAYER_EPS, CLIP_EPS = 1.0e-6, 1.0e-5, 1.0e-6


def _unit(x):
    return x / jnp.linalg.norm(x, axis=-1, keepdims=True)


def _route(x, keys, k):
    cos = _unit(x) @ _unit(keys).T
    top_cos, idx = jax.lax.top_k(cos, k)
    return top_cos / ROUTE_TEMPERATURE, idx


def gelu(x):
    return x * (1.0 + erf(x / jnp.sqrt(2.0))) / 2.0


def silu(x):
    return x / (1.0 + jnp.exp(-x))


def rms_norm(x, gain):
    return x / jnp.sqrt(jnp.mean(x * x, -1, keepdims=True) + RMS_EPS) * gain


def layer_norm(x, gain, bias):
    mean = jnp.mean(x, -1, keepdims=True)
    var = jnp.mean((x - mean) ** 2, -1, keepdims=True)
    return (x - mean) / jnp.sqrt(var + LAYER_EPS) * gain + bias


def block1(p, x0, k):
    z, idx = _route(x0, p["key1"], k)
    w = jax.nn.softmax(z, axis=-1)
    u = jnp.einsum("bk,bkd->bd", w, p["val1"][idx])
    m = _unit(x0 + p["mix1"] * u)
    n = rms_norm(m, p["gain1"])
    h = gelu(n @ p["w1a"].T + p["b1a"])
    return m + h @ p["w1b"].T + p["b1b"], p["key1"][idx]


def block2(p, x1, k):
    z0, idx = _route(x1, p["key2"], k)
    z = z0 + p["gate_bias2"][idx]
    w = jax.nn.sigmoid(z)
    u = jnp.einsum("bk,bkd->bd", w, p["val2"][idx])
    m = _unit(x1 + p["mix2"] * u)
    n = layer_norm(m, p["gain2"], p["bias2"])
    h = silu(n @ p["wg2"].T) * (n @ p["wl2"].T)
    return m + h @ p["wo2"].T, z


def forward(p, q, title, k):
    x1, keys = block1(p, q, k)
    x2, z = block2(p, x1, k)
    cos = _unit(x2) @ title.T
    logits = p["w_embed"] * jnp.log(jnp.maximum(CLIP_EPS, (1.0 + cos) / 2.0))
    key_overlap = gram_margin(keys, 0.9)
    gate_margin = jnp.sum(jnp.maximum(0.0, jnp.abs(z) - 4.0) ** 2, axis=-1)
    return logits, key_overlap, gate_margin


def loss(p, q, hops, title, k, tau, lam_key, lam_gate):
    logits, key_overlap, gate_margin = forward(p, q, title, k)
    return (jnp.mean(query_kl(logits, hops, tau))
            + lam_key * jnp.mean(key_overlap) + lam_gate * jnp.mean(gate_margin))
