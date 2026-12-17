"""The top-k mixing-layer student and its loss, in JAX.

This is the layer in docs/proposals/EMBEDDING_STUDENT_PREDICATES_PROPOSAL.md
("A top-k attention layer with its own keys and values"). The same model
is written as Prolog rules in sweep_spec.pl, and check_parity.py compares
the two on a small fixture.

Parameters (a dict):
  w_embed  scalar, >= 0     strength of the cosine expert
  mix      scalar           weight of the attended value; starts at 0
  key      [M, D]           head keys; start at unit-length centroids
  val      [M, D]           head values, unit-length rows; start at the keys
  log_attend_t  scalar, optional   log of the routing temperature. When
                            present it is trained and replaces the fixed
                            attend_temperature argument.
"""
import jax
import jax.numpy as jnp

ATTEND_TEMPERATURE = 0.1     # attend(V, Keys, 0.1, Ws); the default below
ATTEND_T_MIN, ATTEND_T_MAX = 0.01, 1.0   # bounds of a learned routing temperature
CLIP_EPS = 1.0e-6            # clip_log/2


def _unit(x):
    return x / jnp.linalg.norm(x, axis=-1, keepdims=True)


def select_heads(params, q, k):
    """Top-k heads by cosine(query, key). Ties go to the lower index."""
    cos = q @ _unit(params["key"]).T                       # [B, M]
    top_cos, idx = jax.lax.top_k(cos, k)                   # [B, k]
    return top_cos, idx


def query_vec(params, q, k, attend_temperature=ATTEND_TEMPERATURE):
    """Frozen query vector plus mix * (attended head values)."""
    top_cos, idx = select_heads(params, q, k)
    if "log_attend_t" in params:
        attend_temperature = jnp.exp(params["log_attend_t"])
    w = jax.nn.softmax(top_cos / attend_temperature, axis=-1)
    attended = jnp.einsum("bk,bkd->bd", w, params["val"][idx])
    return q + params["mix"] * attended, idx


def logits(params, q, title, k, attend_temperature=ATTEND_TEMPERATURE):
    """Student logits [B, F]; k == 0 is the frozen baseline."""
    vq = q if k == 0 else query_vec(params, q, k, attend_temperature)[0]
    cos = _unit(vq) @ title.T                              # title rows are unit
    return params["w_embed"] * jnp.log(jnp.maximum(CLIP_EPS, (1.0 + cos) / 2.0))


def query_kl(student_logits, hops, tau):
    """KL(teacher || student) per query, teacher logit = -hops."""
    lt = jax.nn.log_softmax(-hops / tau, axis=-1)
    ls = jax.nn.log_softmax(student_logits / tau, axis=-1)
    return jnp.sum(jnp.exp(lt) * (lt - ls), axis=-1)


def true_rank(student_logits, g):
    """Rank of folder g, 1 = first. Order: score descending, ties by index.

    This is the order argmax uses, so rank 1 agrees with the top-1 pick.
    Folders with identical titles have identical scores, so ties do occur.
    """
    own = jnp.take_along_axis(student_logits, g[:, None], 1)
    index = jnp.arange(student_logits.shape[-1])[None, :]
    ahead = (student_logits > own) | ((student_logits == own) & (index < g[:, None]))
    return 1 + jnp.sum(ahead, axis=-1)


def gram_margin(vectors, threshold):
    """Sum over pairs i<j of max(0, cosine - threshold)^2; vectors [..., n, D]."""
    u = _unit(vectors)
    gram = jnp.einsum("...id,...jd->...ij", u, u)
    over = jnp.maximum(0.0, gram - threshold) ** 2
    n = vectors.shape[-2]
    upper = jnp.triu(jnp.ones((n, n)), k=1)
    return jnp.sum(over * upper, axis=(-2, -1))


def key_overlap(params, q, k, threshold):
    """Margin penalty on the k keys chosen for each query, [B]."""
    _, idx = select_heads(params, q, k)
    return gram_margin(params["key"][idx], threshold)


def top_n_margin(student_logits, g, n, margin):
    """Hinge on being outside the top N, per item.

    relu(margin + s_(N) - s_true), where s_(N) is the N-th best score among
    the other folders. An item whose true folder beats that score by the
    margin costs nothing, so the gradient goes to the near misses.
    """
    own = jnp.take_along_axis(student_logits, g[:, None], 1)[:, 0]
    index = jnp.arange(student_logits.shape[-1])[None, :]
    others = jnp.where(index == g[:, None], -jnp.inf, student_logits)
    nth = jax.lax.top_k(others, n)[0][:, -1]
    return jnp.maximum(0.0, margin + nth - own)


def data_loss(student_logits, hops, g, tau, kl_weight=1.0, margin_n=0,
              margin=1.0, margin_weight=1.0):
    """kl_weight * KL + margin_weight * top-N margin, per item. margin_n 0: KL only."""
    out = kl_weight * query_kl(student_logits, hops, tau) if kl_weight else 0.0
    if margin_n:
        out = out + margin_weight * top_n_margin(student_logits, g, margin_n, margin)
    return out


def loss(params, q, hops, title, k, tau, lam, threshold,
         attend_temperature=ATTEND_TEMPERATURE, g=None, kl_weight=1.0,
         margin_n=0, margin=1.0, margin_weight=1.0):
    s = logits(params, q, title, k, attend_temperature)
    kl = jnp.mean(data_loss(s, hops, g, tau, kl_weight, margin_n, margin, margin_weight))
    if k == 0 or lam == 0.0:
        return kl, (kl, 0.0)
    pen = jnp.mean(key_overlap(params, q, k, threshold))
    return kl + lam * pen, (kl, pen)


def project(params):
    """Constraints after an update: w_embed >= 0, unit-length value rows,
    and a learned routing temperature kept within its bounds."""
    out = dict(params)
    out["w_embed"] = jnp.maximum(params["w_embed"], 0.0)
    if "val" in params:
        out["val"] = _unit(params["val"])
    if "log_attend_t" in params:
        out["log_attend_t"] = jnp.clip(params["log_attend_t"],
                                       jnp.log(ATTEND_T_MIN), jnp.log(ATTEND_T_MAX))
    return out
