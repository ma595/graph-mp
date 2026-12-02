import jax
import jax.numpy as jnp

# (receivers[None, :] + offsets[:, None]) % 5

# for the test we must have 2k <= n - 1 
# i.e. for n = 5, k must only be = 2 .
# since otherwise (i.e. if k = 3) we would get repeated senders to node 0 from the same node. 
# senders : [1, 2, 2, 3, 3, 4].
# 

def build_graph(n : int, k : int) -> tuple[jax.Array, jax.Array, jax.Array]:
    """
    n : number of nodes
    k : neighbourhood size

    senders : a jnp array of senders of size (2k*n) flattened
    receivers : a jnp array of receivers of size (2k*n) flattened
    """
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    if k > n:
        raise ValueError(f"k must not be greater than, got k: {k}, n: {n}")

    receivers = jnp.arange(n)
    # offsets = jnp.array([-1, 1])
    offsets = jnp.array([-i for i in range(k, 0, -1)] + [i for i in range(1, k+1, 1)])

    senders_array = (receivers[None, :] + offsets[:, None] ) % n
    receivers = jnp.tile(receivers, 2 * k)

    dx = 1./n
    # rel_pos = [dx * jnp.ones(n) * i for i in offsets]
    rel_pos = dx * (jnp.ones((n, 1)).T * offsets[:, None]).ravel()
    print(f"senders array = \n{senders_array}")
    return senders_array.ravel(), receivers, rel_pos

senders, receivers, rel_pos = build_graph(n = 5, k = 3)
print(f"senders:, {senders}, receivers: {receivers}, rel_pos: {rel_pos}")
