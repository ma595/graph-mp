import jax
import jax.numpy as jnp


def build_graph(n: int, k: int, L: float) -> tuple[jax.Array, jax.Array, jax.Array]:
    """
    Args:
        n: number of nodes.
        k: neighbourhood size.
        L: domain length.

    Returns:
        senders: a jnp array of senders of size (2k*n) flattened.
        receivers: a jnp array of receivers of size (2k*n) flattened.
        rel_pos: a jnp array of relative positions (2k*n) flattened.
        It's where the sender sits relative to the receiver.

    Raises:
        ValueError: If k is not positive or if 2k + 1 > n. Also raises if L <= 0. 
    """

    if L <= 0:
        raise ValueError(f"L cannot be negative or zero: L = {L}")

    if k <= 0:
        raise ValueError(f"k cannot be negative or zero: k = {k}")

    if 2 * k + 1 > n:
        raise ValueError(
            f"Neighbourhood too big; duplicate edges will occur. Reduce k so that 2k <= n - 1. k = {k} and n = {n}."
        )

    receivers = jnp.arange(n)  # [0,1,2,3,4]
    offsets = jnp.array(
        [-i for i in range(k, 0, -1)] + [i for i in range(1, k + 1, 1)]
    )  # [-1, 1]

    senders_array = (receivers[None, :] + offsets[:, None]) % n

    # (1,5) + (2,1) = (2,5) - broadcasting
    # [[-1,0,1,2,3],[1,2,3,4,5]] % 5
    # senders_array = [[4,0,1,2,3], [1,2,3,4,0]]
    receivers = jnp.tile(receivers, 2 * k)

    dx = L / n
    rel_pos = dx * (jnp.ones((n, 1)).T * offsets[:, None]).ravel()

    return senders_array.ravel(), receivers, rel_pos
