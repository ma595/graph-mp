import jax.numpy as jnp
import numpy as np
import pytest

from mppde.graph import build_graph


def test_build_graph():
    """
    # we must have 2k <= n - 1
    # i.e. for n = 5, k must only max = 2 .
    # since otherwise (i.e. if k = 3) we would get repeated senders to node 0 from the same node.
    # senders : [1, 2, 2, 3, 3, 4].
    #
    # 2k <= n - 1
    """

    n = 5
    k = 1
    L = 1.0

    senders, receivers, rel_pos = build_graph(n, k, L)

    print(jnp.array([4, 0, 1, 2, 3, 1, 2, 3, 4, 0]).shape)

    assert jnp.array_equal(senders, jnp.array([4, 0, 1, 2, 3, 1, 2, 3, 4, 0]))
    assert jnp.array_equal(receivers, jnp.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4]))
    np.testing.assert_allclose(
        rel_pos, jnp.array([-0.2, -0.2, -0.2, -0.2, -0.2, 0.2, 0.2, 0.2, 0.2, 0.2])
    )

    # check degree


@pytest.mark.parametrize("n", [5, 7])
def test_degree_graph(n):
    # n = 5
    k = 2
    L = 1.0

    senders, receivers, rel_pos = build_graph(n, k, L)

    s_degs = np.bincount(senders, minlength=n)
    r_degs = np.bincount(receivers, minlength=n)

    print(r_degs)

    np.testing.assert_array_equal(np.full(n, 2 * k), s_degs)

    np.testing.assert_array_equal(np.full(n, 2 * k), r_degs)


@pytest.mark.parametrize(
    "n, k, L",
    [
        (5, 0, 1.0),
        (5, -1, 1.0),
        (0, 5, 1.0),
        (5, 3, 1.0),
        (6, 3, 1.0),
        (5, 1, -1.0),
        (5, 1, 0),
    ],
)
def test_raises_condition(n, k, L):
    with pytest.raises(ValueError):
        build_graph(n, k, L)
