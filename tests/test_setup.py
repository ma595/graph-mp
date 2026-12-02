import jax.numpy as jnp 
import jax

def test_jax_float64():
    jax.config.update("jax_enable_x64", True)

    assert jnp.ones(3).dtype == jnp.float64
