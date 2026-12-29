from typing import NamedTuple

import jax.numpy as jnp
import pytest

from sim import Sim, State, StateDeriv, Wrench
from sim.blocks import BlockSpec
from sim.blocks.spec import describe_block

# Test-only wiring stubs; real physics blocks live in sim.physics.


class RhoOut(NamedTuple):
    rho: object


class AeroForceOut(NamedTuple):
    f_a: object


class AeroMomentOut(NamedTuple):
    m_a: object


def atmosphere(p_i) -> RhoOut:
    return RhoOut(rho=p_i)


def aero_force(v_b, w_b, rho) -> AeroForceOut:
    return AeroForceOut(f_a=rho)


def aero_moment(v_b, w_b, rho) -> AeroMomentOut:
    return AeroMomentOut(m_a=rho)


def net_wrench(f_a, m_a) -> Wrench:
    return Wrench(f_b=f_a, m_b=m_a)


def stub_rigid_body(v_b, w_b, f_b, m_b) -> StateDeriv:
    return StateDeriv(dp_i=v_b, dv_b=w_b, dw_b=f_b, de_bi=m_b)


BRANCHING_BLOCKS = [atmosphere, aero_force, aero_moment, net_wrench, stub_rigid_body]


def test_resolved_graph_builds_layers_and_edges():
    sim = Sim(State, BRANCHING_BLOCKS, params={}, end=100, dt=0.01)
    graph = sim._resolve_graph(sim.params)

    assert graph.issues == ()
    assert [(n.name, n.layer) for n in graph.blocks] == [
        ("atmosphere", 0),
        ("aero_force", 1),
        ("aero_moment", 1),
        ("net_wrench", 2),
        ("stub_rigid_body", 3),
    ]
    assert [(e.source, e.target, e.signal) for e in graph.edges] == [
        ("atmosphere", "aero_force", "rho"),
        ("atmosphere", "aero_moment", "rho"),
        ("aero_force", "net_wrench", "f_a"),
        ("aero_moment", "net_wrench", "m_a"),
        ("net_wrench", "stub_rigid_body", "f_b"),
        ("net_wrench", "stub_rigid_body", "m_b"),
    ]
    rigid_node = next(n for n in graph.blocks if n.name == "stub_rigid_body")
    assert rigid_node.outputs == ("dp_i", "dv_b", "dw_b", "de_bi")
    assert rigid_node.returns_record
    assert graph.derivative_signals == ("dp_i", "dv_b", "dw_b", "de_bi")


def test_validate_missing_signal():
    def lone(x) -> object:
        return x

    result = Sim(State, [lone], params={}, end=100, dt=0.01).validate()
    assert not result.valid
    assert any(
        i.blocks == ("lone",) and i.signals == ("x",) and "no block produces it" in i.message
        for i in result.errors
    )


def test_validate_cycle():
    def a(b) -> object:
        return b

    def b(a) -> object:
        return a

    sim = Sim(State, [a, b], params={}, end=100, dt=0.01)
    result = sim.validate()
    assert not result.valid
    assert any("Cycle" in i.message for i in result.errors)
    graph = sim._resolve_graph(sim.params)
    assert all(n.layer == -1 for n in graph.blocks)


def test_validate_rejects_state_updates_from_blocks():
    def bad_writer(p_i) -> State:
        return State(p_i, p_i, p_i, p_i)

    result = Sim(State, [bad_writer], params={}, end=100, dt=0.01).validate()
    assert not result.valid
    assert any(
        i.signals == ("p_i",) and "State updates are owned by the RK4 solver" in i.message
        for i in result.errors
    )


def test_duplicate_block_names_raise():
    def dup(p_i) -> object:
        return p_i

    def dup_alias(p_i) -> object:
        return p_i

    dup_alias.__name__ = "dup"

    with pytest.raises(ValueError):
        Sim(State, [dup, dup_alias], params={}, end=100, dt=0.01).validate()


def test_describe_block_extracts_ports():
    def sample(x, y) -> Wrench:
        return Wrench(f_b=x, m_b=y)

    spec = describe_block(sample)

    assert spec == BlockSpec(
        name="sample",
        reads=("x", "y"),
        outputs=("f_b", "m_b"),
        returns_record=True,
    )
    assert not hasattr(sample, "__block_spec__")

    def scalar(x) -> object:
        return x

    assert describe_block(scalar) == BlockSpec(
        name="scalar",
        reads=("x",),
        outputs=("scalar",),
        returns_record=False,
    )


def test_scalar_output_block_runs():
    class ScalarState(NamedTuple):
        x: object

    def dx(x) -> object:
        return -x

    sim = Sim(
        ScalarState(x=jnp.array(1.0)),
        [dx],
        params={},
        end=1,
        dt=0.1,
    )
    final = sim.run(record=False)

    assert jnp.allclose(final.x, jnp.exp(-0.1), atol=1e-6)


def test_sim_requires_non_none_config():
    class ScalarState(NamedTuple):
        x: object

    def dx(x) -> object:
        return -x

    state = ScalarState(x=jnp.array(1.0))

    with pytest.raises(TypeError):
        Sim(state, None, params={}, end=1, dt=0.1)
    with pytest.raises(TypeError):
        Sim(state, [dx], params=None, end=1, dt=0.1)
    with pytest.raises(ValueError):
        Sim(state, [dx], params={}, end=None, dt=0.1)
    with pytest.raises(ValueError):
        Sim(state, [dx], params={}, end=1, dt=None)
    with pytest.raises(TypeError):
        Sim(state, [dx], params={}, end=1, dt=0.1).run(record=None)


def test_sim_configuration_is_read_only():
    state = State(
        p_i=jnp.zeros(3),
        v_b=jnp.zeros(3),
        w_b=jnp.zeros(3),
        e_bi=jnp.array([1.0, 0.0, 0.0, 0.0]),
    )
    sim = Sim(state, BRANCHING_BLOCKS, params={}, end=100, dt=0.01)

    for attribute in ("state", "blocks", "params", "end", "dt"):
        with pytest.raises(AttributeError):
            setattr(sim, attribute, None)


def test_sim_state_validation_and_preflight_type_check():
    state = State(
        p_i=jnp.zeros(3),
        v_b=jnp.zeros(3),
        w_b=jnp.zeros(3),
        e_bi=jnp.array([1.0, 0.0, 0.0, 0.0]),
    )

    with pytest.raises(TypeError, match="State instance"):
        Sim(State, BRANCHING_BLOCKS, params={}, end=1, dt=0.01).run(record=False)

    with pytest.raises(TypeError, match="NamedTuple"):
        Sim("not a state", BRANCHING_BLOCKS, params={}, end=1, dt=0.01).validate()


def test_describe_block_validates_signatures():
    class NotAFunction:
        pass

    with pytest.raises(TypeError):
        describe_block(NotAFunction)

    def unannotated(x):
        return x

    with pytest.raises(TypeError):
        describe_block(unannotated)

    def defaulted(x=1) -> object:
        return x

    with pytest.raises(TypeError):
        describe_block(defaulted)

    def variadic(*args) -> object:
        return args

    with pytest.raises(TypeError):
        describe_block(variadic)

    def positional_only(x, /) -> object:
        return x

    with pytest.raises(TypeError):
        describe_block(positional_only)

    def returns_none(x) -> None:
        return None

    with pytest.raises(TypeError):
        describe_block(returns_none)
