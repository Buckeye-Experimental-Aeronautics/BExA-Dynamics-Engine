from typing import NamedTuple

import pytest

from sim import Sim, State, StateDeriv, Wrench, block

# Test-only wiring stubs; real physics blocks live in sim.physics.


class RhoOut(NamedTuple):
    rho: object


class AeroForceOut(NamedTuple):
    f_a: object


class AeroMomentOut(NamedTuple):
    m_a: object


@block
def atmosphere(p_i) -> RhoOut:
    return RhoOut(rho=p_i)


@block
def aero_force(v_b, w_b, rho) -> AeroForceOut:
    return AeroForceOut(f_a=rho)


@block
def aero_moment(v_b, w_b, rho) -> AeroMomentOut:
    return AeroMomentOut(m_a=rho)


@block
def net_wrench(f_a, m_a) -> Wrench:
    return Wrench(f_b=f_a, m_b=m_a)


@block
def stub_rigid_body(v_b, w_b, f_b, m_b) -> StateDeriv:
    return StateDeriv(dp_i=v_b, dv_b=w_b, dw_b=f_b, de_bi=m_b)


BRANCHING_BLOCKS = [atmosphere, aero_force, aero_moment, net_wrench, stub_rigid_body]


def test_plan_builds_layers_and_edges():
    plan = Sim(State, BRANCHING_BLOCKS, end=100, dt=0.01).plan()

    assert plan.valid
    assert plan.issues == ()
    assert [(n.name, n.layer) for n in plan.blocks] == [
        ("atmosphere", 0),
        ("aero_force", 1),
        ("aero_moment", 1),
        ("net_wrench", 2),
        ("stub_rigid_body", 3),
    ]
    assert [(e.source, e.target, e.signal) for e in plan.edges] == [
        ("atmosphere", "aero_force", "rho"),
        ("atmosphere", "aero_moment", "rho"),
        ("aero_force", "net_wrench", "f_a"),
        ("aero_moment", "net_wrench", "m_a"),
        ("net_wrench", "stub_rigid_body", "f_b"),
        ("net_wrench", "stub_rigid_body", "m_b"),
    ]
    rigid_node = next(n for n in plan.blocks if n.name == "stub_rigid_body")
    assert rigid_node.outputs == ("dp_i", "dv_b", "dw_b", "de_bi")

    data = plan.to_dict()
    assert data["meta"]["blocks"] == 5
    assert data["stateFields"] == ["p_i", "v_b", "w_b", "e_bi"]


def test_plan_missing_signal():
    @block
    def lone(x) -> object:
        return x

    plan = Sim(State, [lone]).plan()
    assert not plan.valid
    assert any(
        i.blocks == ("lone",) and i.signals == ("x",) and "no block produces it" in i.message
        for i in plan.errors
    )


def test_plan_cycle():
    @block
    def a(b) -> object:
        return b

    @block
    def b(a) -> object:
        return a

    plan = Sim(State, [a, b]).plan()
    assert not plan.valid
    assert any("Cycle" in i.message for i in plan.errors)
    assert all(n.layer == -1 for n in plan.blocks)


def test_plan_rejects_state_updates_from_blocks():
    @block
    def bad_writer(p_i) -> State:
        return State(p_i, p_i, p_i, p_i)

    plan = Sim(State, [bad_writer]).plan()
    assert not plan.valid
    assert any(
        i.signals == ("p_i",) and "State updates are owned by the RK4 solver" in i.message
        for i in plan.errors
    )


def test_duplicate_block_names_raise():
    @block
    def dup(p_i) -> object:
        return p_i

    def dup_alias(p_i) -> object:
        return p_i

    dup_alias.__name__ = "dup"
    dup_alias = block(dup_alias)

    with pytest.raises(ValueError):
        Sim(State, [dup, dup_alias]).plan()


def test_block_decorator_is_function_only():
    class NotAFunction:
        pass

    with pytest.raises(TypeError):
        block(NotAFunction)

    def unannotated(x):
        return x

    with pytest.raises(TypeError):
        block(unannotated)
