from typing import NamedTuple

import pytest

from sim import Sim, State, StateDeriv, Wrench, block


class AeroOut(NamedTuple):
    f_a: object


@block(out="rho")
def atmosphere(p_i) -> object:
    return p_i


@block
def aero_force(v_b, w_b, rho) -> AeroOut:
    return AeroOut(f_a=rho)


@block(out="m_a")
def aero_moment(v_b, w_b, rho) -> object:
    return rho


@block
def net_wrench(f_a, m_a) -> Wrench:
    return Wrench(f_b=f_a, m_b=m_a)


@block
def rigid_body(v_b, w_b, f_b, m_b) -> StateDeriv:
    return StateDeriv(dp_i=v_b, dv_b=w_b, dw_b=f_b, de_bi=m_b)


@block
def integrate(p_i, v_b, w_b, e_bi, dp_i, dv_b, dw_b, de_bi) -> State:
    return State(p_i, v_b, w_b, e_bi)


BRANCHING_BLOCKS = [atmosphere, aero_force, aero_moment, net_wrench, rigid_body, integrate]


def test_plan_builds_layers_and_edges():
    plan = Sim(State, BRANCHING_BLOCKS, end=100, dt=0.01).plan()

    assert plan.valid
    assert [(n.name, n.layer) for n in plan.blocks] == [
        ("atmosphere", 0),
        ("aero_force", 1),
        ("aero_moment", 1),
        ("net_wrench", 2),
        ("rigid_body", 3),
        ("integrate", 4),
    ]
    assert [(e.source, e.target, e.signal) for e in plan.edges] == [
        ("atmosphere", "aero_force", "rho"),
        ("atmosphere", "aero_moment", "rho"),
        ("aero_force", "net_wrench", "f_a"),
        ("aero_moment", "net_wrench", "m_a"),
        ("net_wrench", "rigid_body", "f_b"),
        ("net_wrench", "rigid_body", "m_b"),
        ("rigid_body", "integrate", "dp_i"),
        ("rigid_body", "integrate", "dv_b"),
        ("rigid_body", "integrate", "dw_b"),
        ("rigid_body", "integrate", "de_bi"),
    ]
    integrate_node = next(n for n in plan.blocks if n.name == "integrate")
    assert integrate_node.updates == ("p_i", "v_b", "w_b", "e_bi")
    assert all(e.source != "integrate" for e in plan.edges)

    data = plan.to_dict()
    assert data["meta"]["blocks"] == 6
    assert data["stateFields"] == ["p_i", "v_b", "w_b", "e_bi"]


def test_plan_missing_signal():
    @block(out="y")
    def lone(x) -> object:
        return x

    plan = Sim(State, [lone]).plan()
    assert not plan.valid
    assert [(i.level, i.code) for i in plan.errors] == [
        ("error", "missing_signal"),
    ]


def test_plan_cycle():
    @block(out="a")
    def block_a(b) -> object:
        return b

    @block(out="b")
    def block_b(a) -> object:
        return a

    plan = Sim(State, [block_a, block_b]).plan()
    assert not plan.valid
    assert any(i.code == "cycle" for i in plan.errors)
    assert all(n.layer == -1 for n in plan.blocks)


def test_plan_mixed_tick_rates_warning():
    @block(out="x", hz=50)
    def slow_source(p_i) -> object:
        return p_i

    @block(out="z")
    def fast_reader(x) -> object:
        return x

    plan = Sim(State, [slow_source, fast_reader], dt=0.01).plan()
    slow = next(n for n in plan.blocks if n.name == "slow_source")
    assert slow.every == 2
    assert any(i.code == "mixed_tick_rates" for i in plan.warnings)


def test_duplicate_block_names_raise():
    @block(name="dup", out="a")
    def one(p_i) -> object:
        return p_i

    @block(name="dup", out="b")
    def two(p_i) -> object:
        return p_i

    with pytest.raises(ValueError):
        Sim(State, [one, two]).plan()
