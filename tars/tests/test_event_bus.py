"""
Event Bus Tests — Core pub/sub, priority, one-shot, unsubscribe.
Run: pytest tars/tests/test_event_bus.py -v
"""

import asyncio
import pytest
from tars.core.event_bus import EventBus, Event, Priority


@pytest.fixture
def bus():
    return EventBus(history_size=50)


@pytest.mark.asyncio
async def test_subscribe_and_publish(bus):
    received = []
    async def handler(event):
        received.append(event)

    bus.subscribe("test_event", handler, source="test")
    await bus.publish("test_event", {"key": "value"}, source="pub")

    assert len(received) == 1
    assert received[0].name == "test_event"
    assert received[0].data == {"key": "value"}
    assert received[0].source == "pub"


@pytest.mark.asyncio
async def test_multiple_subscribers(bus):
    results = []
    async def h_a(e): results.append("a")
    async def h_b(e): results.append("b")
    async def h_c(e): results.append("c")

    bus.subscribe("multi", h_a, source="a")
    bus.subscribe("multi", h_b, source="b")
    bus.subscribe("multi", h_c, source="c")
    await bus.publish("multi", None)

    assert sorted(results) == ["a", "b", "c"]


@pytest.mark.asyncio
async def test_no_subscribers(bus):
    count = await bus.publish("nobody", {"data": 42})
    assert count == 0


@pytest.mark.asyncio
async def test_events_isolated(bus):
    ra, rb = [], []
    async def ha(e): ra.append(e.data)
    async def hb(e): rb.append(e.data)

    bus.subscribe("a", ha)
    bus.subscribe("b", hb)
    await bus.publish("a", "for_a")
    await bus.publish("b", "for_b")

    assert ra == ["for_a"]
    assert rb == ["for_b"]


@pytest.mark.asyncio
async def test_priority_ordering(bus):
    order = []
    async def low(e): order.append("low")
    async def high(e): order.append("high")
    async def crit(e): order.append("crit")

    bus.subscribe("p", low, priority=Priority.LOW)
    bus.subscribe("p", crit, priority=Priority.CRITICAL)
    bus.subscribe("p", high, priority=Priority.HIGH)
    await bus.publish("p", None)

    assert order == ["crit", "high", "low"]


@pytest.mark.asyncio
async def test_one_shot(bus):
    count = 0
    async def handler(e):
        nonlocal count
        count += 1

    bus.subscribe("os", handler, one_shot=True)
    await bus.publish("os", 1)
    await bus.publish("os", 2)
    await bus.publish("os", 3)
    assert count == 1


@pytest.mark.asyncio
async def test_unsubscribe(bus):
    received = []
    async def handler(e): received.append(e.data)

    bus.subscribe("u", handler)
    await bus.publish("u", "first")
    bus.unsubscribe("u", handler)
    await bus.publish("u", "second")

    assert received == ["first"]


@pytest.mark.asyncio
async def test_unsubscribe_all_by_source(bus):
    calls = {"a": 0, "b": 0}
    async def ha(e): calls["a"] += 1
    async def hb(e): calls["b"] += 1

    bus.subscribe("e1", ha, source="mod_a")
    bus.subscribe("e2", ha, source="mod_a")
    bus.subscribe("e1", hb, source="mod_b")

    removed = bus.unsubscribe_all("mod_a")
    assert removed == 2

    await bus.publish("e1", None)
    assert calls["a"] == 0
    assert calls["b"] == 1


@pytest.mark.asyncio
async def test_error_isolation(bus):
    results = []
    async def bad(e): raise ValueError("broke")
    async def good(e): results.append("ok")

    bus.subscribe("err", bad, priority=Priority.HIGH)
    bus.subscribe("err", good, priority=Priority.LOW)
    count = await bus.publish("err", None)

    assert "ok" in results
    assert count == 1
    assert bus.get_metrics()["err"]["errors"] == 1


@pytest.mark.asyncio
async def test_history(bus):
    for i in range(5):
        await bus.publish(f"e_{i}", i)

    h = bus.get_history(limit=3)
    assert len(h) == 3
    assert h[-1].data == 4


@pytest.mark.asyncio
async def test_history_filter(bus):
    await bus.publish("alpha", 1)
    await bus.publish("beta", 2)
    await bus.publish("alpha", 3)

    ah = bus.get_history("alpha")
    assert len(ah) == 2


@pytest.mark.asyncio
async def test_metrics(bus):
    async def handler(e): pass
    bus.subscribe("t", handler)
    await bus.publish("t", "a")
    await bus.publish("t", "b")

    m = bus.get_metrics()
    assert m["t"]["published"] == 2
    assert m["t"]["delivered"] == 2


def test_subscriber_count(bus):
    async def h(e): pass
    bus.subscribe("a", h)
    bus.subscribe("a", h)
    bus.subscribe("b", h)
    assert bus.get_subscriber_count() == 3
    assert bus.get_subscriber_count("a") == 2


def test_reset(bus):
    async def h(e): pass
    bus.subscribe("t", h)
    bus.reset()
    assert bus.get_subscriber_count() == 0
    assert bus.get_history() == []


@pytest.mark.asyncio
async def test_publish_async(bus):
    received = []
    async def handler(e): received.append(e.data)
    bus.subscribe("at", handler)
    await bus.publish_async("at", "fire")
    await asyncio.sleep(0.05)
    assert received == ["fire"]
