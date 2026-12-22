from types import SimpleNamespace

from lidar_road.segmenter import fix_orders, fixed_orders


def test_fix_orders_reaches_every_layer():
    backbone, pooling, other = SimpleNamespace(shuffle_orders=True), SimpleNamespace(shuffle_orders=True), SimpleNamespace()
    fix_orders(SimpleNamespace(modules=lambda: [backbone, pooling, other]))
    assert backbone.shuffle_orders is False and pooling.shuffle_orders is False
    assert not hasattr(other, "shuffle_orders")


def test_fixed_orders_restores_every_layer():
    layers = [SimpleNamespace(shuffle_orders=True), SimpleNamespace(shuffle_orders=False), SimpleNamespace()]
    with fixed_orders(SimpleNamespace(modules=lambda: layers)):
        assert [m.shuffle_orders for m in layers[:2]] == [False, False]
    assert [m.shuffle_orders for m in layers[:2]] == [True, False]
