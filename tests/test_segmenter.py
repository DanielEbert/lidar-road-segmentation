from types import SimpleNamespace

from lidar_road.segmenter import fix_orders


def test_fix_orders_reaches_every_layer():
    backbone, pooling, other = SimpleNamespace(shuffle_orders=True), SimpleNamespace(shuffle_orders=True), SimpleNamespace()
    fix_orders(SimpleNamespace(modules=lambda: [backbone, pooling, other]))
    assert backbone.shuffle_orders is False and pooling.shuffle_orders is False
    assert not hasattr(other, "shuffle_orders")
