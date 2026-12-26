from dataclasses import replace
from mario_ai.lab.rewards import Events, REWARDS
from mario_ai.perception.tracking import GameState

START = GameState(20, 0, 1, 0, 20, 80, 5, 99, False, 0, sprites=123)


def test_events():
    e = Events(START)
    assert not e.result("timeout", 0, REWARDS)["fitness"]
    s = replace(START, riding=True, coins=0, lives=6, red_berries=1, power=1)
    e.tick(s)
    for i in range(1, 11):
        e.tick(replace(s, x=20 + 10 * i))
    e.tick(replace(s, riding=False, x=119))
    e.tick(replace(s, x=120))
    for room in range(1, 5):
        e.tick(replace(START, room=room, riding=True))
        for i in range(1, 11):
            e.tick(replace(s, room=room, x=20 + 10 * i))
    r = e.result("death", 10, REWARDS)
    assert r["fitness"] == 100 + 300 + 50 + 200 + 250 + 100 + 30 - 100 - 150 - 1
    assert r["counts"]["mounts"] == 2
    assert e.result("goal", 0, REWARDS)["rewards"]["goal"] == 3000


def test_wram():
    ram = bytearray(0x18D7)
    for addr in [0x187A, 0x19, 0xDC2, 0xCE, 0x14A3]:
        ram[addr] = 1
    s = GameState.from_wram(ram)
    assert s.riding and s.power == s.reserve == s.sprites == s.tongue == 1
    assert Events(s).result("timeout", 0, REWARDS)["fitness"] == 0
