"""User-space 3-link network emulator with a shared congestion factor.

Each link is a real UDP echo endpoint on 127.0.0.1.  A shared `level` signal
drives delay/loss on all links simultaneously (common interference), while each
link also has private jitter/bursts.  Probes measure RTT, loss and throughput.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import math
import random
import socket
import time
from dataclasses import dataclass, field
from pathlib import Path

LINKS = ("wifi", "lte", "5g")
BASE_PORT = 9301


@dataclass
class LinkState:
    name: str
    port: int
    base_delay: float
    period: float = 40.0
    phase: float = 0.0
    private: float = 0.0
    private_prev: float = 0.0
    burst: float = 0.0


@dataclass
class Stats:
    sent: int = 0
    received: int = 0
    rtts: list[float] = field(default_factory=list)
    bytes: int = 0

    def reset(self) -> None:
        self.sent = 0
        self.received = 0
        self.rtts.clear()
        self.bytes = 0


class Common:
    def __init__(self) -> None:
        self.level = 0.0
        self.clock = 0.0
        self.links: dict[str, LinkState] = {}

    def delay(self, name: str) -> float:
        link = self.links[name]
        return link.base_delay + 0.100 * self.level + link.private + link.burst

    def loss(self, name: str) -> float:
        link = self.links[name]
        return min(0.2, 0.002 + 0.020 * self.level + 0.02 * link.burst)


class Echo(asyncio.DatagramProtocol):
    def __init__(self, state: Common, name: str, rng: random.Random) -> None:
        self.state = state
        self.name = name
        self.rng = rng
        self.transport = None

    def connection_made(self, transport) -> None:
        self.transport = transport

    def datagram_received(self, data: bytes, addr) -> None:
        if self.rng.random() < self.state.loss(self.name):
            return
        delay = max(0.0, self.state.delay(self.name))
        asyncio.create_task(self._reply(data, addr, delay))

    async def _reply(self, data: bytes, addr, delay: float) -> None:
        await asyncio.sleep(delay)
        self.transport.sendto(data, addr)


async def probe(link: LinkState, state: Common, stats: Stats, stop: asyncio.Event) -> None:
    loop = asyncio.get_running_loop()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setblocking(False)
    sock.bind(("127.0.0.1", 0))
    target = ("127.0.0.1", link.port)
    sequence = 0
    while not stop.is_set():
        payload = (f"{link.name}:{sequence}:" + "x" * 1180).encode()
        start = time.monotonic()
        stats.sent += 1
        try:
            await loop.sock_sendto(sock, payload, target)
            data, _ = await asyncio.wait_for(loop.sock_recvfrom(sock, 2048), timeout=0.5)
            rtt = time.monotonic() - start
            stats.received += 1
            stats.rtts.append(rtt)
            stats.bytes += len(data)
        except (asyncio.TimeoutError, OSError):
            pass
        sequence += 1
        await asyncio.sleep(0.05)
    sock.close()


async def drive(state: Common, rng: random.Random, stop: asyncio.Event, seconds: float) -> None:
    start = time.monotonic()
    while not stop.is_set():
        elapsed = time.monotonic() - start
        # Common interference: three slow waves over the run.
        state.level = max(0.0, min(1.0, 0.5 * (1 + math.sin(2 * math.pi * elapsed / 120.0))))
        state.clock = elapsed
        for link in state.links.values():
            noise = rng.gauss(0.0, 0.004)
            updated = 1.45 * link.private - 0.72 * link.private_prev + noise
            updated = max(-0.05, min(0.05, updated))
            link.private_prev = link.private
            link.private = updated
        if elapsed >= seconds:
            stop.set()
        await asyncio.sleep(0.2)


async def record(state: Common, stats: dict[str, Stats], path: Path, stop: asyncio.Event, start: float) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["timestamp", "link", "rtt_mean", "rtt_p95", "loss", "throughput", "level"])
        while not stop.is_set():
            await asyncio.sleep(1.0)
            timestamp = time.monotonic() - start
            for name in LINKS:
                entry = stats[name]
                sent = max(1, entry.sent)
                rtts = sorted(entry.rtts)
                mean = sum(rtts) / len(rtts) if rtts else float("nan")
                p95 = rtts[int(0.95 * (len(rtts) - 1))] if rtts else float("nan")
                writer.writerow(
                    [
                        round(timestamp, 3),
                        name,
                        round(mean, 6),
                        round(p95, 6),
                        round(1.0 - entry.received / sent, 6),
                        entry.bytes,
                        round(state.level, 4),
                    ]
                )
                entry.reset()
            handle.flush()


async def main_async(seconds: float, output: Path) -> None:
    rng = random.Random(2026)
    state = Common()
    for index, name in enumerate(LINKS):
        state.links[name] = LinkState(
            name=name,
            port=BASE_PORT + index,
            base_delay=0.01 + 0.005 * index,
            period=(37.0, 53.0, 71.0)[index],
            phase=(0.0, 2.1, 4.2)[index],
        )
    loop = asyncio.get_running_loop()
    transports = []
    for name in LINKS:
        transport, _ = await loop.create_datagram_endpoint(
            lambda name=name: Echo(state, name, random.Random(2026 + hash(name) % 1000)),
            local_addr=("127.0.0.1", state.links[name].port),
        )
        transports.append(transport)
    stats = {name: Stats() for name in LINKS}
    stop = asyncio.Event()
    start = time.monotonic()
    tasks = [asyncio.create_task(probe(state.links[name], state, stats[name], stop)) for name in LINKS]
    tasks.append(asyncio.create_task(drive(state, rng, stop, seconds)))
    tasks.append(asyncio.create_task(record(state, stats, output, stop, start)))
    await stop.wait()
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    for transport in transports:
        transport.close()
    print("written", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=600.0)
    parser.add_argument("--output", type=Path, default=Path("testbed_log.csv"))
    args = parser.parse_args()
    asyncio.run(main_async(args.seconds, args.output))
