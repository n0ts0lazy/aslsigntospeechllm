"""Adjust the CPU decode slots using measured waits for ordered inputs."""


class LoaderBudget:
    def __init__(self, ceiling):
        self.ceiling = self.limit = ceiling
        self.floor = min(4, ceiling)
        self.last_change = 'initial'
        self.clear()

    def clear(self):
        self.samples = 0
        self.cpu_wait = self.elapsed = 0.
        self.load = 0.
        self.lowest_ram = float('inf')

    def observe(self, seconds, cpu_wait, cpu_pct, free_gib):
        self.elapsed += seconds
        self.cpu_wait += cpu_wait
        self.samples += 1
        self.load += cpu_pct
        self.lowest_ram = min(self.lowest_ram, free_gib)
        if self.lowest_ram < 24:
            step, reason = -max(2, self.limit // 4), 'memory pressure'
        elif self.samples < 4 or self.elapsed < 3.0:
            return
        else:
            wait = self.cpu_wait / max(self.elapsed, 0.001)
            load = self.load / self.samples
            if load >= 92:
                step, reason = -max(2, self.limit // 6), 'CPU saturation'
            elif wait >= .025 and load < 88 and self.lowest_ram >= 27:
                step, reason = (6 if wait >= .10 else 2), 'waiting for CPU clips'
            elif wait < .005:
                step, reason = -max(1, self.limit // 8), 'clips ready ahead'
            else:
                step, reason = 0, 'balanced'
        self.clear()
        old = self.limit
        self.limit = min(self.ceiling, max(self.floor, old + step))
        if self.limit != old:
            self.last_change = reason
            return old, self.limit, reason
