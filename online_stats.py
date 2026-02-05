class OnlineStats:
    def __init__(self, mu, sigma):
        self.n = 1
        self.mean = mu
        self.M2 = sigma**2

    def update(self, x):
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        delta2 = x - self.mean
        self.M2 += delta * delta2

    @property
    def std(self):
        return (self.M2 / self.n) ** 0.5
