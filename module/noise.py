'''
Noise object.

ASD convention
--------------
``noise_power`` is the **one-sided amplitude spectral density (ASD)** of the
generated real white noise, in ``[signal unit] / sqrt(Hz)``. This is the same
convention as :func:`util.asd.asd_fn`, so analyzing the generated sequence
with ``asd_fn`` gives a white-noise ASD level equal to ``noise_power`` in the
interior of the frequency band.

For a sample interval ``dt`` and one-sided ASD ``A``, the discrete sample
variance is ``A ** 2 / (2 * dt)``. The corresponding one-sided PSD height is
``A ** 2`` and the two-sided PSD height is ``A ** 2 / 2``.
'''
import numpy as np

class Noise:
    def __init__(
        self,
        noise_power,
        sample_time,
        mean,
        shape = (1,),
        seed = 9784,
    ):
        """Noise object using a one-sided ASD convention.

        Usage:
        ```
        noise = Noise(noise_power=2, sample_time=1e-3, mean=0)
        samples = np.array([noise.next() for _ in range(num_samples)]).flatten()
        ```

        Args:
            noise_power (float): The one-sided ASD of the noise, in
                ``[signal unit] / sqrt(Hz)``. It is an ASD amplitude, not a
                PSD height, so the sample variance is
                ``noise_power ** 2 / (2 * sample_time)``.
            sample_time (float): The sampling time, in seconds. Must be positive.
            mean (float): The mean of Gaussian distribution.
            shape (tuple, optional): The shape of output. Defaults to (1,).
            seed (int, optional): The seed for random generator.
        """
        if not np.isfinite(noise_power) or noise_power < 0:
            raise ValueError(
                f"noise_power must be a finite non-negative one-sided ASD, got {noise_power!r}"
            )
        if not np.isfinite(sample_time) or sample_time <= 0:
            raise ValueError(
                f"sample_time must be a finite positive value, got {sample_time!r}"
            )

        self.asd_one_sided = float(noise_power)
        self.asd_two_sided = self.asd_one_sided / np.sqrt(2.0)
        self.psd_one_sided = self.asd_one_sided ** 2
        self.psd_two_sided = self.psd_one_sided / 2.0
        self.dt = float(sample_time)
        self.variance = self.psd_one_sided / (2.0 * self.dt)
        self.std = np.sqrt(self.variance)
        self.shape = shape
        self.seed = seed
        self.mean = mean
        self._rng = np.random.default_rng(self.seed)
        self._generator = self._noise_gen()
        self.__counter = 0

    @property
    def asd(self):
        """Backward-compatible alias for the one-sided ASD."""
        return self.asd_one_sided

    @property
    def one_sided_asd(self):
        """Explicit alias for the one-sided ASD."""
        return self.asd_one_sided

    def _noise_gen(self):
        while True:
            yield self._rng.normal(loc=self.mean, scale=self.std)

    def next(self):
        """
        Returns the next value from the internal generator.
        Returns:
            The next value produced by the internal generator.
        Raises:
            Should not raise any exceptions.
        """
        self.__counter += 1
        return next(self._generator)

    def fill_normal_chunk(self, length):
        """Draw a block of ``length`` samples from the same explicit RNG stream.

        The returned 1-D float64 array is equivalent to calling ``next()``
        ``length`` times in sequence (same PCG64 stream and parameters), but
        avoids per-sample Python generator overhead for long simulations.
        """
        if not isinstance(length, (int, np.integer)) or int(length) < 0:
            raise ValueError(f"length must be a non-negative integer, got {length!r}")
        length = int(length)
        if length == 0:
            return np.empty(0, dtype=np.float64)
        return np.asarray(
            self._rng.normal(loc=self.mean, scale=self.std, size=length),
            dtype=np.float64,
        )

    @classmethod
    def generate(cls, length, noise_power, sample_time, mean, shape=(1,), seed=9784):
        """
        生成指定长度的噪声信号。

        Args:
            length (int): 信号长度
            noise_power (float): 噪声的单边 ASD，单位是 ``[信号单位] / sqrt(Hz)``
            sample_time (float): 采样时间
            mean (float): 高斯分布均值
            shape (tuple, optional): 输出形状
            seed (int, optional): 随机种子

        Returns:
            np.ndarray: 指定长度的噪声信号
        """
        noise = cls(noise_power, sample_time, mean, shape, seed)
        return np.array([noise.next() for _ in range(length)]).reshape(length, *shape)
