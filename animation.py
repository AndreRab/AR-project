"""Zapis ewolucji pierwszego łańcucha modelu XY. Wymaga FFmpeg w PATH."""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from matplotlib import colormaps
from numba import set_num_threads

from model import (
    CHAINS,
    MAX_ROTATION,
    ORDERED_START,
    RESULTS_DIR,
    SEED,
    SIZE,
    TAU,
    TEMPERATURES,
    THREADS,
    TOTAL_SWEEPS,
    Simulation,
)


def main():
    set_num_threads(THREADS)
    chain_seed = np.random.SeedSequence(SEED).spawn(CHAINS)[0]
    palette = colormaps["plasma"](np.arange(256) / 256, bytes=True)[:, :3]
    print(palette.shape, palette.dtype, palette.min(), palette.max())
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for temperature in TEMPERATURES:
        simulation = Simulation(
            SIZE,
            temperature,
            MAX_ROTATION,
            np.random.default_rng(chain_seed),
            parallel=THREADS > 1,
            ordered=ORDERED_START,
        )

        output = (
            RESULTS_DIR / f"spin_evolution_T{str(temperature).replace('.', '_')}.mp4"
        )

        with TemporaryDirectory(dir=RESULTS_DIR) as directory:
            temporary_output = Path(directory) / output.name
            command = [
                "ffmpeg",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-video_size",
                f"{SIZE}x{SIZE}",
                "-framerate",
                "60",
                "-i",
                "pipe:0",
                "-vf",
                "scale=iw*6:ih*6:flags=neighbor",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(temporary_output),
            ]
            with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
                with encoder.stdin as stream:
                    for sweep in range(TOTAL_SWEEPS + 1):
                        if sweep:
                            simulation.sweep()
                        indices = (simulation.angles[::-1] * (256 / TAU)).astype(
                            np.uint8
                        )
                        stream.write(palette[indices].tobytes())
                if encoder.wait():
                    raise subprocess.CalledProcessError(encoder.returncode, command)
            temporary_output.replace(output)
        print(f"Zapisano {output} (T = {temperature:g}")


if __name__ == "__main__":
    main()
