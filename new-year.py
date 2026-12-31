
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from numpy import pi, exp
import matplotlib
matplotlib.rcParams["animation.ffmpeg_path"] = (
    "/opt/homebrew/bin/ffmpeg"
)
year = "2027"


def orbit(c, k, t):
    angle = 2 * pi * k * t
    return c * exp(1j * angle)


# Coordinates for individual digits
theta = np.linspace(0, 2 * pi, 100)

digits = {
    "2": [
        (0, 2.1), (0.2, 2.5), (0.8, 2.7),
        (1.4, 2.5), (1.7, 2.1), (1.5, 1.6),
        (0, 0), (1.7, 0)
    ],

    "0": np.column_stack((
        0.85 + 0.85 * np.cos(theta),
        1.35 + 1.35 * np.sin(theta)
    )),

    "7": [
        (0, 2.7), (1.7, 2.7), (0.4, 0)
    ]
}


class Pen:

    def __init__(self, ax, digit, offset):

        self.offset = offset

        points = np.array(digits[digit])
        z = points[:, 0] + 1j * points[:, 1]

        distance = np.concatenate((
            [0], np.cumsum(np.abs(np.diff(z)))
        ))

        samples = np.linspace(0, distance[-1], 129)

        path = (
            np.interp(samples, distance, z.real)
            + 1j * np.interp(samples, distance, z.imag)
        )

        # Create a periodic signal
        signal = np.concatenate((path, path[-2:0:-1]))

        coefficients = np.fft.fft(signal) / len(signal)
        frequencies = np.fft.fftfreq(
            len(signal), d=1 / len(signal)
        )

        mask = np.abs(frequencies) <= 25

        self.coefficients = coefficients[mask]
        self.frequencies = frequencies[mask]

        self.line, = ax.plot(
            [], [],
            color="cyan",
            linewidth=5,
            solid_capstyle="round"
        )

    def trace(self, t):

        t = min(t, 1)

        times = np.linspace(
            0, t / 2, max(2, int(180 * t))
        )

        z = np.sum(
            orbit(
                self.coefficients[:, None],
                self.frequencies[:, None],
                times
            ),
            axis=0
        )

        self.line.set_data(
            self.offset + z.real,
            z.imag
        )


class Scene:

    def __init__(self):

        self.fig, self.ax = plt.subplots(figsize=(12, 7))

        self.fig.patch.set_facecolor("#050816")
        self.ax.set_facecolor("#050816")

        self.ax.set_xlim(-2, 12)
        self.ax.set_ylim(-3.5, 6)
        self.ax.set_aspect("equal")
        self.ax.axis("off")

        self.completed = False

        self.pens = [
            Pen(self.ax, digit, i * 2.6)
            for i, digit in enumerate(year)
        ]

        self.particles = []

        rng = np.random.default_rng(2027)

        for cx, cy, color in [
            (-0.5, 3.8, "gold"),
            (2, 4.6, "cyan"),
            (8, 4.6, "magenta"),
            (10.5, 3.8, "orange")
        ]:

            angles = rng.uniform(0, 2 * pi, 60)
            radius = rng.uniform(0.25, 1.25, 60)

            scatter = self.ax.scatter(
                [], [],
                color=color,
                s=10,
                alpha=0.8
            )

            self.particles.append(
                (scatter, cx, cy, angles, radius)
            )

    def light_up(self):

        for pen in self.pens:
            pen.line.set_color("gold")

        self.ax.text(
            4.7, 4.1,
            "HAPPY NEW YEAR",
            fontsize=30,
            fontweight="bold",
            color="white",
            ha="center"
        )

    def fireworks(self, progress):

        for scatter, cx, cy, angles, radius in self.particles:

            z = orbit(
                radius * progress,
                1,
                angles / (2 * pi)
            )

            x = cx + z.real
            y = cy + z.imag

            scatter.set_offsets(
                np.column_stack((x, y))
            )

    def bell_curves(self):

        x = np.linspace(-1, 10, 500)

        for mean, color in [
            (1, "cyan"),
            (4.5, "gold"),
            (8, "magenta")
        ]:

            y = exp(-((x - mean) ** 2) / 2)

            self.ax.plot(
                x,
                y - 2,
                color=color,
                linewidth=2,
                alpha=0.8
            )

        self.ax.text(
            4.7, -2.8,
            "A new year. New possibilities.",
            fontsize=15,
            color="white",
            ha="center"
        )


def draw(scene, t):

    for pen in scene.pens:
        pen.trace(t)

    if t >= 1:

        if not scene.completed:

            scene.light_up()
            scene.bell_curves()
            scene.completed = True

        progress = np.clip((t - 1) / 0.7, 0, 1)

        scene.fireworks(progress)


def main():

    # Save the final figure
    scene = Scene()

    draw(scene, 2.3)

    scene.fig.savefig(
        "Happy_New_Year_2027.png",
        dpi=300,
        bbox_inches="tight",
        facecolor=scene.fig.get_facecolor()
    )

    plt.close(scene.fig)

    print("PNG generated successfully!")

    # Create a fresh scene for the video
    scene = Scene()

    animation = FuncAnimation(
        scene.fig,
        lambda t: draw(scene, t),
        frames=np.linspace(0, 2.3, 210),
        interval=1000 / 30,
        repeat=False
    )

    from matplotlib.animation import FFMpegWriter

    writer = FFMpegWriter(
        fps=30,
        codec="libx264",
        bitrate=2500,
        extra_args=["-pix_fmt", "yuv420p"]
    )

    animation.save(
        "Happy_New_Year_2027.mp4",
        writer=writer,
        dpi=150
    )

    print("MP4 generated successfully!")

    plt.show()


if __name__ == "__main__":
    main()
