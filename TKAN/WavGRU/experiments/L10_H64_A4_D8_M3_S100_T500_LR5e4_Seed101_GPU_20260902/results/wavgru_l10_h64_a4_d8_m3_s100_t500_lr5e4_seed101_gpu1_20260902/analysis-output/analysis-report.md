# Parameter-matched Morlet WavGRU one-seed comparison

Both runs use periodic L=10, H=64, A=4, D=8, five branches, 56,540
trainables, 100 samples/update, 500 Adam updates, learning rate 5e-4, a complex
phase head, and no Marshall/U(1)/C4v/parity/clipping. Protocol fields, source
hashes, complete rows, finite values, monotonic clocks, and checkpoints passed.

| Model | Final E/N | Best row E/N | Last-10 E/N | Last-50 E/N | Training s | Later median s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SineGRU | -0.5000183487 | -0.5166176605 | -0.4997217293 | -0.4994587517 | 157.967 | 0.1507 |
| WavGRU | -0.4994023132 | -0.5130302811 | -0.4998238297 | -0.4997351471 | 233.062 | 0.2565 |

WavGRU is 0.0001021004/site lower on the predeclared last-10
training metric (`wav - parent = -0.0001021004`). This is a descriptive
one-seed finite-budget result, not an independent checkpoint evaluation or an
inferential architecture ranking. Every energy row was retained.
