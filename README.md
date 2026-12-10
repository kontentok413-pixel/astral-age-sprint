# Astral Age Sprint — One Minute of Star Magic

[![competition](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)
[![rank](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/kontentok413-pixel/astral-age-sprint/rank.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)
[![reward](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/kontentok413-pixel/astral-age-sprint/reward.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)

A 60-second vertical pilot for an 80s New Age space magic fantasy series,
made entirely by code: a hooded traveller crosses a nebula sky of chrome
spires, a stargate and a star mandala, and returns at dawn holding a newborn
star. Every frame is drawn with Python + NumPy/PIL (no stock footage, no
borrowed art), and the synth-pad soundtrack is synthesized from sine waves
in the same program.

Entry for [Astral Age Sprint: One Minute of Star Magic](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c) on make.fun.

## Run

```sh
python3 generate.py   # renders video.mp4 (1080x1920, 60 s, H.264 + AAC)
```

`generate.py` streams frames to ffmpeg (12 distinct fps, upsampled to 24)
and writes `audio.wav` alongside the video. `main.py` hands in the entry:
it copies `keyframes.jpg` (the 8-still sheet made from `video.mp4` with the
commands in the competition rules) to `$MAKEFUN_OUTPUT_DIR/entry.png`.

Referral code: `x941ctam`
