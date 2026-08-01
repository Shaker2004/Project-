# assets/

Referenced by `config/traffic_config.yaml`'s `video` and `replay` traffic
classes (`traffic/generators.py::gen_video` / `gen_replay`). Gap found
during code review: these files were required by config but absent from
the repository, so both classes would fail if `traffic/scheduler.py` were
run as-is.

## sample_video.mp4 -- provided, synthetic, honestly labeled

Generated with:
```
ffmpeg -f lavfi -i "testsrc=duration=10:size=640x480:rate=25" \
       -f lavfi -i "sine=frequency=1000:duration=10" \
       -c:v libx264 -preset ultrafast -c:a aac -shortest sample_video.mp4
```
A standard ffmpeg `testsrc` synthetic test pattern (moving color bars + a
sine-wave tone), 10 seconds, 640x480, H.264 -- verified genuinely valid and
playable (`ffprobe` confirms real H.264/AVC stream, not a placeholder file).
This is a legitimate, honest stand-in for `gen_video`'s streaming source: it
produces real, playable RTP/H.264 traffic when streamed, which is what that
traffic class needs to generate realistic video-flow *network* behavior
(packet sizes, bitrate pattern, timing). It is NOT real video footage, and
should not be treated as one for any purpose beyond generating traffic.

For traffic-classification research specifically, consider replacing this
with real, varied video content (different motion levels/bitrates
produce different, more realistic traffic *patterns* than a static test
card) before treating classifier accuracy numbers on the `video` class as
representative.

## replay_pcaps/ -- intentionally empty, cannot be honestly fabricated here

`gen_replay` (`traffic/generators.py`) replays real captured network traffic
via `tcpreplay` -- the entire point of this traffic class is that it
contains genuine, real-world packet timing/size patterns a synthetic
generator wouldn't produce. Fabricating a "fake real capture" here would
defeat that purpose and misrepresent what the resulting dataset actually
contains -- so this directory is deliberately left empty rather than
populated with something dishonestly labeled as real.

**To use the `replay` traffic class**, populate this directory with real
`.pcap` files before running `traffic/scheduler.py`, e.g. from:
- A capture you're authorized to use from your own network/lab.
- A public traffic dataset (e.g. CAIDA, MAWI Working Group traffic
  archive, or a Wireshark sample capture) -- check the dataset's license
  terms before use in published research.

`gen_replay` already fails loudly and clearly
(`FileNotFoundError` with an actionable message) if this directory is empty
when the `replay` class is scheduled -- this was already correct before
this review; nothing to fix there beyond documenting it here.
