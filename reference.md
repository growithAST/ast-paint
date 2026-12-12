# AST Paint: the film file (`film.json`)

One JSON file describes the whole shot. `paint.py` paints every thing once (marker lines + watercolour washes,
cached in `.paint_cache/`) and then moves the painted pictures in 3D for every frame, so it is fast on a phone.

The world: **x** right, **y** up (ground = 0), **z** away from the camera. Units are about metres: a person 1.8,
a monkey 1.1, a jeep 2.3 tall, a tree 6-12, a mountain 60-100 (put far: z 300+).
Everything is a flat painted card facing the camera (2.5D): moving the camera gives real parallax, but a thing
never turns to show its other side. For "the camera goes round it", cut on a whip pan between a `front` and a side
item (see *Tricks*).

## Top level

| key | what | default |
|---|---|---|
| `title` | name (also the video file name) | "film" |
| `format` | `"16:9"`, `"9:16"`, `"1:1"` | 16:9 |
| `duration` | seconds, 1-180 | 8 |
| `paper` | `warm`, `white`, `grey`, `kraft`, `night` or `"#hex"` | warm |
| `brush` | Brush Maker options, exactly as in `brush.add("myBrush", {...})`, as JSON | the AST marker |
| `sky` | `{"top": "#hex", "bottom": "#hex", "haze": "#hex", "fog": [start_z, full_z, max 0-1]}` | soft blue |
| `ground` | `{"far": "#hex", "near": "#hex"}` (grass, sand, snow ...) | green |
| `lens` | zoom of the lens (1.1 normal, 1.6 tele, 0.8 wide) | 1.1 |
| `horizon` | where the horizon sits, 0 top - 1 bottom | 0.5 |
| `focus_near` | things closer than this many units get softly blurred (depth of field) | 0 (off) |
| `boil` | how often the hand-drawn lines wobble (per second), 0 = still | 8 |
| `vignette` | dark corners 0-0.4 | 0.18 |
| `shake` | handheld shake 0-1 | 0 |
| `camera`, `items`, `scatter`, `strips`, `ropes`, `particles`, `text` | below | |
| `voice`, `music`, `music_start`, `music_db`, `sfx` | sound (the user's own files only), below | |

## `camera`: keys over time

```json
"camera": [
  {"t": 0, "x": -1, "y": 5.9, "z": 2.4},
  {"t": 2, "x": -1, "y": 5.7, "z": 1.6},
  {"t": 4, "x": 0, "y": 7.2, "z": -14, "tilt": -0.04, "ease": "inout"}
]
```
`x y z` = camera position (it always looks straight ahead, +z). `tilt` moves the horizon (−0.1 = looking up a bit,
+0.1 = looking down). `zoom` multiplies the lens. `roll` tilts the frame in degrees. `ease` (on the key you move TO):
`inout` (default), `in`, `out`, `linear`, `hold`. Missing values carry over from the key before.

- **Push in**: lower `z` → higher `z` toward the subject. **Pull back + rise**: lower z, higher y.
- **Track / truck**: change `x` with a moving subject. **Whip**: a big x change in 0.3-0.5 s (gets motion blur).
- Close-up: put the camera 2-4 units in front of a 1 m subject, at its height.

## `items`: the things in the world

```json
{"id": "jeep", "kind": "jeep", "x": -24, "y": 0, "z": 16.5, "size": 2.3, "color": "#c8352e",
 "path": [{"t": 0, "x": -24}, {"t": 8, "x": 30, "ease": "linear"}], "act": "bounce", "amp": 0.06}
```
| key | what |
|---|---|
| `kind` | what to paint: `python paint.py kinds` lists them (tree, pine, palm, bush, fern, grass, flower, rock, hill, mountain, cloud, sun, house, hut, branch, jeep, boat, bird, monkey, person, image) |
| `id` | a name (needed for `path` hand-offs, ropes, particles) |
| `x y z` | where its bottom-centre stands. `y` > 0 = above the ground (a bird, a branch) |
| `size` | height in units |
| `color`, `trunk`, `roof`, `skin`, `hair`, `berries`, `snow` | colours (`"#hex"` or a name: red, leaf, sky, mud ...) |
| `pose` | monkey: `hang`, `sit`, `run`. person: `stand`, `wave`, `walk` |
| `view` | jeep: `front` (coming at the camera) or side (default, facing right) |
| `flip` | true = mirror (face left) |
| `stretch` | make it wider (1.5) or thinner (0.7) |
| `seed` | a different hand-painted version of the same thing |
| `from`, `until` | seconds it is on screen (hand a character over between items) |
| `appear` | second it pops in (grows from 0) |
| `path` | keys `{"t", "x", "y", "z", "ease"}`: it moves |
| `act` | `bob`, `bounce`, `sway`, `swing`, `spin`, `pendulum` (+ `amp`, `speed`) |
| `pendulum` | hangs from `"anchor": [x, y, z]` on a vine of `"length"`, swings `amp` degrees; add `"pivot": "top"` |
| `sky` | true = no fog (sun, clouds) |
| `blur` | force a blur radius in px |
| `boil` | false = this item's lines stay still |
| `file` | for `kind: "image"`: the user's own picture next to the film file |

## `scatter`: many of one thing (a forest, a crowd of bushes)

```json
{"kind": "tree", "n": 34, "x": [-70, 90], "z": [26, 80], "size": [7, 11],
 "colors": ["#3f8a3c", "#4f9a3c"], "seed": 21, "avoid_x": [-4, 3], "y": [3, 6]}
```
`avoid_x` keeps a lane clear (the road, the hero). `y` lifts them (hanging leaves in the foreground).
Foreground leaves that "whip past": ferns at z just in front of the camera's path, `y` at camera height, with
`focus_near` set so they blur.

## `strips`: road or river on the ground

```json
{"kind": "road", "color": "#7d5636", "path": [[-90, 17, 5], [0, 16.5, 5.5], [90, 15, 5]]}
```
`path` = centre line points `[x, z, width]`. `kind`: `road` (wheel ruts) or `river` (moving light streaks).

## `ropes`: a vine / rope from a fixed point to an item
`{"from": [x, y, z], "to": "monkey", "color": "#6b5a2e", "width": 0.07, "until": 4.2}`

## `particles`: mud, splash, dust, leaves
```json
{"from": "jeep", "t0": 2, "t1": 8, "rate": 26, "life": 0.7, "color": "#6e4a2c",
 "vel": [-3, 2.4, 0], "spread": [1.2, 1, 0.6], "area": [1.6, 0.1, 0.6], "gravity": 9, "size": 1.3}
```
Or `"at": [x, y, z]` instead of `from` for a burst at one place (leaves when something lands).

## `text`: optional words on screen
`{"t": 1.0, "d": 2.0, "text": "THE CHASE", "pos": "top|center|bottom", "size": 0.08, "color": "#ffffff"}`
Only when the user asked for words on screen.

## Sound (the user's own files only)
- `"voice": "voice.m4a"`: their own recording, levelled.
- `"music": "song.mp3"`, `"music_start": 16.0` (seconds into the song), `"music_db": -24`: ducked under the voice.
- `"sfx": [{"t": 3.4, "file": "splash.wav", "from": 0, "len": 1.0, "db": -20}]`.
- No sound keys = a silent video.

## Tricks that make it feel alive
- Something new every ~2 s: a camera key, a path, an `act`, particles, an item that appears.
- Layer depth: far (mountains z 300, hills 120) → mid (forest 25-80) → action (10-20) → near (ferns 3-12)
  → foreground blur (just in front of the camera). Parallax comes free.
- Hand-off: one character as two items: `until` on the first and `from` on the second at the same second, and the
  second's first `path` key at the first's last position (for a pendulum, compute it, or start the hand-off on a
  whip pan).
- Fake orbit: whip pan (x jumps 10+ units in 0.4 s) and swap a `view: front` item for its side view at the middle.
- Ending: push in (camera z close, slower ease) on the hero.
