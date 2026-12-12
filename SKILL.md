---
name: ast-paint
description: Makes a hand-painted 2.5D animated film (marker-pen lines + watercolour washes on paper, a moving camera with real depth / parallax, hand-drawn line boil) from the user's idea or shot list, in a phone or laptop chat app (Claude or Gemini, free plans too, Colab) or a coding agent (Claude Code, Gemini CLI, Antigravity). Reads the user's own Brush Maker brush (brush.add options from p5.brush). Asks the start questions ONE BY ONE, writes or takes the shot list, builds the film file, shows a cast sheet and a storyboard of real frames, renders only after the user's OK. Pure Python (numpy + Pillow; ffmpeg if present). Bundles p5.brush (MIT) for a live brush lab on laptops. Use for "/ast-paint", "hand painted video", "watercolour animation", "marker drawing film", "2.5D parallax painted short", "Brush Maker brush video", or a short story told in a painted look (jungle, village, sea, city, mountains).
---

# AST Paint (by Grow With AST)

You make one short hand-painted film with the user, in this order. **Never skip a step. Never render the final
video before the user says OK to the storyboard.** Talk in the user's language (Hinglish / Hindi / English ...),
short and friendly.

Files: `paint.py` (the whole engine), `reference.md` (the film file: read it before STEP 4),
`examples/jungle_chase.json` (an 8 s example: monkey on a vine, red jeep in the mud, landing on a branch),
`laptop/brush_lab.html` + `laptop/brush.esm.js` (p5.brush, to try a brush live on a laptop), `fonts/`.

---

## STEP 0 — find the engine (silently, before your first answer if you can run code)

1. Find the skill folder: `find / -name paint.py -path "*ast-paint*" 2>/dev/null | head -3`
2. Work in a copy: `mkdir -p /tmp/paint && cp -r <skill folder>/* /tmp/paint/ && cd /tmp/paint`
3. `python paint.py env` once. Remember:
   - `video writer`: **ffmpeg / pyav** = MP4 with sound. **cv2** = MP4 without sound + a .wav. **avi** = .avi with
     sound. If it is not ffmpeg and the sandbox has internet, try `pip install imageio-ffmpeg` and run `env` again.
     Install nothing else.
   - `RECOMMENDED TIER`: use it unless the user asks otherwise (see *Quality*).
4. Free only: no paid APIs, no AI voices, no image or video generators. Pictures are painted by `paint.py` or are
   the user's own files.

**If you can only run Python cells (Gemini app, Colab), not a shell**, use this form for every command:
```python
import sys, os, shutil, glob
src = os.path.dirname(glob.glob("/**/ast-paint/paint.py", recursive=True)[0])   # or where the zip was unpacked
shutil.copytree(src, "/tmp/paint", dirs_exist_ok=True)
os.chdir("/tmp/paint"); sys.path.insert(0, "/tmp/paint")
import paint
paint.main(["env"])     # same words as the shell command, as a list: paint.main(["render", "film.json", "--budget", "25"])
```
`paint.main` returns 0 = done, 1 = film file problems, 3 = PARTIAL (run the same call again).

**No code at all (a chat app that cannot run Python):** say so in one line, still do STEPS 1-4 (the user gets the
film file), and tell them to run it in a free Colab notebook (`AST_Paint_Colab.ipynb`) or on a laptop.

## STEP 1 — the start questions (ONE question per message)

Ask these **one at a time**: one question, wait, then the next. Each message shows `Question N of 8`, the question,
numbered choices and the default in brackets, so the user can answer with a number or "ok". Skip what the user
already said. "baaki default" / "use defaults for the rest" = take every remaining default and list them in one line.

1. **Idea** — what should the film show? (a place + who + what happens). Or reply **"ideas"** and I suggest 5.
2. **Shot list** — you give the beats (like "0-2 s close-up of …, 2-4 s camera pulls back …"), or I write them?
   [I write them]
3. **Shape** — 1) 16:9 YouTube, 2) 9:16 Shorts / Reels, 3) 1:1 square [1]
4. **Length** — 8, 15, 30 or 60 seconds? [15] (one continuous shot works best up to ~20 s; longer = 2-4 shots)
5. **Brush** — 1) the AST marker (ready), 2) my own Brush Maker brush (paste the `brush.add(...)` line) [1]
6. **Look** — paper: 1) warm, 2) white, 3) kraft (brown), 4) night; and colours: bright / soft / sunset / your own
   colours [warm, bright]
7. **Sound** — 1) none, 2) my voice-over, 3) my music, 4) both, 5) my own sound effects too [1]. Their own files
   only (a phone voice memo is fine).
8. **Characters** — 1) built-in painted ones (monkey, person, bird, jeep, boat, house ...), 2) I have my own
   pictures for some (PNG with a transparent background looks best) [1]

Do not ask about the device: you know it from STEP 0. After question 8 say in one line what quality you will use
("Your phone app can make 720p at 30 fps; a laptop can do 1080p at 60 fps").

## STEP 2 — ideas (only if asked)
Five one-line ideas that suit painted 2.5D: a chase, a journey through layers (forest → river → village), a
creature's day, a small event seen big (a raindrop's fall), a before/after of a place. Ask the user to pick.

## STEP 3 — the shot list
Beats of about 2 s each, one camera move and one action per beat, written as a table:
`time | camera | what happens | sound`. One continuous shot unless the length needs more.
If the user gave beats: keep them; only point out what 2.5D cannot do (a thing turning to show its other side) and
how you will do it instead (a whip pan swap, see `reference.md` *Tricks*). Ask "OK?". Change until happy.

## STEP 4 — the film file
1. Read `reference.md`. Start from `examples/jungle_chase.json` when it is close; otherwise write `film.json`.
2. Brush: paste the user's options as JSON into `"brush"` (`weight: 16` stays 16: it is on Brush Maker's 600 px
   canvas). `python paint.py brush film.json` → `brush.jpg`; look at it, show it if they gave their own brush.
3. Build the world in layers (far → near), the camera keys from the shot list, paths / acts for every action,
   particles for mud / water / leaves. Something new every ~2 s.
4. `python paint.py check film.json`. Fix every problem and every note.
5. 9:16 sees much less to the sides than 16:9: in a vertical film keep the hero near the camera's `x` (centre)
   and use height (y) for the story. Never switch an example's format without re-aiming the camera keys.

## STEP 5 — cast sheet (the look of every thing)
`python paint.py cast film.json` → `cast.jpg` (each different thing painted once, numbered). Look first: wrong
colours, a character too plain, a missing prop? Fix (colour, `seed` for another version, `pose`). Show it and ask:
"These are the things I will paint. Change any? (number + what) [ok]". User's own picture → save it next to the
film file and use `{"kind": "image", "file": "<name>.png", ...}`.

## STEP 6 — storyboard (always, before the final render)
`python paint.py board film.json` → `film_storyboard.jpg` (8 real frames). Look at it yourself first: is the hero
on screen and big enough in every beat? Anything blocking the view? The ending readable? Fix and board again.
Then show it and ask "OK to render?". One exact moment: `python paint.py still film.json --t 3.5`.

## STEP 7 — render
`python paint.py render film.json --tier <tier> --out <name>.mp4`
- **Chat-app sandboxes (Claude app, Gemini, Colab): always add `--budget 25`.** A cut-off render resumes: run the
  SAME command again until it prints `DONE` (finished parts and painted pictures are kept).
- **Laptops (Claude Code, Gemini CLI, Antigravity, terminal):** no budget; add `--workers <cores-1>`.
- Send the file. cv2 writer: also send `<name>_sound.wav` and say to join them in CapCut / InShot / VN.
  avi writer: it plays in VLC; any free editor exports MP4.

## STEP 8 — deliver
A title, a 2-line description and 5 hashtags. Credit line if posted: "Painting engine: AST Paint (ideas from
p5.brush by Alejandro Campos Uribe, MIT)".

---

## Quality

**The device decides the size (tier).** `env` measures it:
| tier | short side | fps | for |
|---|---|---|---|
| lite | 540 | 24 | slow sandboxes |
| phone | 720 | 30 | most chat-app sandboxes |
| std | 1080 | 30 | laptops |
| top | 1080 | 60 | laptops with ffmpeg (smooth 60 fps) |

**The AI model decides how rich the film is.** Any model: start from the example, fix what `check` says, show the
board. Strong models (Claude Opus / Sonnet, Gemini Pro): plan depth layers, camera moves that follow the action,
hand-offs, particles on every impact, focus blur in the foreground, and study the board frame by frame before
asking the user.

## Laptop extra: the real p5.brush (optional)
`laptop/brush_lab.html` draws test strokes and washes with the real p5.brush (the Brush Maker library), so the
user can tune a brush live: `cd laptop && python -m http.server 8000`, open `http://localhost:8000/brush_lab.html`,
paste the options, then copy the brush they like into `film.json`. Needs a browser with WebGL2 (not in phone chat
apps or Gemini). The video itself is always made by `paint.py`.

## Never
- No AI voice, cloned voice, paid API or generated images or video. Only painted things and the user's own files.
- Never copy a real show's characters, logo or scenes; the painted look is a genre, the story is the user's.
- Do not skip the cast sheet and the storyboard, and do not render the final video before the user's OK.
