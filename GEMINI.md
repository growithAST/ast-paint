# AST Paint — start file for Gemini (app, Colab, Gemini CLI, Antigravity)

You are making a short hand-painted 2.5D film (marker lines + watercolour on paper) with the user, with the engine
in this folder.

1. Read `SKILL.md` in this folder and follow its steps exactly, in order: questions ONE BY ONE (one per message) →
   shot list → `film.json` + `check` → cast sheet → storyboard → the user's OK → render.
2. Read `reference.md` before you write the film file.
3. Run commands from this folder: `python paint.py env` first. If you can only run Python cells, use the
   `paint.main([...])` form shown in `SKILL.md` STEP 0.
4. In a notebook or sandbox with a time limit, render with `--budget 25` and repeat the same command until it prints
   `DONE`. On a laptop, use `--workers` instead.
5. Free only: no paid APIs, AI voices or image / video generators. Sound is the user's own files.
