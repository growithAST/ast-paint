# AST Paint — hand-painted 2.5D films from a chat

Marker-pen lines and watercolour washes on paper, a camera that moves through layers of depth, line boil, mud and
leaf particles, your own voice / music. Made by Grow With AST.

- Works in: Claude app (free plan too), Gemini app / Colab, Claude Code, Gemini CLI, Antigravity — phone or laptop.
- Needs: Python with numpy + Pillow (ffmpeg makes MP4 with sound; without it you get .avi or a separate .wav).
- Start: give the AI this folder and say "/ast-paint" (Gemini: "read GEMINI.md and start").
- Your own Brush Maker brush: paste its `brush.add(...)` line when asked.
- Self test: `python paint.py demo --tier lite` renders the 8 s jungle example.
- Laptop: `laptop/brush_lab.html` tries a brush live with the real p5.brush.

Credits: painting ideas from p5.brush by Alejandro Campos Uribe (MIT). See LICENSE.md.
