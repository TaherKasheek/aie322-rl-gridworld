"""
Pygame renderer for the gridworld.

Draws the grid, coins, traps, goal and agent, optional policy arrows for the
current coin mask, and an information panel on the right (title, counters
and an optional mini learning curve). It can render to a window or to an
off-screen surface, so the same code produces the live demo and the
recorded GIF/MP4 videos.
"""

from __future__ import annotations

import numpy as np
import pygame

from .draw import AGENT, COIN, GOAL, INK, INK_2, SURFACE, TRAP, WALL

GRID_LINE = (217, 216, 211)
PANEL_BG = (243, 242, 238)
START_BG = (205, 226, 251)


def hex2rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


class Renderer:
    def __init__(self, env, cell: int = 64, panel: int = 300, window: bool = False, caption="Gridworld"):
        pygame.init()
        self.env, self.cell, self.panel = env, cell, panel
        self.grid_w, self.grid_h = env.width * cell, env.height * cell
        self.size = (self.grid_w + panel, self.grid_h + 2 * 16)
        if window:
            self.screen = pygame.display.set_mode(self.size)
            pygame.display.set_caption(caption)
        else:
            self.screen = pygame.Surface(self.size)
        self.window = window
        fonts = "segoeui,arial,helvetica,dejavusans"
        self.f_title = pygame.font.SysFont(fonts, 20, bold=True)
        self.f_text = pygame.font.SysFont(fonts, 16)
        self.f_small = pygame.font.SysFont(fonts, 13)
        self.f_cell = pygame.font.SysFont(fonts, int(cell * 0.36), bold=True)

    # ------------------------------------------------------------------
    def _cell_rect(self, r, c):
        return pygame.Rect(c * self.cell, 16 + r * self.cell, self.cell, self.cell)

    def _center(self, r, c):
        rect = self._cell_rect(r, c)
        return rect.center

    def _arrow(self, r, c, a, color, scale=1.0):
        cx, cy = self._center(r, c)
        L = self.cell * 0.28 * scale
        d = [(0, -1), (1, 0), (0, 1), (-1, 0)][a]
        tip = (cx + d[0] * L, cy + d[1] * L)
        tail = (cx - d[0] * L * 0.6, cy - d[1] * L * 0.6)
        pygame.draw.line(self.screen, color, tail, tip, max(2, int(2 * scale)))
        px, py = -d[1], d[0]
        h = self.cell * 0.11 * scale
        pygame.draw.polygon(self.screen, color, [tip, (tip[0] - d[0] * h + px * h, tip[1] - d[1] * h + py * h),
                                                 (tip[0] - d[0] * h - px * h, tip[1] - d[1] * h - py * h)])

    def draw(self, state: int, policy_states=None, title="", lines=(), curve=None, trail=()):
        """Render one frame.

        policy_states : array (n_states,) of greedy actions, drawn as faint arrows
        lines         : list of text lines for the side panel
        curve         : optional dict(x, y, current_x, y_ref, label) for a mini chart
        trail         : recent (row, col) positions, drawn as a fading path
        """
        env, scr = self.env, self.screen
        scr.fill(hex2rgb(SURFACE))
        r0, c0, mask = env.decode(state)
        # --- cells ---
        for r in range(env.height):
            for c in range(env.width):
                rect = self._cell_rect(r, c)
                pos = (r, c)
                color = hex2rgb(SURFACE)
                if pos in env.walls:
                    color = hex2rgb(WALL)
                elif pos in env.traps:
                    color = hex2rgb(TRAP)
                elif pos == env.goal:
                    color = hex2rgb(GOAL)
                elif pos == env.start:
                    color = START_BG
                pygame.draw.rect(scr, color, rect)
                pygame.draw.rect(scr, GRID_LINE, rect, 1)
                label = "T" if pos in env.traps else ("G" if pos == env.goal else ("S" if pos == env.start else ""))
                if label:
                    txt = self.f_cell.render(label, True, (255, 255, 255) if label != "S" else hex2rgb(INK))
                    scr.blit(txt, txt.get_rect(center=rect.center))
        # --- policy arrows for the current coin mask ---
        if policy_states is not None:
            for r in range(env.height):
                for c in range(env.width):
                    if (r, c) in env.walls or (r, c) in env.traps or (r, c) == env.goal:
                        continue
                    a = int(policy_states[env.encode(r, c, mask)])
                    self._arrow(r, c, a, (190, 189, 183), 0.8)
        # --- coins not yet collected ---
        for pos, bit in env.coin_bit.items():
            if not mask & bit:
                pygame.draw.circle(scr, hex2rgb(COIN), self._center(*pos), int(self.cell * 0.22))
                pygame.draw.circle(scr, (255, 255, 255), self._center(*pos), int(self.cell * 0.22), 2)
        # --- trail and agent ---
        trail = list(trail)
        if len(trail) > 1:
            pts = [self._center(r, c) for r, c in trail]
            pygame.draw.lines(scr, (134, 182, 239), False, pts, 4)
        pygame.draw.circle(scr, hex2rgb(AGENT), self._center(r0, c0), int(self.cell * 0.3))
        pygame.draw.circle(scr, (255, 255, 255), self._center(r0, c0), int(self.cell * 0.3), 3)

        # --- side panel ---
        x0 = self.grid_w + 16
        pygame.draw.rect(scr, PANEL_BG, pygame.Rect(self.grid_w, 0, self.panel, self.size[1]))
        y = 18
        if title:
            scr.blit(self.f_title.render(title, True, hex2rgb(INK)), (x0, y))
            y += 32
        for ln in lines:
            scr.blit(self.f_text.render(ln, True, hex2rgb(INK_2)), (x0, y))
            y += 22
        if curve is not None:
            self._mini_chart(pygame.Rect(x0, y + 34, self.panel - 32, self.size[1] - y - 60), curve)
        if self.window:
            pygame.display.flip()
        return scr

    def _mini_chart(self, rect, curve):
        scr = self.screen
        xs, ys = np.asarray(curve["x"], float), np.asarray(curve["y"], float)
        lo, hi = curve.get("ylim", (min(ys.min(), -60), max(ys.max(), 15)))
        pygame.draw.rect(scr, hex2rgb(SURFACE), rect)
        pygame.draw.rect(scr, GRID_LINE, rect, 1)

        def to_px(x, y):
            px = rect.left + 6 + (x - xs.min()) / max(1e-9, xs.max() - xs.min()) * (rect.width - 12)
            py = rect.bottom - 6 - (y - lo) / (hi - lo) * (rect.height - 12)
            return px, py

        if "y_ref" in curve:
            yr = to_px(xs.min(), curve["y_ref"])[1]
            pygame.draw.line(scr, hex2rgb("#2a78d6"), (rect.left + 4, yr), (rect.right - 4, yr), 1)
            scr.blit(self.f_small.render("optimum (VI)", True, hex2rgb("#2a78d6")), (rect.right - 90, yr + 3))
        done = xs <= curve["current_x"]
        if done.sum() >= 2:
            pygame.draw.lines(scr, hex2rgb(curve.get("color", "#eb6834")), False,
                              [to_px(x, y) for x, y in zip(xs[done], ys[done])], 3)
        cx = to_px(curve["current_x"], 0)[0]
        pygame.draw.line(scr, (150, 150, 150), (cx, rect.top + 4), (cx, rect.bottom - 4), 1)
        scr.blit(self.f_small.render(curve.get("label", ""), True, hex2rgb(INK_2)), (rect.left, rect.top - 20))

    def to_image(self):
        """Current frame as a PIL image (for GIF/MP4 export)."""
        from PIL import Image
        raw = pygame.image.tostring(self.screen, "RGB")
        return Image.frombytes("RGB", self.size, raw)

    def close(self):
        pygame.quit()
