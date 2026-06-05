"""Run the pool heuristic headlessly and generate publishable visuals."""

import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from PIL import Image, ImageDraw, ImageFont
import pygame
import numpy as np

ROOT = Path(__file__).resolve().parent
POOL_DIR = ROOT / "pool"
if str(POOL_DIR) not in sys.path:
    sys.path.insert(0, str(POOL_DIR))

import collisions  # noqa: E402
import config  # noqa: E402
import gamestate  # noqa: E402


FIGURES_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"
SELECTED_LEVELS = [0, 3, 5]
BASE_SEED = 73


def surface_to_image(surface):
    raw = pygame.image.tostring(surface, "RGB")
    image = Image.frombytes("RGB", surface.get_size(), raw)
    return image.resize((800, 400), Image.Resampling.BICUBIC)


def annotate(image, text):
    image = image.copy()
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    padding = 12
    text_bbox = draw.multiline_textbbox((0, 0), text, font=font)
    box_width = text_bbox[2] - text_bbox[0] + padding * 2
    box_height = text_bbox[3] - text_bbox[1] + padding * 2
    draw.rounded_rectangle((10, 10, 10 + box_width, 10 + box_height), radius=10, fill=(0, 0, 0))
    draw.multiline_text((10 + padding, 10 + padding), text, fill=(255, 255, 255), font=font)
    return image


def save_contact_sheet(level, frames):
    cards = [annotate(image, label) for label, image in frames]
    width, height = cards[0].size
    sheet = Image.new("RGB", (width * 2, height * 2 + 50), (245, 247, 250))
    positions = [(0, 50), (width, 50), (0, height + 50), (width, height + 50)]
    for card, pos in zip(cards, positions):
        sheet.paste(card, pos)

    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    title = f"Pool agent level {level}: heuristic shot-selection progression"
    draw.text((18, 18), title, fill=(20, 20, 20), font=font)
    out_path = FIGURES_DIR / f"level_{level}_contact_sheet.png"
    sheet.save(out_path)
    return out_path


def save_gif(level, frames):
    gif_frames = [annotate(frame, f"Level {level}") for frame in frames]
    out_path = FIGURES_DIR / f"level_{level}_simulation.gif"
    gif_frames[0].save(
        out_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=640,
        loop=0,
        optimize=True,
    )
    return out_path


def capture_visual_frame(game):
    game.redraw_all(update=False)
    return surface_to_image(game.canvas.surface)


def run_level(level, render=False, capture=False, max_gif_frames=36):
    random.seed(BASE_SEED + level)
    np.random.seed(BASE_SEED + level)
    max_tries = 30 - 2 * level
    game = gamestate.GameState(render=render)
    game.start_pool(level=level)

    stats = {
        "level": level,
        "max_tries": max_tries,
        "tries": 0,
        "passed": False,
        "captured": capture,
    }
    gallery_frames = []
    gif_frames = []
    settle_capture_done = False

    if capture:
        gallery_frames.append(("Initial layout", capture_visual_frame(game)))

    events = {"closed": False, "quit_to_main_menu": False}
    while not (events["closed"] or game.is_game_over or events["quit_to_main_menu"]):
        if stats["tries"] > max_tries:
            break

        collisions.resolve_all_collisions(game.balls, game.holes, game.table_sides)
        game.redraw_all(update=False)

        if capture and len(gif_frames) < max_gif_frames and len(gif_frames) % 2 == 0:
            gif_frames.append(surface_to_image(game.canvas.surface))

        if game.all_not_moving():
            if capture and stats["tries"] > 0 and not settle_capture_done:
                gallery_frames.append(("After first shot settles", capture_visual_frame(game)))
                settle_capture_done = True

            game.check_pool_rules()
            if game.is_game_over:
                break

            game.cue.make_visible(game.current_player)
            game.cue.update_cue(game, None, 0, False)

            if capture and stats["tries"] == 0:
                gallery_frames.append(("First shot aim", capture_visual_frame(game)))

            game.cue.ball_hit()
            stats["tries"] += 1

            if capture and len(gif_frames) < max_gif_frames:
                gif_frames.append(capture_visual_frame(game))

    stats["passed"] = game.is_game_over and stats["tries"] <= max_tries
    if capture:
        final_label = "Solved state" if stats["passed"] else "Failure state"
        gallery_frames.append((final_label, capture_visual_frame(game)))

    pygame.quit()
    return stats, gallery_frames, gif_frames


def collect_overall_stats():
    level_stats = []
    marks = 0.0
    mark_weights = [0.4] * 3 + [0.6] * 4 + [0.8] * 3
    started = time.time()

    for level in range(config.num_levels):
        stats, _, _ = run_level(level, render=False, capture=False)
        level_stats.append(stats)
        if stats["passed"]:
            marks += mark_weights[level]

    elapsed = time.time() - started
    passed = sum(1 for stat in level_stats if stat["passed"])
    mean_tries = sum(stat["tries"] for stat in level_stats) / len(level_stats)
    return {
        "levels_passed": passed,
        "total_levels": len(level_stats),
        "mean_tries": round(mean_tries, 2),
        "marks": round(marks, 1),
        "marks_out_of": round(sum(mark_weights), 1),
        "total_runtime_seconds": round(elapsed, 2),
        "level_stats": level_stats,
    }


def write_results_markdown(summary, gif_path):
    level_table = [
        "| Level | Max tries | Actual tries | Status |",
        "| --- | ---: | ---: | --- |",
    ]
    for stat in summary["level_stats"]:
        status = "Pass" if stat["passed"] else "Fail"
        level_table.append(
            f"| {stat['level']} | {stat['max_tries']} | {stat['tries']} | {status} |"
        )

    lines = [
        "# Pool Agent Results",
        "",
        "These visuals and stats were generated by running the heuristic pool agent headlessly through the original pygame simulator.",
        "",
        "## Summary",
        "",
        f"- Levels passed: `{summary['levels_passed']} / {summary['total_levels']}`",
        f"- Mean tries per level: `{summary['mean_tries']}`",
        f"- Marks-equivalent score from the coursework harness: `{summary['marks']} / {summary['marks_out_of']}`",
        f"- Total evaluation runtime: `{summary['total_runtime_seconds']}s`",
        f"- Deterministic seed base: `{BASE_SEED}`",
        "",
        "## Per-level summary",
        "",
        *level_table,
        "",
        "## Visual artifacts",
        "",
        f"![Representative pool simulation](figures/{gif_path.name})",
        "",
    ]

    for level in SELECTED_LEVELS:
        lines.extend(
            [
                f"### Level {level}",
                "",
                f"![Level {level} contact sheet](figures/level_{level}_contact_sheet.png)",
                "",
            ]
        )

    lines.extend(
        [
            "## Notes",
            "",
            "- The policy is heuristic rather than learned: it scores candidate shots using geometry and shot difficulty.",
            "- The visuals are useful because they make the agent contribution tangible even though this subproject is not a full RL training setup.",
            "- The checked-in summary uses a fixed seed base for reproducibility, while the original coursework harness can vary slightly across runs.",
            "",
        ]
    )
    (ROOT / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    FIGURES_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    summary = collect_overall_stats()
    gif_path = None

    for level in SELECTED_LEVELS:
        _, gallery_frames, gif_frames = run_level(level, render=True, capture=True)
        if len(gallery_frames) == 4:
            save_contact_sheet(level, gallery_frames)
        if level == 3 and gif_frames:
            gif_path = save_gif(level, gif_frames[:24])

    (RESULTS_DIR / "performance_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_results_markdown(summary, gif_path)


if __name__ == "__main__":
    main()
