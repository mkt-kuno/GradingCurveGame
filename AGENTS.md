# AGENTS.md

## Project Overview

粒度分布ゲーム（Grading Curve Game）- 土質工学メロンゲーム。DEM物理シミュレーション + WebGPU/Canvas2Dレンダリングによるブラウザゲーム。

## Tech Stack

- Runtime: Bun 1.3
- Language: TypeScript (strict, ES2020, target: browser)
- Rendering: WebGPU (fallback: Canvas2D)
- No external dependencies

## Commands

- `bun run build` - Build for production (`bun build src/game.ts --outfile dist/game.js --target browser` + version stamp)
- `bun run serve` - Start local dev server on port 3000
- `bun run dev` - Build & serve
- `bun run typecheck` - `tsc --noEmit`
- `bun run bench` - Headless DEM benchmark / regression check (ms/tick, overlap, settling, determinism hash)

## Architecture

- `src/types.ts` - Shared contracts (RenderState, Renderer, Effect/ScorePopup, ContactVisBuffer)
- `src/game.ts` - Game flow (title/pause/game over, dead-line danger timer, merges, scoring), input, HUD, BGM, layout
- `src/physics.ts` - DEM solver: SoA particle store, contact history table, Verlet neighbour list, merge candidates, contact visualisation buffer
- `src/dem-params.ts` - All DEM parameters (substeps, stiffness, damping, friction, safety nets) with stability notes
- `src/spatial.ts` - Sort-and-sweep broad phase for the neighbour list
- `src/constants.ts` - Particle levels, geometry, shared physics inputs, game timer units
- `src/renderer.ts` - Backend manager: WebGPU -> WebGL -> Canvas2D with runtime fallback (device/context loss); `?renderer=` forces a backend
- `src/renderer-webgpu.ts` / `src/renderer-webgl.ts` / `src/renderer-canvas2d.ts` - Scene backends (background, contact shadows, textured particles)
- `src/textures.ts` - Deterministic procedural texture atlas (sand/gravel/rock materials, CPU mip chain) shared by every backend; sprite cache; particle icons
- `src/overlay.ts` - Shared Canvas2D overlay on top of every backend (force chains, labels, dead line, effects, popups, combo, dim)
- `src/chart.ts` - SVG grading curve (粒径加積曲線), D10/D30/D50/D60, Uc/Uc', simplified JGS 0051 classification
- `src/sfx.ts` - Synthesized Web Audio sound effects + master bus (compressor, master gain) shared with BGM
- `scripts/build.ts` - Post-build: stamps version from package.json into index.html, generates Workbox sw.js
- `scripts/bench-physics.ts` - DEM benchmark
- `server.ts` - Simple Bun static file server (port 3000)
- `index.html` - Game UI (single page, inline CSS, title/pause/confirm/game-over overlays)
- `sw.js` - Service worker for PWA (generated)
- `manifest.json` - PWA manifest

## Layout

- `body.wide` (landscape, w/h >= 1): 3-column grid authored at 1920x1080 (FHD); `--u` = 1 design px scaled to the viewport. `body.short` trims secondary panels for phone landscape.
- `body.tall` (portrait): HUD chips + volume on top, grading chart, action row, board at the bottom (right-thumb reach). Tap/release on the board drops; swipe-down also drops.
- `body.compact` (coarse pointer, min side < 600px) only selects the lighter performance profile.
- Volume pill (`#vol-pill`, mute + slider) is present in every layout; volume uses a Web Audio GainNode (iOS ignores `HTMLMediaElement.volume`).

## Main Loop

- Fixed 60 Hz logical tick (`simTick`) decoupled from rAF: high-refresh displays do not speed up the DEM; backlog capped at 3 ticks/frame.
- Each tick runs a FIXED number of DEM substeps (`PHYS_SUBSTEPS` = 32). Render quality tiers (fps adaptive) never change physics; slow devices run slower, not differently.

## CI/CD

- GitHub Actions: `.github/workflows/deploy.yml`
- Triggers on push to `master` branch
- Deploys to GitHub Pages via `bun run build` + artifact upload

## DEM Contact Models

- Forces/torques are accumulated for all contacts, then integrated (semi-implicit Euler): order independent.
- Deterministic: the solver uses only + - * / and `Math.sqrt` (no transcendental functions, no `Math.random`, no clock), so identical inputs give bitwise-identical states in every JS engine (`bun run bench` prints the hash).
- **Hertz** contact model uses Hertz-Mindlin formulation (nonlinear normal + Mindlin tangential)
- **Hooke** contact model uses linear normal stiffness scaled with contact size (k_n = KN_PER_R * R_eff) + linear tangential spring
- Tangential: incremental spring with history (Cundall-Strack), stored per contact keyed by the pId pair, Coulomb cap with spring rescaling (static -> kinetic transition), plus damping
- Rolling resistance: elastic-plastic spring-dashpot on relative spin `ω_B - ω_A` with a plastic cap
- Walls: same model with `ω=0` and their own history
- No force clamp / unconditional position correction; only a safety net for pathological overlaps (> `DEEP_RATIO` of the smaller radius) that never adds velocity
- Merged particles spawn at the largest radius that fits and grow to full size (`GROW_*`), so merges do not explode
- Merge candidates: every same-level pair touching during the tick (deduplicated)

## Conventions

- Language: Code comments in English, UI text in Japanese/English bilingual
- Version: Managed in `package.json`, stamped into `index.html` by build script
- No linter/formatter configured - maintain existing code style
- No test framework configured