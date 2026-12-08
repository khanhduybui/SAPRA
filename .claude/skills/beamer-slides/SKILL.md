---
name: beamer-slides
description: >
  Build an English LaTeX Beamer presentation for a SAPRA research seminar.
  Use for requests to create a SAPRA slide deck, conference talk, or Beamer
  presentation from the existing manuscript. Follow the HUST Beamer template
  and verify each result against the manuscript and experiment artifacts.
---

# SAPRA Beamer presentation

Create a concise talk from the SAPRA manuscript and code. Use the existing 16:9 HUST theme and keep the code, equations, and result tables consistent with the paper.

## 1. Read the source material

- Read the current manuscript in report/report.tex and the public experiment notes in code/paper/README.md.
- Read presentation/Slide_HUST.tex, presentation/beamerthemeHUST.sty, and the template guide in this skill.
- Verify architecture details against docs/SAPRA_ARCHITECTURE.md and code/adapter/spara.py.
- Collect the approved author details, site names, figures, baseline definitions, metrics, and horizons. Keep results from older experiments separate from the current evaluation.

## 2. Draft the talk in five sections

Use five parallel content agents when available. Supply each agent with the relevant material and ask for Beamer frames.

1. **Motivation.** Explain the problem, why recent SCADA alone misses future weather, and what frozen-backbone post-processing adds.
2. **Data.** Introduce Site VN and DKASC, distinguish their SCADA and NWP coverage, and explain chronological splits and forecast windows.
3. **Method.** Show the output-level architecture, NWP calibrator, 24-hour routing, source weighting, hourly residual, and physical projection. Explain peak-weighted pinball loss and the other loss terms.
4. **Results.** Define Raw and Backbone+Physics before reporting gains. Present the main comparisons, component ablations, and one case study. Put units and denominators on the slide.
5. **Conclusions.** Summarize the contribution and limitations. Close with references and the contact slide if requested.

## 3. Cross-check

Assign each of the five sections to a different reviewer in a round-robin pass. Review figures and numerical claims against the manuscript, method notation against the implementation, and the talk order against what the audience has already seen. Identify template errors and any statements that need correction before assembly.

## 4. Assemble

- Write the assembled source to presentation/sapra_presentation.tex.
- Use the existing HUST intro, title, section, and closing commands. Keep the aspect ratio and theme consistent with presentation/Slide_HUST.tex.
- Use English text, standard technical terms, and the approved spelling of personal and institutional names.
- Keep frames readable. Place detailed tables in backup frames when needed, and use figures for comparisons that are easier to understand visually.

## 5. Verify

- Build from the presentation directory with XeLaTeX.
- Inspect the resulting PDF for clipped content, missing figures, unreadable labels, and section numbering.
- Confirm that the table of contents follows the slide order and that the figure references resolve.
- Report the slide count, output files, and any remaining verification limits.
