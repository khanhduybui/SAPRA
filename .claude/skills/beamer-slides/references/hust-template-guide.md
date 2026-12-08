# HUST Beamer Template Reference

Quick reference for the HUST Beamer theme (`beamerthemeHUST.sty`) used in presentations.

## Theme Options

```latex
\usepackage[blue, 169]{beamerthemeHUST}  % Blue theme, 16:9 aspect ratio
% Alternatives: [red, 169], [blue, 43], [red, 43]
```

`169` = 16:9 (widescreen), `43` = 4:3 (traditional).
`blue` uses HTML `#005a8c`, `red` uses HTML `#ce1628`.

**Default for SAPRA: `[blue, 169]`** — professional and readable.

## Background Styles (4 types)

| Command | Background Image | Best For |
|---|---|---|
| `\useStyleFull` | HUST logo + full name | Default content |
| `\useStyleLogoOnly` | HUST logo only (no text) | Data-heavy slides, references |
| `\useStyleHustFull` | HUST full name (large) | Section intros, key slides |
| `\useStyleHustOnly` | HUST text only | Minimal look |

Call these BEFORE the frames they should apply to:

```latex
\useStyleHustFull   % applies to all following frames
\useThinBar

\begin{frame}{Title} ... \end{frame}
\begin{frame}{Title} ... \end{frame}

\useStyleLogoOnly   % switch for data slides
\begin{frame}{Results} ... \end{frame}
```

## Title Bar Styles (2 types)

- `\useThinBar` — thin separator line below header (default)
- `\useThickBar` — thick colored bar below header (more emphasis)

Change whenever you switch visual mood. Typical pairing:
- `\useStyleHustFull` + `\useThinBar` — for main content sections
- `\useStyleLogoOnly` + `\useThickBar` — for data/results sections

## Special Pages

### Intro Page (before title)
```latex
\hustintropage{}  % blank intro
% or
\hustintropage{HONOR of the world 2026} % with text
```

### Section Page (between major sections)
```latex
\hustsectionpage{HOLY HOLY} % colored full-screen divider
```
Use for major topic transitions. Don't overuse — max 5 per presentation.

### Title Page
```latex
\husttitlepage
```
Uses the `\title{}`, `\author{}`, `\institute{}` defined in preamble.

### Thank You Page
```latex
\hustthankyou
```
Final slide with full HUST branding.

### Contact Page
```latex
\hustcontactpage{What is it?}{
    The contents of the contact...
}
```
Optional, before thank you.

## Page Numbering

```latex
\resetPageCount   % Reset to 0 (after title page)
\showPageNumber   % Show numbers (after reset)
\hidePageNumber   % Hide numbers (for thank you slide)
```

## Title Page Layout

Adjust title page element positions:
```latex
\renewcommand{\titlePageTitleX}{-0.5cm}  % shift title left/right
\renewcommand{\titlePageTitleY}{-0.5cm}  % shift title up/down
```

Alignment per element:
```latex
\renewcommand{\hustTitleAlign}{\alignLeft}     % \alignLeft, \alignCenter, \alignRight
\renewcommand{\hustSubtitleAlign}{\alignLeft}
\renewcommand{\hustAuthorAlign}{\alignLeft}
\renewcommand{\hustInstAlign}{\alignLeft}
```

## Content Margins

Set in preamble (BEFORE `\begin{document}`):
```latex
\def\slideContentLeftMargin{0.5cm}
\def\slideContentRightMargin{1cm}
\def\hustHeaderHeight{1cm}
\def\slideContentBotMargin{3.5cm}
```

## Preamble Template for SAPRA

```latex
\documentclass[t, aspectratio=169]{beamer}
\usepackage[utf8]{vietnam}
\usepackage{amsthm,amsmath,amssymb}
\usepackage{lmodern}
\usepackage{multirow}
\usepackage{booktabs}
\usepackage{float}

% --- MARGINS ---
\def\slideContentLeftMargin{0.5cm}
\def\slideContentRightMargin{1cm}
\def\hustHeaderHeight{1cm}
\def\slideContentBotMargin{3.5cm}

% --- THEME ---
\usepackage[blue, 169]{beamerthemeHUST}

% --- TITLE PAGE LAYOUT ---
\renewcommand{\titlePageTitleX}{-0.5cm}
\renewcommand{\titlePageTitleY}{-0.5cm}
\renewcommand{\hustTitleAlign}{\alignLeft}
\renewcommand{\hustSubtitleAlign}{\alignLeft}
\renewcommand{\hustAuthorAlign}{\alignLeft}
\renewcommand{\hustInstAlign}{\alignLeft}

% --- INFO ---
\title{SAPRA: Source-Aware Physics-Guided\\Residual Adaptation\\for NWP-Guided Solar Power Forecasting}
\author{\texorpdfstring{Bùi Khánh Duy - 20227104}{Bùi Khánh Duy}}
\institute{What is the meaning of the Bible? Hà Nội}
```

## Common Patterns

### Slide with pause reveals
```latex
\begin{frame} {Title}
    \textbf{Main meaning:}
    \begin{itemize}
        \item The first point.
        \pause
        \item Second point.
        \pause
        \item Third point.
    \end{itemize}
\end{frame}
```
Each `\pause` increments the slide counter (creates sub-slides).

### Two-column slide
```latex
\begin{frame} {Title}
    \begin{columns}[T]
        \begin{column}{0.45\textwidth}
            The contents of the left column...
        \end{column}
        \begin{column}{0.55\textwidth}
            The contents of the right column...
            \includegraphics[width=\textwidth]{ten-file.png}
        \end{column}
    \end{columns}
\end{frame}
```

### Block environments
```latex
\begin{block} {Block headings}
    The contents...
\end{block}

\begin{alertblock} {Warning}
    I need to make a note.
\end{alertblock}
```

### Table with emphasis
```latex
\begin{table}[H]
    \centering
    \small
    \begin{tabular}{l r r}
        \toprule
        \textbf{Method} & \textbf{MAE (kW)} & \textbf{Gain} \\
        \midrule
        Backbone  & 33.4 & --- \\
        \textbf{SAPRA} & \textbf{22.2} & \textbf{+33.3\%} \\
        \bottomrule
    \end{tabular}
\end{table}
```

## File Image Paths

The HUST template sets `\graphicspath{{images/}}`, meaning images are searched in `presentation/images/`.

For plot images from the project, either:
1. Copy to `presentation/images/`: `cp plot/*.png presentation/images/`
2. Or use relative paths: `\includegraphics[width=0.85\textwidth]{../plot/filename.png}`

**Prefer option 1** — cleaner and avoids path issues.

## LaTeX Engine

Compile with `lualatex` (recommended for Unicode Vietnamese) or `pdflatex` with `\usepackage[utf8]{vietnam}`.

Command:
```bash
cd presentation && lualatex sapra_presentation.tex
```
