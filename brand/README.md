# Ramo visual identity

The [vector mark](Ramo.svg) traces an R with a shared junction and two endpoints. Use the complete rounded tile for the app icon. Keep the junction and the transparent corners intact at small sizes.

![Ramo](Mark.png)

The [DeepSeek diagram](DeepSeek.svg) illustrates one step of distributed generation. It uses only SVG geometry, text and the Ramo palette. The arrow labels describe payloads before protocol framing.

The [light](Nearby-Light.png) and [dark](Nearby-Dark.png) macOS previews and the [trusted computer sheet](Trusted.png) use the native views with synthetic network, memory and identity data.

| Color | Hex | Role |
| --- | --- | --- |
| Pine | `#103B33` | Mark, titles, high-contrast surfaces |
| Teal | `#087B64` | Actions and active states on light surfaces |
| Mint | `#81F6C4` | Branches and actions on dark surfaces |
| Pale mint | `#E6F8EF` | Selected items and resource summaries |
| Off-white | `#F6F9F6` | Light background |

On macOS use the rounded system design for the wordmark and headings, the standard system face for labels and monospaced digits for live numbers. Windows uses Segoe UI where available. Linux follows the desktop font. Keep native controls and give statuses a text label so color never carries the meaning alone.

The repository includes ready-to-use artwork for all platforms. To regenerate from the SVG on a Mac, run `swift brand/render.swift` at the repository root. This produces the macOS icon set, the Windows icon, the full PNG and a 128-pixel mark for in-app use. No custom font files or network requests are needed.

The [light](Cluster-Light.png) and [dark](Cluster-Dark.png) dashboard previews use synthetic local snapshots. To render them on macOS, set `RAMO_DASHBOARD_PREVIEWS` to an existing empty directory when running `sh macOS/test.sh`. The files are named `compact.png` and `regular.png`.
