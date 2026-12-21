"""An isometric feature matrix. Decorative and independent of sample data."""


def layers():
    items = [
        """<svg viewBox="0 0 310 224" xmlns="http://www.w3.org/2000/svg" aria-hidden="true" class="layers">
    <defs>
      <pattern id="grid" width="16" height="16" patternUnits="userSpaceOnUse"><circle cx="4" cy="4" r="1.1" fill="#6ba6a2" opacity=".54"/></pattern>
      <radialGradient id="fade"><stop stop-color="white"/><stop offset="1" stop-color="black"/></radialGradient>
      <mask id="vignette"><ellipse cx="155" cy="112" rx="155" ry="112" fill="url(#fade)"/></mask>
      <linearGradient id="glass" x2=".8" y2="1"><stop stop-color="#f3fffe"/><stop offset="1" stop-color="#85ecdb"/></linearGradient>
      <linearGradient id="edge"><stop stop-color="#15c6b8"/><stop offset=".5" stop-color="#0e8e87"/><stop offset=".51" stop-color="#086c6b"/><stop offset="1" stop-color="#17b2a1"/></linearGradient>
      <linearGradient id="base" x2=".9" y2=".6"><stop stop-color="#179a90"/><stop offset="1" stop-color="#045359"/></linearGradient>
      <filter id="shadow" x="-60%" width="220%" y="-70%" height="270%"><feGaussianBlur stdDeviation="9"/></filter>
    </defs>
    <rect width="310" height="224" fill="url(#grid)" mask="url(#vignette)"/>
    <g fill="none" stroke="#52b8af" opacity=".55" stroke-dasharray="3 4">
    <path d="M22 72l208 108M80 43l204 105M285 75L76 182M223 46L18 151M49 51v112M261 51v112M155 8v207"/></g>
    <path d="m52 160 103-45 103 45-103 52Z" fill="#0c938a" opacity=".22" filter="url(#shadow)"/>"""
    ]
    diamond = "M-102 -3 -6 -53Q0-56 6-53L102-3Q108 0 102 3L6 53Q0 56-6 53L-102 3Q-108 0-102-3Z"
    for level, y in enumerate([150, 106, 62]):
        items.append(f'<g transform="translate(155 {y})">')
        items.append(
            f'<path d="{diamond}" transform="translate(0 5)" fill="url(#edge)" stroke="#0c928a"/>'
        )
        items.append(
            f'<path d="{diamond}" fill="url(#{"glass" if level else "base"})" fill-opacity="{[1, 0.89, 0.97][level]}" stroke="#0da899" stroke-width="1.2"/>'
        )
        items.append(
            f'<path d="{diamond}" transform="scale(.95)" fill="none" stroke="#f4ffff" opacity=".6"/>'
        )
        items.append('<g transform="matrix(1 .52 -1 .52 0 0)">')
        for col in range(8):
            focus = col in (1, 4, 6)
            x = col * 11 - 38.5
            if focus and level < 2:
                items.append(
                    f'<rect x="{x - 4.7}" y="-43.5" width="9.4" height="87" rx="2.8" fill="{["#5affe4", "#13ab97"][level]}" opacity=".35"/>'
                )
            for row in range(8):
                selected = (row, col) in [(1, 1), (4, 6), (6, 4)]
                tone = [
                    "#76ffe6" if focus else "#427f82",
                    "#00897d" if focus else "#86cfc6",
                    "#0c9d91" if focus else "#52c9bf",
                ][level]
                if selected:
                    tone = "#ffab3d"
                r = 3.45 if selected else (2.65 if focus else 2.2)
                items.append(f'<circle cx="{x}" cy="{row * 11 - 38.5}" r="{r}" fill="{tone}"/>')
        items.append("</g></g>")
    return "".join(items) + "</svg>"
