from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "figures" / "redesigned_manuscript" / "fig1_vector_icon_pack"

BLUE = "#123E8A"
ORANGE = "#F04B18"
TEAL = "#0C6D68"
DARK = "#263746"
MID = "#8FA0AE"
LIGHT_BLUE = "#EAF1F8"
LIGHT_ORANGE = "#FFF0E9"
WHITE = "#FFFFFF"


def svg(body: str, title: str) -> str:
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128" role="img" aria-labelledby="title">
  <title id="title">{escape(title)}</title>
  <g fill="none" stroke-linecap="round" stroke-linejoin="round">{body}</g>
</svg>\n'''


def L(x1, y1, x2, y2, c=BLUE, w=4, extra=""):
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}" {extra}/>'


def P(d, c=BLUE, w=4, fill="none", extra=""):
    return f'<path d="{d}" stroke="{c}" stroke-width="{w}" fill="{fill}" {extra}/>'


def R(x, y, w, h, c=BLUE, sw=4, fill="none", rx=5, extra=""):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" stroke="{c}" stroke-width="{sw}" fill="{fill}" {extra}/>'


def C(cx, cy, r, c=BLUE, sw=4, fill="none", extra=""):
    return f'<circle cx="{cx}" cy="{cy}" r="{r}" stroke="{c}" stroke-width="{sw}" fill="{fill}" {extra}/>'


def E(cx, cy, rx, ry, c=BLUE, sw=4, fill="none", extra=""):
    return f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" stroke="{c}" stroke-width="{sw}" fill="{fill}" {extra}/>'


def Poly(points, c=BLUE, sw=4, fill="none", extra=""):
    return f'<polygon points="{points}" stroke="{c}" stroke-width="{sw}" fill="{fill}" {extra}/>'


def pv():
    b = [C(92, 25, 9, ORANGE, 3)]
    for x1, y1, x2, y2 in [(92,8,92,2),(92,48,92,42),(75,25,69,25),(115,25,109,25),(80,13,75,8),(104,37,109,42),(104,13,109,8),(80,37,75,42)]:
        b.append(L(x1,y1,x2,y2,ORANGE,3))
    b += [Poly("22,48 92,48 105,91 11,91", BLUE, 4, LIGHT_BLUE), L(34,48,28,91), L(57,48,57,91), L(80,48,87,91), L(17,69,99,69), L(14,82,102,82), L(48,91,44,111), L(72,91,76,111), L(32,111,88,111)]
    return svg("".join(b), "Photovoltaic array")


def wind():
    b = [Poly("57,46 71,46 76,112 52,112", BLUE, 4, LIGHT_BLUE), C(64,42,6, BLUE, 4, WHITE), P("M64 36 C61 17 55 8 47 5 C46 18 50 30 59 39", BLUE, 4, LIGHT_BLUE), P("M70 43 C88 37 100 38 108 44 C97 54 83 54 70 48", BLUE, 4, LIGHT_BLUE), P("M61 48 C51 63 40 69 29 70 C31 57 41 48 58 43", BLUE, 4, LIGHT_BLUE), L(43,112,85,112,BLUE,4)]
    return svg("".join(b), "Wind turbine")


def grid():
    b = [Poly("64,8 28,116 100,116", BLUE, 4), L(64,8,64,116), L(48,30,80,30), L(40,52,88,52), L(34,75,94,75), L(27,98,101,98), L(48,30,88,52), L(80,30,40,52), L(40,52,94,75), L(88,52,34,75), L(34,75,101,98), L(94,75,27,98), L(18,34,48,30), L(80,30,110,34), L(15,34,15,44), L(113,34,113,44)]
    return svg("".join(b), "Power grid")


def chp():
    b = [R(20,38,88,66,DARK,4,"#546574",6), R(34,28,24,10,DARK,3,LIGHT_BLUE,2), R(70,32,19,6,DARK,3,LIGHT_BLUE,2), Poly("72,45 54,72 68,72 55,98 91,64 75,64", ORANGE, 3, ORANGE), P("M26 59 L15 59 L15 45", DARK,4), P("M100 38 L100 24 L111 24",DARK,4)]
    return svg("".join(b), "Combined heat and power unit")


def heat_pump():
    b = [R(31,20,66,90,DARK,4,"#394B59",10), E(64,22,27,7,ORANGE,3,LIGHT_ORANGE), E(64,104,27,7,ORANGE,3,LIGHT_ORANGE), L(37,22,37,104,ORANGE,3), L(91,22,91,104,ORANGE,3), P("M48 75 C42 67 43 58 50 51 C49 61 58 61 58 51 C70 62 71 75 64 83 C76 78 82 67 79 55",ORANGE,3), L(98,50,116,50,ORANGE,4), L(98,80,116,80,ORANGE,4)]
    return svg("".join(b), "Heat pump or boiler")


def battery():
    b = [R(20,33,88,73,DARK,4,LIGHT_BLUE,8), R(36,24,16,9,DARK,3,DARK,2), R(76,24,16,9,DARK,3,DARK,2), Poly("68,43 47,72 62,72 51,96 84,62 69,62", BLUE, 3, BLUE)]
    return svg("".join(b), "Battery storage")


def thermal_storage():
    b = [E(64,24,32,9,ORANGE,4,LIGHT_ORANGE), R(32,24,64,80,ORANGE,4,LIGHT_ORANGE,0), E(64,104,32,9,ORANGE,4,LIGHT_ORANGE), P("M32 49 C47 57 81 57 96 49",ORANGE,3), P("M32 76 C47 84 81 84 96 76",ORANGE,3)]
    return svg("".join(b), "Thermal storage")


def electric_load():
    b = [R(38,20,54,92,BLUE,4,WHITE,0), R(18,48,25,64,BLUE,4,LIGHT_BLUE,0), Poly("38,20 65,8 92,20",BLUE,4,LIGHT_BLUE), L(10,112,106,112,BLUE,4)]
    for x in (48,65,78):
        for y in (37,55,73): b.append(R(x,y,7,9,BLUE,2,LIGHT_BLUE,0))
    for x in (24,34):
        for y in (61,79,97): b.append(R(x,y,5,8,BLUE,2,WHITE,0))
    return svg("".join(b), "Electric load building")


def heat_load():
    b = [R(38,20,54,92,ORANGE,4,WHITE,0), R(18,48,25,64,ORANGE,4,LIGHT_ORANGE,0), Poly("38,20 65,8 92,20",ORANGE,4,LIGHT_ORANGE), L(10,112,106,112,ORANGE,4)]
    for x in (48,65,78):
        for y in (37,55,73): b.append(R(x,y,7,9,ORANGE,2,LIGHT_ORANGE,0))
    for x in (24,34):
        for y in (61,79,97): b.append(R(x,y,5,8,ORANGE,2,WHITE,0))
    b += [P("M50 13 C45 6 50 2 52 0",ORANGE,2),P("M63 10 C58 4 63 1 65 -2",ORANGE,2)]
    return svg("".join(b), "Heat load building")


def load_increase():
    b = [R(17,78,14,30,DARK,3,"#B8C4D0",0), R(40,62,14,46,DARK,3,"#9EACB9",0), R(63,44,14,64,DARK,3,"#7F91A2",0), R(86,25,14,83,DARK,3,"#5D7185",0), P("M15 55 L39 35 L58 43 L95 9",ORANGE,4), Poly("91,8 105,4 101,18",ORANGE,3,ORANGE)]
    return svg("".join(b), "Load increase")


def cold_wave():
    b = [L(39,15,39,80,BLUE,3),L(11,47,67,47,BLUE,3),L(19,27,59,67,BLUE,3),L(19,67,59,27,BLUE,3)]
    for x1,y1,x2,y2 in [(39,15,31,24),(39,15,47,24),(39,80,31,71),(39,80,47,71),(11,47,22,39),(11,47,22,55),(67,47,56,39),(67,47,56,55)]: b.append(L(x1,y1,x2,y2,BLUE,3))
    b += [R(84,19,18,70,DARK,4,WHITE,9),C(93,96,17,DARK,4,LIGHT_BLUE),L(93,35,93,91,BLUE,7)]
    return svg("".join(b), "Cold wave")


def renewable_drop():
    b = [Poly("16,70 61,70 67,96 10,96",BLUE,3,LIGHT_BLUE),L(24,70,20,96,BLUE,2),L(39,70,39,96,BLUE,2),L(54,70,58,96,BLUE,2),L(13,83,64,83,BLUE,2),L(38,61,38,23,BLUE,3),C(38,20,4,BLUE,3,WHITE),P("M38 16 C36 7 32 3 27 2 C27 9 30 14 35 18",BLUE,3,LIGHT_BLUE),P("M42 21 C51 19 57 21 61 25 C55 30 48 28 42 24",BLUE,3,LIGHT_BLUE),P("M35 24 C30 32 24 35 18 35 C19 28 25 23 34 20",BLUE,3,LIGHT_BLUE),L(92,23,92,75,ORANGE,5),Poly("80,65 92,81 104,65",ORANGE,3,ORANGE)]
    return svg("".join(b), "Renewable generation drop")


def equipment_degradation():
    teeth = "64,10 71,19 82,16 85,28 96,31 93,43 102,50 95,60 100,71 89,77 89,89 76,91 70,102 59,97 49,104 41,94 29,95 27,83 16,78 21,67 13,58 22,49 18,37 30,32 33,20 45,22 52,12"
    b = [Poly(teeth,DARK,3,LIGHT_BLUE),C(58,57,23,DARK,4,WHITE),C(58,57,9,DARK,4,LIGHT_BLUE),P("M17 105 L37 87 L54 101 L69 86 L86 104 L103 88 L116 103",BLUE,4)]
    return svg("".join(b), "Equipment degradation")


def compound_stress():
    b = [P("M24 58 C12 58 9 44 18 37 C18 22 35 15 46 25 C56 8 82 15 84 34 C101 32 109 46 102 58 Z",DARK,4,"#B9C7D4"),Poly("59,49 45,72 59,72 50,96 81,64 66,64",BLUE,3,BLUE),P("M17 103 C30 91 47 92 54 101 C61 111 80 112 92 103 C101 96 110 99 116 104",TEAL,3),P("M23 114 C38 104 51 106 59 114 C69 123 89 122 104 113",TEAL,3)]
    return svg("".join(b), "Compound stress")


ICONS = {
    "01_pv.svg": pv,
    "02_wind.svg": wind,
    "03_grid.svg": grid,
    "04_chp.svg": chp,
    "05_heat_pump_boiler.svg": heat_pump,
    "06_battery.svg": battery,
    "07_thermal_storage.svg": thermal_storage,
    "08_electric_load.svg": electric_load,
    "09_heat_load.svg": heat_load,
    "10_load_increase.svg": load_increase,
    "11_cold_wave.svg": cold_wave,
    "12_renewable_drop.svg": renewable_drop,
    "13_equipment_degradation.svg": equipment_degradation,
    "14_compound_stress.svg": compound_stress,
}


def contact_sheet():
    cells = []
    names = [p.stem[3:].replace("_", " ") for p in map(Path, ICONS)]
    for i, (filename, label) in enumerate(zip(ICONS, names)):
        col, row = i % 5, i // 5
        x, y = 20 + col * 185, 30 + row * 185
        cells.append(f'<rect x="{x}" y="{y}" width="160" height="160" rx="10" fill="#FFFFFF" stroke="#D3DAE0"/>')
        cells.append(f'<image href="{filename}" x="{x+28}" y="{y+12}" width="104" height="104"/>')
        cells.append(f'<text x="{x+80}" y="{y+140}" text-anchor="middle" font-family="Arial, sans-serif" font-size="14" fill="{DARK}">{escape(label.title())}</text>')
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 590">
<rect width="960" height="590" fill="#FFFFFF"/>
<text x="20" y="22" font-family="Arial, sans-serif" font-size="17" font-weight="bold" fill="{BLUE}">Fig. 1 editable vector icon set</text>
{''.join(cells)}
</svg>\n'''


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for filename, factory in ICONS.items():
        (OUT / filename).write_text(factory(), encoding="utf-8")
    (OUT / "00_contact_sheet.svg").write_text(contact_sheet(), encoding="utf-8")
    readme = """# Fig. 1 vector icon pack

This pack contains 14 independently editable SVG icons redrawn for the manuscript figure.

- `01`–`09`: Regional electricity–heat system assets.
- `10`–`14`: Distribution-shift scenarios.
- `00_contact_sheet.svg`: linked overview of all icons.

All assets use a transparent background and a 128 × 128 SVG viewBox. The palette is navy `#123E8A`, orange `#F04B18`, teal `#0C6D68`, and neutral engineering greys. No external icon library or stock artwork is used.

SVG files can be edited in Adobe Illustrator, Inkscape, Affinity Designer, PowerPoint, draw.io, or a text editor. When importing into PowerPoint, use **Insert → Pictures → SVG** and then **Convert to Shape** if individual paths need editing.
"""
    (OUT / "README.md").write_text(readme, encoding="utf-8")
    print(f"Wrote {len(ICONS)} SVG icons to {OUT}")


if __name__ == "__main__":
    main()
