---
title: printein
emoji: 🧬
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
short_description: Turn PDB/mmCIF structures into multi-part 3D prints
---

# printein

Turn any PDB or mmCIF structure into multi-part, support-minimized 3D prints with bespoke display stands.

Developed as part of the **[Hauser Group](https://hausergroup.org/)** (Pharmacoinformatics) and the **[Center for Pharmaceutical Data Science Education (CPDSE)](https://cpdse.dk/)**, Department of Drug Design and Pharmacology, University of Copenhagen.

**printein** is built directly on [pdb2print](https://github.com/davidtheadmin/pdb2print) (MIT License, Copyright © 2026 David Häckes) — sharing the same core molecular surface, ribbon, DNA helix, manifold repair, and 3MF export engine — extended with:

- **Physics-based support-minimizing auto-orientation** (100% pure 3D rotation preserving full geometry integrity, overhang threshold slider, and per-part overhang reduction stats)
- **Interlocking 2-piece detachable splitting** (flat-cut clamshell halves with printable D-keyed alignment/retention pins requiring zero magnets, or optional press-fit magnets)
- **HETATM ligand picker** & **CPK element colouring** synced with stand plaque legends
- **Selectable stand baseplate silhouettes** (Rectangle, Oval, Pill, Octagon, Arch), weight-balance analysis, floating-part support pillars, and customizable plaque layouts
- **Separated-plate export & 4-panel `ASSEMBLY_GUIDE.png`**

## Quick start (local server)

```bash
.venv/bin/uvicorn server:app --host 127.0.0.1 --port 7860
```

Open `http://127.0.0.1:7860`.

## Licence

MIT License — see [LICENSE](LICENSE). Built upon [pdb2print](https://github.com/davidtheadmin/pdb2print).
