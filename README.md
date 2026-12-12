<div align="center">

<img src="icons/printein-mark.svg" alt="printein logo" width="84" />

# printein

**Free, open-source PDB/mmCIF-to-3D-print preparation tool for the lab.**

Turn protein complexes, DNA/RNA helices, and bound ligands into watertight multi-material prints with custom display stands.<br />
Opens `.pdb`, `.cif`, `.mmcif`, and `.bcif` files; exports multi-colour `.3mf`, per-chain `.stl`, and `ASSEMBLY_GUIDE.png`.<br />
Built by the **[Hauser Group](https://hausergroup.org/)** & **[CPDSE](https://cpdse.dk/)** at the University of Copenhagen.

[![Version](https://img.shields.io/badge/version-v1.3.0-1E4FC2?style=flat-square)](CITATION.cff)
[![Python](https://img.shields.io/badge/Python-3.10%2B-1E4FC2?style=flat-square)](requirements.txt)
[![Docker](https://img.shields.io/badge/Docker-ready-178553?style=flat-square)](Dockerfile)
[![Platform](https://img.shields.io/badge/runs%20on-macOS%20%C2%B7%20Linux%20%C2%B7%20Docker-555555?style=flat-square)](#quick-start)
[![License](https://img.shields.io/badge/license-MIT-555555?style=flat-square)](LICENSE)
[![Engine](https://img.shields.io/badge/engine-pdb2print-555555?style=flat-square)](https://github.com/davidtheadmin/pdb2print)

[hausergroup.org](https://hausergroup.org/) · [cpdse.dk](https://cpdse.dk/) · [Quick Start](#quick-start) · [3-Step Workflow](#3-step-workflow) · [Self-Hosting](#self-hosting) · [Licence](#attribution--licence)

</div>

---

## 3-Step Workflow

1. **Protein preparation** — Load any 4- or 12-character PDB code (or upload a coordinate file), choose Surface / Cartoon / Tubes for proteins, Surface / Tube-slab for DNA/RNA, selectively pick HETATMs with optional CPK colouring, set physical scale (`mm/Å`), and configure snap-fit lock-and-key pegs or press-fit magnet joints.
2. **Display stand** — Orbit the intact complex to your desk pose, lock the view, pick from five baseplate silhouettes (**Rect**, **Oval**, **Pill**, **Octagon**, **Arch**), customize column styles and pinned residue pillars, and preview plaque lettering & chain legends in real time.
3. **Printing settings** — Lay separated chains and stand flat on `z = 0` with physics-based overhang auto-orientation, and optionally divide interlocking or bulky protein chains into two flat-cut halves with printable D-keyed alignment pins (no magnets required) or press-fit magnets—preserving Step 2 stand cradles untouched.

## Features

- **Watertight multi-material geometry:** Guaranteed 2-manifold repair, minimum wall enforcement, and selective chain / joint overrides before slicing.
- **Ligand & buried-pocket tools:** Interactive HETATM picker filtering buffer additives, CPK element-colour 3MF export synced to stand legends, and buried-ligand handling (`Warn`, `Split host`, `Carve channel`).
- **Print-efficiency tools:** 3D overhang-minimizing pure rigid orientation (`PARTS.txt` stats), separated print-plate `.3mf` + individual centred parts, and 4-panel visual `ASSEMBLY_GUIDE.png`.

## Quick Start

### Local Python

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements-server.txt
.venv/bin/uvicorn server:app --host 127.0.0.1 --port 7860
```

Open `http://127.0.0.1:7860` in your browser.

### Docker (Standalone)

```bash
docker build -t printein .
docker run --rm -p 7860:7860 printein
```

## Self-Hosting

Production deployment with automatic Let's Encrypt HTTPS via Caddy lives in [`deploy/`](deploy):

1. Point your domain (for example `printein.hausergroup.org`) at your Linux VM or VPS in DNS.
2. Set the hostname in [`deploy/Caddyfile`](deploy/Caddyfile).
3. Start the stack:

```bash
cd deploy
docker compose up -d --build
```

## Attribution & Licence

- **Research group:** Developed as part of the **[Hauser Group](https://hausergroup.org/)** (Pharmacoinformatics) and the **[Center for Pharmaceutical Data Science Education (CPDSE)](https://cpdse.dk/)**, Department of Drug Design and Pharmacology, University of Copenhagen.
- **Core engine:** Built directly upon **[pdb2print](https://github.com/davidtheadmin/pdb2print)** (Copyright © 2026 David Häckes, MIT License; Zenodo DOI `10.5281/zenodo.21599701`), sharing its molecular surface, cartoon ribbon, DNA helix, manifold repair, and 3MF export pipeline.
- **Licence:** Released under the **[MIT License](LICENSE)**.
