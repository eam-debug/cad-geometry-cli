from __future__ import annotations

import logging
from pathlib import Path

import trimesh

logger = logging.getLogger(__name__)

SUPPORTED_FORMATS = {".stl", ".obj", ".step", ".stp"}


def load_mesh(path: str | Path) -> trimesh.Trimesh:
    """Load a 3D mesh from a CAD file.

    Supports .stl, .obj, and .step/.stp formats. STEP loading requires
    pythonocc-core (install via: conda install -c conda-forge pythonocc-core).

    Args:
        path: Path to the CAD file.

    Returns:
        A Trimesh object representing the loaded geometry.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file format is not supported.
        RuntimeError: If the mesh could not be loaded or pythonocc-core is
            absent for STEP files.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported format '{suffix}'. Supported formats: {sorted(SUPPORTED_FORMATS)}"
        )

    if suffix in {".step", ".stp"}:
        return _load_step(path)

    logger.info("Loading mesh from %s", path)
    try:
        mesh = trimesh.load(str(path), force="mesh")
    except Exception as exc:
        raise RuntimeError(f"Failed to load mesh from {path}: {exc}") from exc

    if not isinstance(mesh, trimesh.Trimesh):
        raise RuntimeError(
            f"Expected a single mesh from {path}, got {type(mesh).__name__}. "
            "The file may contain multiple objects — consider merging them first."
        )

    logger.info("Loaded mesh: %d vertices, %d faces", len(mesh.vertices), len(mesh.faces))
    return mesh


def _load_step(path: Path) -> trimesh.Trimesh:
    """Load a STEP file using pythonocc-core.

    Args:
        path: Path to the .step or .stp file.

    Returns:
        A Trimesh object tessellated from the STEP solid.

    Raises:
        RuntimeError: If pythonocc-core is not installed or loading fails.
    """
    try:
        from OCC.Core.STEPControl import STEPControl_Reader
        from OCC.Core.BRep import BRep_Builder
        from OCC.Core.TopoDS import TopoDS_Compound
        from OCC.Extend.TopologyUtils import TopologyExplorer
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "STEP file loading requires pythonocc-core. "
            "Install it with: conda install -c conda-forge pythonocc-core"
        ) from exc

    logger.info("Loading STEP file from %s", path)
    reader = STEPControl_Reader()
    status = reader.ReadFile(str(path))
    if status != 1:
        raise RuntimeError(f"pythonocc-core failed to read STEP file: {path}")

    reader.TransferRoots()
    shape = reader.OneShape()

    try:
        mesh = trimesh.Trimesh(**trimesh.interfaces.gmsh.load_gmsh(shape))
    except Exception:
        # Fallback: basic tessellation via OCC
        from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
        from OCC.Core.BRep import BRep_Tool
        from OCC.Core.TopAbs import TopAbs_FACE
        from OCC.Core.TopExp import TopExp_Explorer
        import numpy as np

        BRepMesh_IncrementalMesh(shape, 0.1)
        vertices, faces = [], []
        explorer = TopExp_Explorer(shape, TopAbs_FACE)
        v_offset = 0
        while explorer.More():
            face = explorer.Current()
            location = face.Location()
            triangulation = BRep_Tool.Triangulation_s(face, location)
            if triangulation is None:
                explorer.Next()
                continue
            for i in range(1, triangulation.NbNodes() + 1):
                node = triangulation.Node(i)
                vertices.append([node.X(), node.Y(), node.Z()])
            for i in range(1, triangulation.NbTriangles() + 1):
                tri = triangulation.Triangle(i)
                n1, n2, n3 = tri.Get()
                faces.append([n1 - 1 + v_offset, n2 - 1 + v_offset, n3 - 1 + v_offset])
            v_offset += triangulation.NbNodes()
            explorer.Next()

        if not vertices:
            raise RuntimeError(f"No geometry could be tessellated from STEP file: {path}")
        mesh = trimesh.Trimesh(
            vertices=np.array(vertices, dtype=float),
            faces=np.array(faces, dtype=int),
            process=True,
        )

    logger.info("Loaded STEP mesh: %d vertices, %d faces", len(mesh.vertices), len(mesh.faces))
    return mesh
