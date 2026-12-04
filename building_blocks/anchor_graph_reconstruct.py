"""Geometry reconstruction with immutable, atom-ordered building-block graphs.

Free/free connectivity uses the production TargetDiff geometry heuristic.
Attachments are single bonds at declared one-bond reagent handles, chosen only
within the same covalent-distance cutoff. No atom is moved, removed or added;
disconnected or unsanitizable products are rejected. This establishes a graph
constraint, not a reaction route for the free region.
"""
from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdqueries


class GraphReject(Exception):
    """Expected molecular failure, retained in the generated-sample denominator."""


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def bond_signature(mol):
    return {(min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
             max(b.GetBeginAtomIdx(), b.GetEndAtomIdx())):
            (str(b.GetBondType()), bool(b.GetIsAromatic())) for b in mol.GetBonds()}


def ordered_templates(entry):
    """Recover charges/stereo/H from SMILES, matching to spec atom/bond order.

    Canonical SMILES atom order is NOT the coordinate/spec atom order. Matching
    uses element queries and exact bond types, never a positional assumption.
    """
    result, offset = [], 0
    expected_bonds = {}
    for a, b, name, aromatic in entry["anchor_bonds"]:
        require(a != b and (min(a, b), max(a, b)) not in expected_bonds,
                "Duplicate or self anchor bond")
        expected_bonds[(min(a, b), max(a, b))] = (name, bool(aromatic))
    for fr in entry["frags"]:
        source = Chem.MolFromSmiles(fr["smiles"])
        n = len(fr["elements"])
        require(source is not None and source.GetNumAtoms() == n and
                source.GetNumHeavyAtoms() == n and len(Chem.GetMolFrags(source)) == 1,
                "Invalid connected heavy-atom product-core SMILES")
        query = Chem.RWMol()
        for symbol in fr["elements"]:
            query.AddAtom(rdqueries.AtomNumEqualsQueryAtom(Chem.GetPeriodicTable().GetAtomicNumber(symbol)))
        local = {}
        for (a, b), (name, aromatic) in expected_bonds.items():
            if offset <= a < offset + n:
                require(offset <= b < offset + n, "Bond between separate anchors")
                query.AddBond(a - offset, b - offset, getattr(Chem.BondType, name))
                local[(a - offset, b - offset)] = (name, aromatic)
        require(source.GetNumBonds() == len(local), "SMILES/spec bond count mismatch")
        matches = source.GetSubstructMatches(query.GetMol(), uniquify=False, maxMatches=4096)
        require(matches and len(matches) < 4096, "Missing or truncated atom-order graph mapping")
        accepted = []
        for match in matches:
            ordered = Chem.RenumberAtoms(source, list(match))
            if bond_signature(ordered) != local:
                continue
            conf = Chem.Conformer(n)
            for i, p in enumerate(fr["xyz"]):
                conf.SetAtomPosition(i, p)
            ordered.RemoveAllConformers()
            ordered.AddConformer(conf)
            stereo = Chem.Mol(ordered)
            Chem.AssignAtomChiralTagsFromStructure(stereo, replaceExistingTags=True)
            if any(a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED and
                   a.GetChiralTag() != stereo.GetAtomWithIdx(a.GetIdx()).GetChiralTag()
                   for a in ordered.GetAtoms()):
                continue
            accepted.append(ordered)
        require(accepted, "SMILES/spec graph or declared stereochemistry does not match coordinates")
        # Equivalent graph automorphisms are harmless only when atom properties
        # agree. Never silently choose between different charge/H assignments.
        properties = lambda m: tuple((a.GetFormalCharge(), a.GetIsotope(),
                                     a.GetNumExplicitHs(), a.GetNoImplicit(),
                                     str(a.GetChiralTag())) for a in m.GetAtoms())
        require(len({properties(m) for m in accepted}) == 1,
                "Ambiguous spec mapping of charge, hydrogen or stereochemistry")
        result.append(accepted[0])
        offset += n
    require(offset == entry["k"] and len(expected_bonds) == sum(m.GetNumBonds() for m in result),
            "Incomplete anchor graph")
    aromatic = {offset_i + a.GetIdx() for offset_i, m in
                zip(np.cumsum([0] + [m.GetNumAtoms() for m in result[:-1]]), result)
                for a in m.GetAtoms() if a.GetIsAromatic()}
    require(aromatic == set(entry["anchor_aromatic"]), "SMILES/spec aromatic atom mismatch")
    return result


def validate_entry(entry):
    require(len(entry["frags"]) == 2 and entry["k"] > 0 and entry["n_free"] > 0,
            "This smoke protocol requires two anchors and a positive free budget")
    templates = ordered_templates(entry)
    interfaces, offset = [], 0
    for fr, mol in zip(entry["frags"], templates):
        require(len(fr["iface_local"]) == 1, "Expected one supported reagent handle per anchor")
        site = int(fr["iface_local"][0])
        require(0 <= site < mol.GetNumAtoms(), "Interface outside anchor")
        interfaces.append(offset + site)
        offset += mol.GetNumAtoms()
    capacity = entry["external_bond_order_capacity"]
    require(set(capacity) == {str(i) for i in range(entry["k"])}, "Incomplete capacity map")
    require(all(float(capacity[str(i)]) == (1.0 if i in interfaces else 0.0)
                for i in range(entry["k"])), "Reagent handle must expose exactly one single bond")
    return templates, interfaces


def reconstruct(xyz, atomic_numbers, entry, templates=None):
    """Return a strict, connected product or raise GraphReject; bugs are fatal."""
    from optdiffusion.targetdiff_recon import make_obmol, connect_the_dots, ob

    xyz = np.asarray(xyz, dtype=np.float64)
    nums = np.asarray(atomic_numbers, dtype=np.int64)
    k = int(entry["k"])
    require(xyz.shape == (len(nums), 3) and len(nums) == k + entry["n_free"] and
            np.isfinite(xyz).all() and bool((nums > 1).all()), "Invalid sample shape/budget/coordinates")
    if templates is None:
        templates, interfaces = validate_entry(entry)
    else:
        interfaces, offset = [], 0
        for fr, m in zip(entry["frags"], templates):
            interfaces.append(offset + fr["iface_local"][0]); offset += m.GetNumAtoms()
    require(np.array_equal(nums[:k], np.array([a.GetAtomicNum() for m in templates for a in m.GetAtoms()])),
            "Anchor atom type changed before reconstruction")
    ref = np.array([p for fr in entry["frags"] for p in fr["xyz"]])
    require(np.max(np.abs(xyz[:k] - ref)) <= 1e-3, "Anchor coordinate changed before reconstruction")

    # Infer free/free connectivity before inserting any fixed anchor bonds.
    # The production pruning routine therefore cannot delete fixed bonds.
    free_ob, free_atoms = make_obmol(xyz[k:].tolist(), nums[k:].tolist())
    connect_the_dots(free_ob, free_atoms, None, covalent_factor=1.3)
    free_ob.EndModify()
    ff_edges = [(b.GetBeginAtomIdx() - 1 + k, b.GetEndAtomIdx() - 1 + k)
                for b in ob.OBMolBondIter(free_ob)]
    degrees = {i: 0 for i in range(k, len(nums))}
    for a, b in ff_edges:
        degrees[a] += 1; degrees[b] += 1
    pt = Chem.GetPeriodicTable()
    attachment_candidates = []
    for site in interfaces:
        for j in range(k, len(nums)):
            ideal = ob.GetCovalentRad(int(nums[site])) + ob.GetCovalentRad(int(nums[j]))
            distance = np.linalg.norm(xyz[site] - xyz[j])
            if distance < 1.3 * ideal:
                attachment_candidates.append((distance / ideal, site, j))
    attachments, used = [], set()
    for _, site, j in sorted(attachment_candidates):
        max_degree = int(pt.GetDefaultValence(int(nums[j])))
        if site in used or degrees[j] >= max_degree:
            continue
        attachments.append((site, j)); used.add(site); degrees[j] += 1
    if len(used) != len(interfaces):
        raise GraphReject("missing_interface_contact")

    anchored = Chem.Mol()
    for template in templates:
        anchored = Chem.CombineMols(anchored, template)
    # Reject disconnected raw topology without dropping any free atom or anchor.
    all_edges = list(bond_signature(anchored)) + ff_edges + attachments
    adjacency = [set() for _ in nums]
    for a, b in all_edges:
        adjacency[a].add(b); adjacency[b].add(a)
    seen, todo = {0}, [0]
    while todo:
        for j in adjacency[todo.pop()]:
            if j not in seen:
                seen.add(j); todo.append(j)
    if len(seen) != len(nums):
        raise GraphReject("disconnected_full_graph")

    # Known charges and Kekule orders are present during free-region perception.
    full_ob, full_atoms = make_obmol(xyz.tolist(), nums.tolist())
    kekule = Chem.Mol(anchored)
    Chem.Kekulize(kekule, clearAromaticFlags=True)
    for a in anchored.GetAtoms():
        full_atoms[a.GetIdx()].SetFormalCharge(a.GetFormalCharge())
        full_atoms[a.GetIdx()].SetAromatic(a.GetIsAromatic())
    for b in kekule.GetBonds():
        full_ob.AddBond(b.GetBeginAtomIdx() + 1, b.GetEndAtomIdx() + 1,
                        int(b.GetBondTypeAsDouble()))
    for a, b in ff_edges + attachments:
        full_ob.AddBond(a + 1, b + 1, 1)
    full_ob.EndModify()
    full_ob.PerceiveBondOrders()
    for atom in full_atoms:
        ob.OBAtomAssignTypicalImplicitHydrogens(atom)
    require(full_ob.NumAtoms() == len(nums), "Bond perception changed atom count")
    perceived = {(min(b.GetBeginAtomIdx() - 1, b.GetEndAtomIdx() - 1),
                  max(b.GetBeginAtomIdx() - 1, b.GetEndAtomIdx() - 1)): b
                 for b in ob.OBMolBondIter(full_ob)}
    require(set(perceived) == {tuple(sorted(edge)) for edge in all_edges},
            "Bond perception changed fixed connectivity")

    # Build from original template molecules, retaining charges, stereo and
    # aromatic bonds. Perceived anchor bonds are NEVER copied into the output.
    product = Chem.RWMol(anchored)
    for i in range(k, len(nums)):
        atom = Chem.Atom(int(nums[i]))
        oba = full_atoms[i]
        atom.SetFormalCharge(oba.GetFormalCharge())
        aromatic = bool(oba.IsAromatic() and oba.IsInRing() and oba.MemberOfRingSize() <= 6)
        atom.SetIsAromatic(aromatic)
        if aromatic and nums[i] == 7 and oba.GetImplicitHCount() > 0:
            atom.SetNumExplicitHs(oba.GetImplicitHCount())
        if nums[i] == 7 and oba.GetExplicitDegree() == 4 and atom.GetFormalCharge() == 0:
            atom.SetFormalCharge(1)
        product.AddAtom(atom)
    for a, b in ff_edges:
        bond = perceived[tuple(sorted((a, b)))]
        order = bond.GetBondOrder()
        require(order in (1, 2, 3), "Unsupported perceived free bond order")
        aromatic = bool(bond.IsAromatic() and product.GetAtomWithIdx(a).GetIsAromatic() and
                        product.GetAtomWithIdx(b).GetIsAromatic())
        product.AddBond(a, b, Chem.BondType.AROMATIC if aromatic else
                        {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}[order])
    for a, b in attachments:
        product.AddBond(a, b, Chem.BondType.SINGLE)
    mol = product.GetMol()
    mol.RemoveAllConformers()
    conf = Chem.Conformer(len(nums))
    for i, p in enumerate(xyz):
        conf.SetAtomPosition(i, p)
    mol.AddConformer(conf)
    try:
        Chem.SanitizeMol(mol)
    except Chem.rdchem.MolSanitizeException as exc:
        raise GraphReject("strict_sanitize_failed") from exc
    anchor_signature = {edge: v for edge, v in bond_signature(mol).items() if edge[1] < k}
    if anchor_signature != bond_signature(anchored):
        raise GraphReject("sanitize_changed_anchor_bonds")
    if any(mol.GetAtomWithIdx(i).GetFormalCharge() != a.GetFormalCharge() or
           mol.GetAtomWithIdx(i).GetIsAromatic() != a.GetIsAromatic() or
           mol.GetAtomWithIdx(i).GetChiralTag() != a.GetChiralTag()
           for i, a in enumerate(anchored.GetAtoms())):
        raise GraphReject("sanitize_changed_anchor_properties")
    require(mol.GetNumAtoms() == len(nums) and np.array_equal(mol.GetConformer().GetPositions(), xyz),
            "Reconstruction moved or removed an atom")
    return mol
