"""Dynamic StateRegistry mapping physical fields onto DAE vectors (x, z)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pemfrost.macro.geometry import LayerStack


@dataclass(frozen=True)
class FieldSlice:
    """Slice metadata for a single field inside the differential or algebraic vector."""

    name: str
    kind: str  # "diff" | "alg"
    start: int
    stop: int
    cell_indices: np.ndarray  # global cell indices (empty for scalar variables)
    atol: float
    unit: str

    @property
    def size(self) -> int:
        """Number of scalar entries in this state slice."""
        return self.stop - self.start

    @property
    def slc(self) -> slice:
        """Python ``slice`` indexing this field in the packed state vector."""
        return slice(self.start, self.stop)


class StateRegistry:
    """Allocates differential ``x`` and algebraic ``z`` state slices for a :class:`LayerStack`."""

    def __init__(
        self,
        stack: LayerStack,
        *,
        thermal_coupled: bool = True,
        has_algebraic_load: bool = False,
    ) -> None:
        self.stack = stack
        self.thermal_coupled = thermal_coupled
        self.has_algebraic_load = has_algebraic_load

        self._diff: dict[str, FieldSlice] = {}
        self._alg: dict[str, FieldSlice] = {}

        idx_ion = np.flatnonzero(stack.has_ionomer)
        idx_gas = np.flatnonzero(stack.has_gas)
        idx_an_gas = np.flatnonzero(stack.has_anode_gas)
        idx_ca_gas = np.flatnonzero(stack.has_cathode_gas)
        idx_all = np.arange(stack.n_cells, dtype=int)
        idx_elec = np.flatnonzero(stack.has_electronic)

        x_cursor = 0
        diff_specs = [
            ("q_n", idx_ion, 1.0e-7, "mol/m^3"),
            ("q_f", idx_ion, 1.0e-10, "mol/m^3"),
            ("q_v", idx_gas, 1.0e-10, "mol/m^3"),
            ("q_l", idx_gas, 1.0e-10, "mol/m^3"),
            ("q_i", idx_gas, 1.0e-10, "mol/m^3"),
            ("q_h2", idx_an_gas, 1.0e-7, "mol/m^3"),
            ("q_o2", idx_ca_gas, 1.0e-7, "mol/m^3"),
            ("q_n2", idx_ca_gas, 1.0e-7, "mol/m^3"),
        ]
        if thermal_coupled:
            diff_specs.append(("T", idx_all, 1.0e-6, "K"))

        for name, cells, atol, unit in diff_specs:
            n = int(cells.size)
            self._diff[name] = FieldSlice(name, "diff", x_cursor, x_cursor + n, cells, atol, unit)
            x_cursor += n
        self.nx: int = x_cursor

        z_cursor = 0
        alg_specs: list[tuple[str, np.ndarray, float, str]] = [
            ("phi_s", idx_elec, 1.0e-8, "V"),
            ("phi_m", idx_ion, 1.0e-8, "V"),
        ]
        if has_algebraic_load:
            alg_specs.append(("I_load", np.array([], dtype=int), 1.0e-6, "A/m^2"))
        for name, cells, atol, unit in alg_specs:
            n = int(cells.size) if cells.size > 0 else 1
            self._alg[name] = FieldSlice(name, "alg", z_cursor, z_cursor + n, cells, atol, unit)
            z_cursor += n
        self.nz: int = z_cursor

        # Fast reverse map: (field_name, global_cell_idx) -> local index inside field
        self._cell_to_local: dict[str, dict[int, int]] = {}
        for d in (self._diff, self._alg):
            for name, fs in d.items():
                self._cell_to_local[name] = {int(g): loc for loc, g in enumerate(fs.cell_indices)}

    @property
    def diff_fields(self) -> dict[str, FieldSlice]:
        """Mapping of differential field names to their :class:`FieldSlice` descriptors."""
        return self._diff

    @property
    def alg_fields(self) -> dict[str, FieldSlice]:
        """Mapping of algebraic field names to their :class:`FieldSlice` descriptors."""
        return self._alg

    def local_index(self, field_name: str, global_cell: int) -> int:
        """Return the local offset within ``field_name`` corresponding to ``global_cell``."""
        return self._cell_to_local[field_name][global_cell]

    def atol_x(self) -> np.ndarray:
        """Return the per-entry differential absolute-tolerance vector."""
        vec = np.zeros(self.nx, dtype=float)
        for fs in self._diff.values():
            vec[fs.slc] = fs.atol
        return vec

    def atol_z(self) -> np.ndarray:
        """Return the per-entry algebraic absolute-tolerance vector."""
        vec = np.zeros(self.nz, dtype=float)
        for fs in self._alg.values():
            vec[fs.slc] = fs.atol
        return vec

    def unpack_x(self, x: np.ndarray) -> dict[str, np.ndarray]:
        """Unpack a flat differential vector ``x`` into named per-field array views."""
        return {name: x[fs.slc] for name, fs in self._diff.items()}

    def unpack_z(self, z: np.ndarray) -> dict[str, np.ndarray]:
        """Unpack a flat algebraic vector ``z`` into named per-field array views."""
        return {name: z[fs.slc] for name, fs in self._alg.items()}
