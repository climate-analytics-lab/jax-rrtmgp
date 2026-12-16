# Copyright 2024 The swirl_jatmos Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""A base loader for the RRTMGP lookup tables in netCDF format."""

from collections.abc import Sequence
import contextlib
import os
from typing import TypeAlias
import uuid

from pathlib import Path
import jax
import jax.numpy as jnp
import netCDF4 as nc
import numpy as np

Array: TypeAlias = jax.Array

# Local cache of the netCDF data files, which must be copied out of the package
# before netCDF4 can read them. A fixed `/tmp` path is unusable on a multi-user
# host where another account owns it (the test suite then dies creating the
# g256/g224 tables), so `RRTMGP_NETCDF_CACHE_DIR` redirects it; the default is
# the long-standing `/tmp/netcdf/data`. Read once at import time.
_NETCDF_DATA_DIR = os.environ.get('RRTMGP_NETCDF_CACHE_DIR', '/tmp/netcdf/data')


def _bytes_to_str(split_str):
  return str(split_str, 'utf-8').strip()


def create_index(name_arr: Sequence[str]) -> dict[str, int]:
  """Utility function for generating an index from a sequence of names."""
  return {name: idx for idx, name in enumerate(name_arr)}


def _create_local_file(filepath: str) -> str:
  """Copies a packaged table into the local cache so netCDF4 can read it.

  Several processes may fill one cache at once (pytest-xdist workers that each
  build `RRTMGP`, say), so neither step assumes it is alone:

  - `exist_ok` lets every process create the directory. Testing for it and
    then creating it fails in whichever process loses the race.
  - The table is written under a temporary name in the same directory and then
    renamed onto its own. `os.replace` is atomic on POSIX, so a reader finds no
    table or a whole one, never one another process is still writing. When two
    processes copy the same table, the later rename swaps in identical bytes,
    and a reader that already opened the earlier copy keeps it.

  A cached table whose size differs from the packaged one is copied again: it
  is a partial write left by an earlier version, which wrote in place, or a
  table of the same name from another release.

  Args:
    filepath: Path of the packaged netCDF file.

  Returns:
    The path of the cached copy.
  """
  os.makedirs(_NETCDF_DATA_DIR, exist_ok=True)
  basename = os.path.basename(filepath)
  local_filename = os.path.join(_NETCDF_DATA_DIR, basename)
  if os.path.isfile(local_filename) and (
      os.path.getsize(local_filename) == os.path.getsize(filepath)
  ):
    return local_filename
  # `open(..., 'xb')` on a unique name rather than `tempfile.mkstemp`: it
  # honours the umask as the in-place write did, where `mkstemp` would publish
  # the table readable by its owner alone and break a cache shared by a group.
  tmp_filename = os.path.join(
      _NETCDF_DATA_DIR, f'.{basename}.{uuid.uuid4().hex}.tmp'
  )
  try:
    with open(tmp_filename, 'xb') as f:
      f.write(Path(filepath).read_bytes())
    os.replace(tmp_filename, local_filename)
  except BaseException:
    with contextlib.suppress(FileNotFoundError):
      os.remove(tmp_filename)
    raise
  return local_filename


def parse_nc_file(
    path: str,
) -> tuple[nc.Dataset, dict[str, Array], dict[str, int]]:
  """Utility functions for unpacking RRTMGP files and loading arrays.

  Args:
    path: Full path of the netCDF dataset file.

  Returns:
    A 3-tuple of 1) the original netCDF Dataset, 2) a dictionary containing the
    data as Arrays, and 3) a dictionary of dimensions.
  """
  local_path = _create_local_file(path)
  ds = nc.Dataset(local_path, 'r')

  array_dict = {}
  dim_map = {k: v.size for k, v in ds.dimensions.items()}

  for key in ds.variables:
    val = ds[key][:].data
    if val.dtype == np.dtype('S1'):
      # The S1 dtype string arrays are not needed here, because later on they
      # are pulled directly from the Dataset object.  JAX cannot convert this
      # datatype to arrays anyway, so skip these data types.
      continue
    if np.issubdtype(val.dtype, np.floating):
      dtype = float
    elif np.issubdtype(val.dtype, np.integer):
      dtype = int
    else:
      raise ValueError(f'Unexpected dtype: {val.dtype}')
    array_dict[key] = jnp.array(val, dtype=dtype)
  return ds, array_dict, dim_map
