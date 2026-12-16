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

"""Tests for the netCDF table cache, which concurrent processes share."""

import concurrent.futures
import os
from pathlib import Path
import stat
import tempfile
import threading
import unittest
from unittest import mock

from rrtmgp.optics import data_loader_base

# The smallest packaged table.
_TABLE = Path(__file__).parent / 'rrtmgp_data' / 'cloudysky_sw.nc'


class CreateLocalFileTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    # A cache directory that does not exist yet, two levels down, like the
    # default `/tmp/netcdf/data`.
    self.cache_dir = os.path.join(tmp.name, 'netcdf', 'data')
    patcher = mock.patch.object(
        data_loader_base, '_NETCDF_DATA_DIR', self.cache_dir
    )
    patcher.start()
    self.addCleanup(patcher.stop)
    self.cached = os.path.join(self.cache_dir, _TABLE.name)

  def assert_cache_holds_only_the_whole_table(self):
    self.assertEqual(os.listdir(self.cache_dir), [_TABLE.name])
    self.assertEqual(Path(self.cached).read_bytes(), _TABLE.read_bytes())

  def test_copies_table_into_new_cache_dir(self):
    self.assertEqual(data_loader_base._create_local_file(str(_TABLE)),
                     self.cached)
    self.assert_cache_holds_only_the_whole_table()

  def test_cache_dir_created_by_another_process_first(self):
    # Another process creates the directory between this one finding it
    # missing and creating it, which a check-then-create turns into
    # `FileExistsError`.
    real_makedirs = os.makedirs

    def makedirs_after_another_process(name, *args, **kwargs):
      real_makedirs(name)
      return real_makedirs(name, *args, **kwargs)

    with mock.patch.object(
        data_loader_base.os, 'makedirs', makedirs_after_another_process
    ):
      data_loader_base._create_local_file(str(_TABLE))
    self.assert_cache_holds_only_the_whole_table()

  def test_table_appears_only_once_complete(self):
    # The table reaches its own name by a rename of a whole copy, so another
    # process never opens it part-written.
    real_replace = os.replace
    renames = []

    def check_then_replace(src, dst):
      renames.append((
          os.path.exists(dst),
          Path(src).read_bytes() == _TABLE.read_bytes(),
      ))
      real_replace(src, dst)

    with mock.patch.object(data_loader_base.os, 'replace', check_then_replace):
      data_loader_base._create_local_file(str(_TABLE))
    self.assertEqual(renames, [(False, True)])
    self.assert_cache_holds_only_the_whole_table()

  def test_failed_copy_leaves_nothing_behind(self):
    with mock.patch.object(
        data_loader_base.os, 'replace', side_effect=OSError('disk full')
    ):
      with self.assertRaisesRegex(OSError, 'disk full'):
        data_loader_base._create_local_file(str(_TABLE))
    self.assertEqual(os.listdir(self.cache_dir), [])

  def test_reuses_complete_cached_table(self):
    data_loader_base._create_local_file(str(_TABLE))
    inode = os.stat(self.cached).st_ino
    data_loader_base._create_local_file(str(_TABLE))
    self.assertEqual(os.stat(self.cached).st_ino, inode)
    self.assert_cache_holds_only_the_whole_table()

  def test_recopies_truncated_cached_table(self):
    # A partial write left by an earlier version, which wrote in place.
    os.makedirs(self.cache_dir)
    Path(self.cached).write_bytes(_TABLE.read_bytes()[:1000])
    data_loader_base._create_local_file(str(_TABLE))
    self.assert_cache_holds_only_the_whole_table()

  def test_cached_table_permissions_follow_umask(self):
    old_umask = os.umask(0o027)
    try:
      data_loader_base._create_local_file(str(_TABLE))
    finally:
      os.umask(old_umask)
    self.assertEqual(stat.S_IMODE(os.stat(self.cached).st_mode), 0o640)

  def test_concurrent_callers_all_get_the_whole_table(self):
    num_callers = 16
    barrier = threading.Barrier(num_callers)

    def create():
      barrier.wait()
      return data_loader_base._create_local_file(str(_TABLE))

    with concurrent.futures.ThreadPoolExecutor(num_callers) as pool:
      futures = [pool.submit(create) for _ in range(num_callers)]
      paths = [f.result() for f in futures]
    self.assertEqual(paths, [self.cached] * num_callers)
    self.assert_cache_holds_only_the_whole_table()

  def test_parse_nc_file_reads_cached_copy(self):
    ds, array_dict, dim_map = data_loader_base.parse_nc_file(str(_TABLE))
    self.addCleanup(ds.close)
    self.assertEqual(os.path.realpath(ds.filepath()),
                     os.path.realpath(self.cached))
    self.assertTrue(array_dict)
    self.assertTrue(dim_map)


if __name__ == '__main__':
  unittest.main()
