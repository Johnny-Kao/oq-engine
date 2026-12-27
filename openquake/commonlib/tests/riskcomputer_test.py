# -*- coding: utf-8 -*-
# vim: tabstop=4 shiftwidth=4 softtabstop=4
#
# Copyright (C) 2013-2026 GEM Foundation
#
# OpenQuake is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# OpenQuake is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with OpenQuake. If not, see <http://www.gnu.org/licenses/>.

import os
import tempfile
import unittest

import numpy
import pandas

from openquake.baselib import hdf5
from openquake.commonlib.oqvalidation import OqParam
from openquake.risklib import riskmodels, scientific

aac = numpy.testing.assert_allclose


class ClassicalRiskComputerTestCase(unittest.TestCase):
    poes = numpy.array([0.9, 0.8, 0.6, 0.3, 0.1, 0.01])

    def _classical_model(self, ratios, ids=('a', 'b')):
        inputs = {lt + '_vulnerability': 'fake' for lt in ratios[0]}
        inputs['job_ini'] = '<in-memory>'
        oq = OqParam(calculation_mode='classical_risk', inputs=inputs,
                     investigation_time='1', risk_investigation_time='1',
                     maximum_distance='10', lrem_steps_per_interval='1',
                     intensity_measure_types_and_levels=
                     "{'PGA': [0.01, 0.05, 0.1, 0.2, 0.4, 0.8]}")
        rfs = riskmodels.RiskFuncList()
        rfs.limit_states = []
        for rid, by_lt in zip(ids, ratios):
            for lt, values in by_lt.items():
                imls = [0.1, 0.2, 0.4, 0.8][:len(values)]
                vf = scientific.VulnerabilityFunction(rid, 'PGA', imls,
                                                      values)
                vf.peril = 'groundshaking'
                vf.loss_type = lt
                vf.init()
                rfs.append(vf)
        return riskmodels.CompositeRiskModel(oq, rfs)

    def _classical_output(self, crm, ids, weights, order):
        crm.tmap_df = pandas.DataFrame(dict(
            taxi=0, country='?', peril='*', risk_id=ids,
            weight=weights)).iloc[order]
        assets = pandas.DataFrame({'value-' + lt: [1., 2.]
                                    for lt in crm.loss_types})
        rc = scientific.RiskComputer(crm, 0)
        [out] = rc.output(assets, self.poes)
        return rc, out

    def test_classical_loss_ratio_alignment(self):
        a = [0.05, 0.15, 0.30]
        b = [0.30, 0.60, 0.90]
        for ratios_b in (a, b, b + [0.95]):
            # Different loss types can need grids from different models.
            ratios = [dict(structural=a, contents=b),
                      dict(structural=ratios_b, contents=a)]
            crm = self._classical_model(ratios)
            original = {rid: rm.loss_ratios.copy()
                        for rid, rm in crm.items()}
            weights = [0.25, 0.75]
            _, expected = self._classical_output(
                crm, ['a', 'b'], weights, [0, 1])
            for lt in crm.loss_types:
                grid = max(rm.loss_ratios[lt] for rm in crm.values())
                curves = [scientific.classical(
                    rm.risk_functions['groundshaking'][lt],
                    rm.hazard_imtls['PGA'], self.poes, grid, 1., 1.)[1]
                    for rm in crm.values()]
                aac(expected[lt]['loss'], numpy.outer([1., 2.], grid))
                aac(expected[lt]['poe'], numpy.tile(numpy.average(
                    curves, axis=0, weights=weights), (2, 1)))
            # Mapping order and the names of risk models are immaterial.
            for ids in (('a', 'b'), ('b', 'a')):
                renamed = self._classical_model(ratios, ids)
                for order in ([0, 1], [1, 0]):
                    _, out = self._classical_output(
                        renamed, list(ids), weights, order)
                    for lt in crm.loss_types:
                        aac(out[lt]['loss'], expected[lt]['loss'])
                        aac(out[lt]['poe'], expected[lt]['poe'])
            for rid, rm in crm.items():
                self.assertEqual(rm.loss_ratios, original[rid])

    def test_classical_already_aligned(self):
        a = [0.05, 0.15, 0.30]
        for b in (a, a + [0.60]):
            crm = self._classical_model([dict(structural=a),
                                         dict(structural=b)])
            rc, out = self._classical_output(crm, ['a', 'b'],
                                             [0.25, 0.75], [0, 1])
            for rid in rc:
                self.assertIs(rc[rid], crm[rid])
            grid = crm['a'].loss_ratios['structural']
            self.assertEqual(grid, crm['b'].loss_ratios['structural'])
            aac(out['structural']['loss'], numpy.outer([1., 2.], grid))

    def test_classical_zero_weight_grid(self):
        ratios = [dict(structural=[0.05, 0.15, 0.30]),
                  dict(structural=[0.30, 0.60, 0.90])]
        crm = self._classical_model(ratios)
        for active in ('a', 'b'):
            _, expected = self._classical_output(crm, [active], [1.], [0])
            weights = [1. if rid == active else 0. for rid in ('a', 'b')]
            for order in ([0, 1], [1, 0]):
                _, out = self._classical_output(
                    crm, ['a', 'b'], weights, order)
                numpy.testing.assert_array_equal(out['structural'],
                                                 expected['structural'])
            # A subsequent one-model calculation still uses its own grid.
            rc, out = self._classical_output(crm, [active], [1.], [0])
            self.assertIs(rc[active], crm[active])
            numpy.testing.assert_array_equal(out['structural'],
                                             expected['structural'])

    def test_classical_zero_weight_mixture(self):
        ratios = [dict(structural=[0.05, 0.15, 0.30]),
                  dict(structural=[0.15, 0.30, 0.60]),
                  dict(structural=[0.30, 0.60, 0.90])]
        crm = self._classical_model(ratios, ('a', 'b', 'c'))
        _, expected = self._classical_output(
            crm, ['a', 'b'], [0.25, 0.75], [0, 1])
        for order in ([0, 1, 2], [2, 1, 0]):
            _, out = self._classical_output(
                crm, ['a', 'b', 'c'], [0.25, 0.75, 0.], order)
            numpy.testing.assert_array_equal(out['structural'],
                                             expected['structural'])

    def test_classical_loss_ratio_roundtrip(self):
        ratios = [dict(structural=[0.05, 0.15, 0.30]),
                  dict(structural=[0.30, 0.60, 0.90])]
        crm = self._classical_model(ratios)
        _, expected = self._classical_output(
            crm, ['a', 'b'], [0.25, 0.75], [1, 0])
        # Use the same datasets as the calculator's save_crmodel method.
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'risk.hdf5')
            with hdf5.File(path, 'w') as h5:
                h5.create_df('crm', crm.to_dframe(), **crm.get_attrs())
                h5.create_df('taxmap', crm.tmap_df)
            with hdf5.File(path, 'r') as h5:
                restored = riskmodels.CompositeRiskModel.read(h5, crm.oqparam)
                assets = pandas.DataFrame({'value-structural': [1., 2.]})
                rc = scientific.RiskComputer(restored, 0)
                [out] = rc.output(assets, self.poes)
        numpy.testing.assert_array_equal(out['structural'],
                                         expected['structural'])
        self.assertEqual(out['structural'].shape[1],
                         crm.curve_params[0].curve_resolution)
