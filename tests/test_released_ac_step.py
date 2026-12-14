"""Synthetic regression for the zero AC sampling step in released 1D windows."""

import numpy as np
import pytest

from test_epoch_image import arguments, native_rows, reader


@pytest.mark.parametrize("wc2", [False, True])
def test_one_ac_column_has_no_sampling_step(wc2):
    image, astrometry = native_rows(wc2=wc2)
    image["sample_size_ac"][2:] = 0
    image["shear_term_al"][2:] = 0
    image["sample_size_ac"][3] = -1
    result = reader.read_epoch_images(
        [image], [astrometry], window_class="wc2" if wc2 else "wc1", **arguments()
    )
    accepted = result["sources"][image["source_id"]]
    np.testing.assert_array_equal(accepted["ccd_index"], [2, 4, 5, 6, 7, 8, 9])
    assert any(o["ccd_index"] == 3 and o.get("detail") == "AC sampling step must be nonnegative"
               for o in result["outcomes"])
    assert accepted["native_geometry"][0]["sample_size_ac"] == 0
    assert accepted["metadata"]["ac_background_area_pixels"] == 12


def test_released_colour_table_uses_native_fields_and_component_colours():
    from gaiamock3plus import gaiamock_samples as gs

    pair1 = native_rows(fov=1)
    pair2 = native_rows(fov=2)
    images, astrometry = zip(pair1, pair2)
    windows = reader.epoch_image_from_dr4(images, astrometry, use_wc1_colour_lsf=True, **arguments())
    model = windows['lsf_model']
    assert windows['metadata']['lsf_shape_calibration_id'] == model['calibration_id']
    assert not windows['metadata']['calibration_covariance_included']
    gs._validate_windows(windows)
    x = np.zeros((len(windows['t']), 1, 1))
    with pytest.raises(ValueError, match='measured colour'):
        gs._profile(windows, x, 0., 0)
    # Use both inclusive endpoints and both actual fields of view.
    windows['nu'] = (model['nu'][0], model['nu'][-1])
    for star, index in enumerate((0, -1)):
        actual = gs._profile(windows, x, 0., star).ravel()
        for fov in (1, 2):
            expected = np.interp(0., gs._GRID01, model['nominal_fov'][fov-1, index])
            np.testing.assert_allclose(actual[windows['fov'] == fov], expected, rtol=1e-12)
    windows['nu'] = (model['nu'][0], np.nextafter(model['nu'][-1], np.inf))
    with pytest.raises(ValueError, match='outside'):
        gs._profile(windows, x, 0., 1)
    with pytest.raises(ValueError, match='FoV'):
        gs._validate_windows(dict(windows, fov=np.zeros(len(x))))
    with pytest.raises(ValueError, match='WC1'):
        gs._validate_windows(dict(windows, metadata={'window_class': 'wc2'}))
    with pytest.raises(ValueError, match='WC1'):
        reader.read_epoch_images(images, astrometry, window_class='wc2', use_wc1_colour_lsf=True,
                                 **arguments())
    with pytest.raises(ValueError, match='outside'):
        reader.read_epoch_images(images, astrometry, colours=(1.15, 1.50), use_wc1_colour_lsf=True,
                                 **arguments())
    assert 'lsf_model' not in reader.epoch_image_from_dr4(images, astrometry, **arguments())


def test_fixed_scene_uses_each_star_colour_even_without_a_reader_colour_pair():
    from gaiamock3plus.sample_fit.multi_source import scene_prediction
    from gaiamock3plus.sample_fit.scene_orbits import _scenes

    image, astrometry = native_rows()
    data = reader.epoch_image_from_dr4([image], [astrometry], use_wc1_colour_lsf=True, **arguments())
    scene = dict(label='pair', source_ids=['primary', 'secondary'], nu=[1.4, 1.55],
                 mean=[[20., 30., 0., 0., 0., -0.5]])
    def predict(proposal):
        catalog = _scenes([proposal], None)[0]['catalog']
        return scene_prediction(np.r_[np.zeros(12), catalog['mean'].ravel()], data, None, catalog)

    original = predict(scene)
    changed = predict(dict(scene, nu=[1.4, 1.35]))
    np.testing.assert_array_equal(original['components'][0], changed['components'][0])
    assert np.any(original['components'][1] != changed['components'][1])
    with pytest.raises(ValueError, match='outside'):
        predict(dict(scene, nu=[1.4, 1.15]))
    with pytest.raises(ValueError, match='color'):
        predict(dict(scene, nu=np.ma.array(scene['nu'], mask=[False, True])))
